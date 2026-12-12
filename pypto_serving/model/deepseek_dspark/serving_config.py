# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Serving configuration for the DeepSeek V4 DSpark worker group."""

from dataclasses import replace

from pypto_serving.model.deepseek.serving_config import cache_layer_config
from pypto_serving.model.deepseek_dspark.npu_runner import (
    DSPARK_PREFILL_MAX_TOKENS,
    DSPARK_SLIDING_WINDOW,
    DSparkCacheLayout,
    build_dspark_cache_group_specs,
)
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions


def configure(options: ServingOptions) -> ModelServingConfig:
    parallel = options.parallel_config("overlapped", model_local_attention=True)
    runtime = options.runtime
    if runtime.chip_runtime == "host_build_graph":
        runtime = replace(
            runtime,
            ring_heap=runtime.ring_heap if runtime.ring_heap is not None else [8 << 30, 0, 0, 0],
            ring_task_window=runtime.ring_task_window if runtime.ring_task_window is not None else 65536,
        )
    tokens = runtime.num_speculative_tokens
    lm_head_tp = 4 if options.lm_head_tp is None else options.lm_head_tp
    layout = DSparkCacheLayout.for_ranks(
        options.ep_size, tp_size=options.tp_size, lm_head_tp_size=lm_head_tp,
        num_speculative_tokens=tokens,
    )
    if options.dp_size != layout.partitions:
        raise ValueError(f"DSpark serving requires --dp {layout.partitions} with --ep {layout.ranks}")
    per_dp_seqs = runtime.max_batch_size
    if not options.max_requests_explicit and options.pd_role == "decode":
        per_dp_seqs = min(max(1, per_dp_seqs // layout.partitions), layout.decode_capacity)
    per_dp_tokens = runtime.max_num_batched_tokens
    scaled_runtime = replace(
        runtime,
        max_batch_size=per_dp_seqs * layout.partitions,
        max_num_batched_tokens=per_dp_tokens * layout.partitions,
        max_num_batched_tokens_per_partition=per_dp_tokens,
    )
    layout.validate_serving_limits(scaled_runtime)
    executor_kwargs: dict[str, object] = {
        "compile_kernels": True, "num_speculative_tokens": tokens,
        "cache_ranks": layout.ranks, "tp_size": layout.tp_size, "lm_head_tp_size": layout.lm_head_tp_size,
    }
    if options.eplb is not None:
        options.eplb.validate_topology(
            logical_experts=int(options.checkpoint.get("n_routed_experts", 256)),
            ranks=layout.ranks, tp_size=layout.tp_size, execution_role=options.pd_role or "mixed",
        )
        executor_kwargs["eplb_config"] = options.eplb

    prefill_limit = min(DSPARK_PREFILL_MAX_TOKENS, per_dp_tokens)
    threshold = options.long_prefill_token_threshold
    if options.pd_role != "decode" and options.enable_chunked_prefill and threshold > 0:
        prefill_limit = min(prefill_limit, threshold)
    layers, ratios = cache_layer_config(options.checkpoint)
    groups = build_dspark_cache_group_specs(
        layers, ratios, max_seq_len=scaled_runtime.max_seq_len, max_prefill_tokens=prefill_limit,
        partitions=layout.partitions,
        max_requests_per_partition=per_dp_seqs,
        decode_only=options.pd_role == "decode", prefill_only=options.pd_role == "prefill",
        num_speculative_tokens=tokens,
    )
    return ModelServingConfig(
        executor_cls="PyptoDeepSeekV4DSparkExecutor",
        parallel=parallel,
        runtime=replace(
            scaled_runtime, kv_cache_groups=groups, max_prefill_tokens_per_request=prefill_limit,
            speculative_prefix_cache_replay_tokens=DSPARK_SLIDING_WINDOW if tokens else 0,
        ),
        executor_kwargs=executor_kwargs,
    )
