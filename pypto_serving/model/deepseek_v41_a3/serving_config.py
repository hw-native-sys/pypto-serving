# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve DeepSeek V4.1 A3 cache and packed-graph serving settings."""

from dataclasses import replace

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions


def configure(options: ServingOptions) -> ModelServingConfig:
    """Build the A3 target-only model configuration from checkpoint metadata."""
    if options.platform not in ("a2a3", "a3"):
        raise ValueError("DeepSeek V4.1 A3 serving requires --platform a2a3 or a3")
    if (len(options.devices) != 16 or len(set(options.devices)) != 16
            or options.tp_size != 4 or options.dp_size != 4 or options.ep_size != 16):
        raise ValueError("DeepSeek V4.1 A3 serving requires --tp 4 --dp 4 --ep 16 on 16 devices")

    runtime = options.runtime
    if runtime.page_size != 128:
        raise ValueError("DeepSeek V4.1 A3 serving requires --block-size 128")
    max_batch_size = runtime.max_batch_size
    if not options.max_requests_explicit and options.pd_role == "decode":
        max_batch_size = 48
    if not 1 <= max_batch_size <= 48:
        raise ValueError("DeepSeek V4.1 A3 serving supports 1 to 48 requests")
    if runtime.num_speculative_tokens:
        raise ValueError("DeepSeek V4.1 A3 supports target-only generation")

    text = options.checkpoint.get("text_config", options.checkpoint)
    layers = tuple(range(int(text["num_hidden_layers"])))
    sources = tuple(text["kv_source_layer_ids"])
    ratios = tuple(text["compress_ratios"])
    c2a = tuple(layer for layer in sources if ratios[layer] == 2)
    c1a = tuple(layer for layer in sources if ratios[layer] == 1)

    slots = (max_batch_size + 3) // 4
    blocks = (runtime.max_seq_len + 127) // 128
    groups = tuple(
        KVCacheGroupSpec(
            name=name,
            layer_indices=owner,
            spec=KVCacheSpec(128, 16, ratio),
            max_blocks_per_seq=blocks,
            num_blocks=blocks * slots,
            num_partitions=4,
            max_requests_per_partition=slots,
            sliding_window=128 if name == "window" else None,
            prefix_cacheable=name != "window",
        )
        for name, owner, ratio in (("window", layers, 1), ("c2a", c2a, 2), ("c1a", c1a, 1))
    )
    parallel = options.parallel_config("overlapped", model_local_attention=True)
    return ModelServingConfig(
        executor_cls="PyptoDeepSeekV41A3Executor",
        parallel=parallel,
        runtime=replace(
            runtime,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=min(runtime.max_num_batched_tokens, 128),
            max_prefill_tokens_per_request=min(runtime.max_num_batched_tokens, 128),
            requires_homogeneous_prefill_decode=True,
            kv_cache_groups=groups,
            num_speculative_tokens=0,
        ),
        executor_kwargs={"prefill_prefix_cache": bool(options.enable_prefix_caching and options.pd_role == "prefill")},
        supports_prefix_cache=bool(options.enable_prefix_caching and options.pd_role),
        supports_async_scheduling=bool(options.pd_role),
    )
