# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve DeepSeek V4.1 A3 cache and serving settings for pypto-lib w8a8."""

from dataclasses import replace

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions

from .cache_pools import C2A_BLOCK_TOKENS, PREFILL_TAIL_PAGES, REPLAY_TOKENS
from .dspark import DSPARK_SPEC_TOKENS
from .lib_loader import fused_dspark_max_reqs, select_fused_dspark_capacity, supports_fused_dspark

A3_MAX_PREFILL_TOKENS = 8192


def resolve_draft_tokens(config: dict[str, object] | None, legacy_tokens: int | None) -> int:
    """Resolve DeepSeek V4.1 A3 speculative width (0 for target-only, 5 for DSpark K=5)."""
    if legacy_tokens not in (None, 0):
        raise ValueError("DeepSeek V4.1 A3 requires --speculative-config with method='dspark'")
    if config is None:
        return 0
    if config.get("method") != "dspark":
        raise ValueError("DeepSeek V4.1 A3 --speculative-config requires method='dspark'")
    tokens = config.get("num_speculative_tokens", DSPARK_SPEC_TOKENS)
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"DeepSeek V4.1 A3 DSpark requires num_speculative_tokens={DSPARK_SPEC_TOKENS}")
    return tokens


def configure(options: ServingOptions) -> ModelServingConfig:
    """Build the A3 target-only or DSpark K=5 model configuration from checkpoint metadata."""
    if options.platform not in ("a2a3", "a3"):
        raise ValueError("DeepSeek V4.1 A3 serving requires --platform a2a3 or a3")
    if (
        len(options.devices) != 16
        or len(set(options.devices)) != 16
        or options.tp_size not in (1, 2, 4)
        or options.ep_size != 16
        or options.tp_size * options.dp_size != 16
    ):
        raise ValueError("DeepSeek V4.1 A3 serving requires EP16 with TP in (1, 2, 4) on 16 devices")

    runtime = options.runtime
    if runtime.page_size != 128:
        raise ValueError("DeepSeek V4.1 A3 serving requires --block-size 128")
    spec_tokens = runtime.num_speculative_tokens
    fused_dspark_async = supports_fused_dspark(
        speculative=spec_tokens == DSPARK_SPEC_TOKENS,
        tp_size=options.tp_size,
        engram_storage=options.engram_storage,
    )
    dedicated_decode = options.pd_role == "decode" and fused_dspark_async
    max_requests_limit = options.dp_size * 16
    if options.dp_size == 4 and options.pd_role != "prefill":
        max_requests_limit = 48
    max_batch_size = runtime.max_batch_size
    if not options.max_requests_explicit and options.pd_role == "decode":
        max_batch_size = max_requests_limit
    if dedicated_decode:
        max_requests_limit = 512
    if not 1 <= max_batch_size <= max_requests_limit:
        raise ValueError(f"DeepSeek V4.1 A3 serving supports 1 to {max_requests_limit} requests")
    if runtime.num_speculative_tokens not in (0, DSPARK_SPEC_TOKENS):
        raise ValueError(
            f"DeepSeek V4.1 A3 supports num_speculative_tokens in (0, {DSPARK_SPEC_TOKENS}), "
            f"got {runtime.num_speculative_tokens}"
        )

    text = options.checkpoint.get("text_config", options.checkpoint)
    layers = tuple(range(int(text["num_hidden_layers"])))
    sources = tuple(text["kv_source_layer_ids"])
    ratios = tuple(text["compress_ratios"])
    c2a = tuple(layer for layer in sources if ratios[layer] == 2)
    c1a = tuple(layer for layer in sources if ratios[layer] == 1)

    dp_size = options.dp_size
    per_dp_batched_tokens = min(runtime.max_num_batched_tokens, A3_MAX_PREFILL_TOKENS)
    prefill_threshold = options.long_prefill_token_threshold or per_dp_batched_tokens
    max_prefill_per_req = min(per_dp_batched_tokens, prefill_threshold, A3_MAX_PREFILL_TOKENS)
    max_batched_tokens = per_dp_batched_tokens * dp_size

    slots = (max_batch_size + dp_size - 1) // dp_size
    step_width = None
    if dedicated_decode:
        capacity = select_fused_dspark_capacity(slots, tp_size=options.tp_size)
        step_width = fused_dspark_max_reqs(capacity, tp_size=options.tp_size)
    history_slots = min(slots, 4 if options.tp_size == 2 else 2) if options.pd_role == "decode" else slots
    c1a_blocks = (runtime.max_seq_len + 127) // 128
    # w8a8 stores 128 compressed rows per physical page: 256 original tokens for C2A, 128 for C1A/SWA.
    c2a_blocks = (runtime.max_seq_len + 255) // 256
    if options.pd_role == "decode":
        # The 128-token window and a six-row K5 verification can span three pages.
        window_blocks = min(c1a_blocks, 3)
    else:
        window_blocks = min(c1a_blocks, max(3, (max_prefill_per_req + 127) // 128 + 2))

    if (options.pd_role == "prefill" and options.enable_prefix_caching
            and max_prefill_per_req == A3_MAX_PREFILL_TOKENS and slots >= 2):
        window_blocks = min(window_blocks, PREFILL_TAIL_PAGES)

    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=layers,
            spec=KVCacheSpec(128, 16, 1),
            max_blocks_per_seq=window_blocks,
            num_blocks=window_blocks * slots,
            num_partitions=dp_size,
            max_requests_per_partition=slots,
            sliding_window=128,
            prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=c2a,
            spec=KVCacheSpec(256, 16, 2),
            max_blocks_per_seq=c2a_blocks,
            num_blocks=c2a_blocks * history_slots,
            num_partitions=dp_size,
            max_requests_per_partition=slots,
            sliding_window=None,
            prefix_cacheable=True,
        ),
        KVCacheGroupSpec(
            name="c1a",
            layer_indices=c1a,
            spec=KVCacheSpec(128, 16, 1),
            max_blocks_per_seq=c1a_blocks,
            num_blocks=c1a_blocks * history_slots,
            num_partitions=dp_size,
            max_requests_per_partition=slots,
            sliding_window=None,
            prefix_cacheable=True,
        ),
    )
    # History hits and publications use full C2A pages. Rebuild one SWA window
    # starting on an even token, so the first compressed pair is independent.
    replay_prefix = bool(options.enable_prefix_caching or spec_tokens)
    parallel = options.parallel_config("overlapped", model_local_attention=True)
    # Enable 2-slot async scheduling for Prefill, target-only Decode, and TP1/TP2 device-Engram fused DSpark.
    async_scheduling = spec_tokens == 0 or options.pd_role == "prefill" or fused_dspark_async
    return ModelServingConfig(
        executor_cls="PyptoDeepSeekV41A3Executor",
        parallel=parallel,
        runtime=replace(
            runtime,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_batched_tokens,
            max_num_batched_tokens_per_partition=per_dp_batched_tokens,
            max_decode_requests_per_partition=step_width,
            max_prefill_tokens_per_request=max_prefill_per_req,
            requires_homogeneous_prefill_decode=True,
            kv_cache_groups=groups,
            num_speculative_tokens=spec_tokens,
            prefill_chunk_alignment=C2A_BLOCK_TOKENS if options.enable_prefix_caching else 1,
            speculative_prefix_cache_replay_tokens=REPLAY_TOKENS if replay_prefix else 0,
            prefix_cache_replay_before_hit=replay_prefix,
        ),
        executor_kwargs={
            "num_speculative_tokens": spec_tokens,
            "prefill_prefix_cache": bool(options.enable_prefix_caching and options.pd_role in (None, "prefill")),
            "engram_storage": options.engram_storage,
            "enable_dplb": options.enable_dplb,
            "tp_size": options.tp_size,
            "dp_size": options.dp_size,
            "ep_size": options.ep_size,
        },
        supports_prefix_cache=bool(options.enable_prefix_caching),
        supports_async_scheduling=async_scheduling,
    )
