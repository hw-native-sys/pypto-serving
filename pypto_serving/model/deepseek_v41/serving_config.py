# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve V4.1 composite kernel and cache capacities before worker startup."""

from dataclasses import replace
import json
import os
from pathlib import Path

from pypto_serving.config.types import KVCacheGroupSpec
from pypto_serving.model.deepseek_v41.dspark_runtime import SUPPORTED_DRAFT_WIDTHS, draft_profile
from pypto_serving.model.deepseek_v41.encoding import V41TextConfig
from pypto_serving.model.deepseek_v41.topology import (
    MAX_SUPPORTED_REQUESTS_PER_DP,
    _MAX_REQUESTS_PER_DP,
)
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions
from pypto_serving.serving.utils.env import v41_mock_sim_enabled


def resolve_draft_tokens(config: dict[str, object] | None, legacy_tokens: int | None) -> int:
    if legacy_tokens not in (None, 0):
        raise ValueError("V4.1 requires --speculative-config with method='dspark'")
    if config is None:
        return 0
    if config.get("method") != "dspark":
        raise ValueError("V4.1 --speculative-config requires method='dspark'")
    tokens = config.get("num_speculative_tokens")
    if type(tokens) is not int or tokens not in SUPPORTED_DRAFT_WIDTHS:
        raise ValueError("V4.1 DSpark requires num_speculative_tokens from 1 to 7")
    return tokens


def configure(options: ServingOptions) -> ModelServingConfig:
    from pypto_serving.model.deepseek_v41.npu_runner import (
        MAX_PREFILL_TOKENS_PER_DP, MissingCompositeInterface, SegmentTopology, load_composite_bindings,
    )
    from pypto_serving.model.deepseek_v41.weight_loader import RankPlacement

    runtime = options.runtime
    text = V41TextConfig.from_dict(options.checkpoint)
    if options.platform != "a5":
        raise ValueError("V4.1 M0 serving requires --platform a5")
    dp = options.dp_size
    if options.tp_size != 1 or options.ep_size != dp or dp not in (4, 8):
        raise ValueError("V4.1 serving requires TP1 with matching DP/EP size 4 or 8")
    lm_head_tp = dp if options.lm_head_tp is None else options.lm_head_tp
    if type(lm_head_tp) is not int or lm_head_tp not in (1, 2, 4, 8) or dp % lm_head_tp:
        raise ValueError(
            f"V4.1 --lm-head-tp must be in (1, 2, 4, 8) and divide DP size {dp}, got {lm_head_tp}"
        )
    if text.vocab_size % lm_head_tp:
        raise ValueError(f"V4.1 --lm-head-tp {lm_head_tp} must divide vocab_size {text.vocab_size}")
    if runtime.page_size != 128:
        raise ValueError("V4.1 serving requires --block-size 128")
    if not 0 < runtime.max_seq_len <= text.max_position_embeddings:
        raise ValueError("V4.1 --max-model-len must fit the checkpoint position capacity")
    if runtime.max_batch_size <= 0 or runtime.max_num_batched_tokens <= 0:
        raise ValueError("V4.1 batch and token capacities must be positive")
    parallel = options.parallel_config("overlapped", model_local_attention=True)
    # --max-num-seqs and --max-num-batched-tokens are per-DP-partition limits.
    if runtime.max_batch_size > MAX_SUPPORTED_REQUESTS_PER_DP:
        raise ValueError(
            f"V4.1 supports at most {MAX_SUPPORTED_REQUESTS_PER_DP} requests per DP partition "
            f"(--max-num-seqs is per DP, got {runtime.max_batch_size})"
        )
    if runtime.max_num_batched_tokens > MAX_PREFILL_TOKENS_PER_DP:
        raise ValueError(
            f"V4.1 supports at most {MAX_PREFILL_TOKENS_PER_DP} batched tokens per DP partition "
            f"(--max-num-batched-tokens is per DP, got {runtime.max_num_batched_tokens})"
        )
    request_slots = runtime.max_batch_size
    global_max_seqs = request_slots * dp
    raw_decode_batch = os.environ.get("PYPTO_V41_DECODE_BATCH", "").strip()
    explicit_decode_batch: int | None = None
    if raw_decode_batch:
        try:
            explicit_decode_batch = int(raw_decode_batch)
        except ValueError as exc:
            raise ValueError(
                f"PYPTO_V41_DECODE_BATCH must be a positive integer, got {raw_decode_batch!r}"
            ) from exc
        if not 1 <= explicit_decode_batch <= request_slots:
            raise ValueError(
                f"PYPTO_V41_DECODE_BATCH ({explicit_decode_batch}) must be in [1, {request_slots}] "
                f"(per-DP --max-num-seqs={request_slots})"
            )
    allow_small_batch = os.environ.get("PYPTO_V41_ALLOW_SMALL_DECODE_BATCH", "0").strip() == "1"
    prefill_max_requests = request_slots if allow_small_batch else max(_MAX_REQUESTS_PER_DP, request_slots)
    with draft_profile(runtime.num_speculative_tokens):
        if v41_mock_sim_enabled():
            from .task_args import build_cache_groups
            from .weight_loader import plan_layers

            raw_cfg = json.loads((Path(options.model_dir) / "config.json").read_text(encoding="utf-8"))
            groups = tuple(
                build_cache_groups(
                    plan_layers(raw_cfg),
                    runtime.max_seq_len,
                    dp_size=dp,
                    request_slots=request_slots,
                )
            )
            prefill = SegmentTopology.for_prefill(
                dp=dp, max_tokens=runtime.max_num_batched_tokens,
                lm_head_tp=lm_head_tp,
                max_requests=prefill_max_requests,
            )
        else:
            binding_kwargs = dict(dp_size=dp, lm_head_tp=lm_head_tp, request_slots=request_slots)
            if explicit_decode_batch is not None:
                binding_kwargs["decode_batch"] = explicit_decode_batch
            bindings = load_composite_bindings(
                options.model_dir, runtime.max_seq_len, **binding_kwargs,
            )
            prefill = SegmentTopology.for_prefill(
                dp=dp, max_tokens=runtime.max_num_batched_tokens,
                lm_head_tp=lm_head_tp,
                max_requests=prefill_max_requests,
            )
            bindings.require(RankPlacement(0, tp_size=1, dp_size=dp, ep_size=dp))
            if bindings.segment_topology is None:
                raise MissingCompositeInterface("V4.1 bindings must declare the selected lib decode capacity")
            bindings.segment_topology.validate_decode_width(runtime.num_speculative_tokens)
            groups = tuple(bindings.cache_groups)
    if not groups or any(not isinstance(group, KVCacheGroupSpec) for group in groups):
        raise MissingCompositeInterface("V4.1 bindings must provide concrete grouped cache specifications")
    if any(group.num_partitions != dp for group in groups):
        raise ValueError(f"V4.1 cache groups must use {dp} logical DP partitions")
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("V4.1 cache group names must be unique")
    per_dp_tokens = min(runtime.max_num_batched_tokens, prefill.capacity)
    if not options.enable_chunked_prefill and per_dp_tokens < runtime.max_seq_len:
        raise ValueError(
            f"V4.1 per-DP --max-num-batched-tokens ({per_dp_tokens}) is smaller than "
            f"--max-model-len ({runtime.max_seq_len}) while --no-enable-chunked-prefill is set; "
            "enable chunked prefill or increase --max-num-batched-tokens."
        )
    step_tokens = per_dp_tokens * dp
    return ModelServingConfig(
        executor_cls="PyptoDeepSeekV41Executor",
        parallel=parallel,
        executor_kwargs={"lm_head_tp_size": lm_head_tp},
        runtime=replace(
            runtime,
            chip_runtime="host_build_graph",
            ring_heap=runtime.ring_heap if runtime.ring_heap is not None else [4 << 30, 0, 0, 0],
            kv_cache_groups=groups,
            max_batch_size=global_max_seqs,
            max_num_batched_tokens=step_tokens,
            max_num_batched_tokens_per_partition=per_dp_tokens,
            max_decode_requests_per_partition=(
                explicit_decode_batch
                if explicit_decode_batch is not None and explicit_decode_batch < request_slots
                else None
            ),
            decode_scheduling_policy=(
                "fifo"
                if explicit_decode_batch is not None and explicit_decode_batch < request_slots
                else "round_robin"
            ),
            max_prefill_tokens_per_request=per_dp_tokens,
            requires_homogeneous_prefill_decode=True,
            bounded_decoder_replay=runtime.bounded_decoder_replay,
            speculative_prefix_cache_replay_tokens=128, prefix_cache_replay_before_hit=True,
            prefill_chunk_alignment=runtime.page_size if options.enable_prefix_caching else 1,
        ),
        supports_async_scheduling=runtime.num_speculative_tokens in SUPPORTED_DRAFT_WIDTHS,
    )
