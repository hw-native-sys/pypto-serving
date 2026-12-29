# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Serving configuration for DeepSeek V4 autoregressive and MTP execution."""

from dataclasses import replace

from pypto_serving.config.types import PREFILL_CHUNK_SIZE_CHOICES
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions


def resolve_speculation(
    config: dict[str, object] | None, legacy_tokens: int | None,
) -> tuple[str | None, int]:
    if config is None:
        tokens = 0 if legacy_tokens is None else legacy_tokens
        if tokens < 0:
            raise ValueError("--num-speculative-tokens must be non-negative")
        return None, tokens
    if legacy_tokens is not None:
        raise ValueError("--speculative-config cannot be combined with --num-speculative-tokens")
    method = config.get("method")
    if method == "dspark":
        tokens = config.get("num_speculative_tokens", 0)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("DSpark num_speculative_tokens must be a non-negative integer")
        return "dspark", tokens
    if method != "mtp":
        raise ValueError("DeepSeek V4 --speculative-config requires method='mtp' or method='dspark'")
    if "num_speculative_tokens" not in config:
        raise ValueError("DeepSeek V4 --speculative-config requires num_speculative_tokens")
    tokens = config["num_speculative_tokens"]
    if type(tokens) is not int:
        raise ValueError("num_speculative_tokens must be an integer")
    if tokens <= 0:
        raise ValueError("num_speculative_tokens must be positive")
    return "mtp", tokens


def cache_layer_config(checkpoint: dict[str, object]) -> tuple[int, list[int] | None]:
    """Read the checkpoint layer count and compression ratios shared by the V4 variants."""
    ratios = checkpoint.get("compress_ratios")
    return int(checkpoint.get("num_hidden_layers", 43)), ratios if isinstance(ratios, list) else None


def configure(options: ServingOptions) -> ModelServingConfig:
    chunk = options.long_prefill_token_threshold
    if type(chunk) is not int or chunk not in PREFILL_CHUNK_SIZE_CHOICES:
        choices = ", ".join(str(size) for size in PREFILL_CHUNK_SIZE_CHOICES)
        raise ValueError(
            f"--long-prefill-token-threshold must be one of ({choices}) for DeepSeek V4, got {chunk}"
        )
    runtime = options.runtime
    tokens = runtime.num_speculative_tokens
    expert_slots = options.moe_offload_expert_slots
    cache_bytes = options.moe_offload_cache_bytes
    if any(type(v) is not int or v < 0 for v in (expert_slots, cache_bytes)):
        raise ValueError("MoE offload slots and bytes must be nonnegative integers")
    offload = bool(expert_slots or cache_bytes)
    if offload and tokens > 0:
        raise ValueError("DeepSeekV4 MoE offload supports AR only and cannot be combined with MTP")
    if offload and (
        options.tp_size != 1 or options.dp_size != options.ep_size or options.ep_size not in (2, 4, 8)
    ):
        raise ValueError("DeepSeekV4 MoE offload requires --tp 1 and matching --dp and --ep of 2, 4, or 8")
    parallel = options.parallel_config("overlapped")
    quantization = options.checkpoint.get("quantization_config") or {}
    if not isinstance(quantization, dict) or quantization.get("quant_method") != "compressed-tensors":
        raise ValueError(
            "DeepSeekV4 serving requires the quantized W8A8 compressed-tensors checkpoint "
            "such as /data/models/dsv4-flash-w8a8; the original checkpoint is too large for 8 NPUs."
        )
    if not offload and (options.dp_size, options.ep_size, options.tp_size) != (8, 8, 1):
        raise ValueError("DeepSeekV4 serving requires --dp 8 --ep 8 with --tp 1 (the default)")

    from pypto_serving.model.deepseek.npu_executor import load_deepseek_v4_serving_contract
    from pypto_serving.model.deepseek.npu_runner import (
        build_deepseek_v4_cache_group_specs, deepseek_v4_decode_layout,
    )

    layout = replace(deepseek_v4_decode_layout(tokens), ranks=options.ep_size)
    layers, ratios = cache_layer_config(options.checkpoint)
    executor_kwargs = {"compile_kernels": True, "num_speculative_tokens": tokens}
    if offload:
        from pypto_serving.model.deepseek.offload.config import ExpertOffloadPlan

        slots = ExpertOffloadPlan.resolve(
            ranks=options.ep_size, num_hidden_layers=layers,
            n_routed_experts=int(options.checkpoint.get("n_routed_experts", 256)),
            expert_slots=expert_slots, expert_cache_bytes=cache_bytes,
        ).slots
        executor_kwargs["moe_offload_expert_slots"] = slots
    per_dp_tokens = runtime.max_num_batched_tokens
    scaled_runtime = replace(
        runtime,
        max_batch_size=runtime.max_batch_size * options.dp_size,
        max_num_batched_tokens=per_dp_tokens * options.dp_size,
        max_num_batched_tokens_per_partition=per_dp_tokens,
    )
    layout.validate_serving_limits(scaled_runtime)
    contract = load_deepseek_v4_serving_contract()
    max_prefill_tokens = int(contract.max_prefill_tokens_per_request)
    if offload:
        # pypto-lib's prefill_fwd.CP_LOCAL_ROWS fixes each participating rank's slab at 1024 tokens.
        max_prefill_tokens = min(max_prefill_tokens, 1024 * layout.ranks)
    groups = build_deepseek_v4_cache_group_specs(
        layers, ratios, decode_batch=layout.decode_batch, enable_mtp=tokens == 1,
        max_seq_len=scaled_runtime.max_seq_len,
        max_requests_per_partition=runtime.max_batch_size,
        ranks=options.ep_size,
    )
    return ModelServingConfig(
        executor_cls="PyptoDeepSeekV4Executor",
        parallel=parallel,
        runtime=replace(
            scaled_runtime, kv_cache_groups=groups, prefill_chunk_size_choices=PREFILL_CHUNK_SIZE_CHOICES,
            max_prefill_tokens_per_request=max_prefill_tokens,
            requires_homogeneous_prefill_decode=bool(contract.requires_homogeneous_prefill_decode),
        ),
        executor_kwargs=executor_kwargs,
        # Arbitrary-depth MTP has no grouped prefix-cache contract.
        supports_prefix_cache=tokens <= 1,
    )
