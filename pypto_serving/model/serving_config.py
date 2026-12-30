# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select a model integration and resolve its worker and scheduler settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pypto_serving.config.parallel import ParallelConfig
from pypto_serving.config.types import EplbConfig, RuntimeConfig
from pypto_serving.model.model_family import ModelFamily


@dataclass(frozen=True)
class ServingOptions:
    """Checkpoint metadata and normalized startup options used by model integrations."""

    model_dir: str
    checkpoint: dict[str, object]
    runtime: RuntimeConfig
    platform: str
    devices: tuple[int, ...]
    dp_size: int
    tp_size: int
    ep_size: int
    data_parallel_routing: str
    lm_head_tp: int | None
    pd_role: str | None
    enable_chunked_prefill: bool
    long_prefill_token_threshold: int
    enable_prefix_caching: bool
    eplb: EplbConfig | None
    enable_dplb: bool = False
    max_requests_explicit: bool = True
    engram_storage: str = "host"
    moe_offload_expert_slots: int = 0
    moe_offload_cache_bytes: int = 0

    def parallel_config(self, placement_mode: str, *, model_local_attention: bool = False) -> ParallelConfig:
        # DSpark and V4.1 manage attention DP/TP inside one EP-wide worker.
        return ParallelConfig(
            data_parallel_size=1 if model_local_attention else self.dp_size,
            tensor_parallel_size=1 if model_local_attention else self.tp_size,
            expert_parallel_size=self.ep_size,
            enable_expert_parallel=self.ep_size > 1,
            devices=self.devices,
            data_parallel_routing=self.data_parallel_routing,
            placement_mode=placement_mode,
        )


@dataclass(frozen=True)
class ModelServingConfig:
    executor_cls: str
    parallel: ParallelConfig
    runtime: RuntimeConfig
    executor_kwargs: dict[str, object] = field(default_factory=dict)
    supports_prefix_cache: bool = True
    supports_async_scheduling: bool = True


@dataclass(frozen=True)
class SelectedModel:
    configure: Callable[[ServingOptions], ModelServingConfig]
    num_speculative_tokens: int = 0
    default_token_budget: int = 4096
    default_max_requests: int = 16
    supports_eplb: bool = False
    default_prefill_chunk_threshold: int | None = 2048
    default_temperature: float = 0.0
    default_chat_max_new_tokens_to_max_len: bool = False
    supports_moe_offload: bool = False


def _configure_qwen(options: ServingOptions) -> ModelServingConfig:
    return ModelServingConfig("PyptoQwen14BExecutor", options.parallel_config("replica"), options.runtime)


def select_model(
    family: ModelFamily, speculative_config: dict[str, object] | None, legacy_tokens: int | None,
    platform: str = "",
) -> SelectedModel:
    """Resolve the variant and its draft width once, before building the runtime."""
    if family == "deepseek_v41":
        if platform in ("a2a3", "a3"):
            from pypto_serving.model.deepseek_v41_a3.serving_config import configure, resolve_draft_tokens

            tokens = resolve_draft_tokens(speculative_config, legacy_tokens)
            return SelectedModel(
                configure,
                tokens,
                default_token_budget=4096,
                default_max_requests=16,
                default_prefill_chunk_threshold=None,
                default_temperature=1.0,
                default_chat_max_new_tokens_to_max_len=True,
            )
        from pypto_serving.model.deepseek_v41.serving_config import configure, resolve_draft_tokens

        tokens = resolve_draft_tokens(speculative_config, legacy_tokens)
        return SelectedModel(
            configure,
            tokens,
            default_token_budget=4096,
            default_max_requests=16,
            default_prefill_chunk_threshold=None,
            default_temperature=1.0,
            default_chat_max_new_tokens_to_max_len=True,
        )
    if family == "deepseek_v4":
        from pypto_serving.model.deepseek.serving_config import configure, resolve_speculation

        method, tokens = resolve_speculation(speculative_config, legacy_tokens)
        if method == "dspark":
            from pypto_serving.model.deepseek_dspark.serving_config import configure as configure_dspark

            return SelectedModel(configure_dspark, tokens, supports_eplb=True)
        from pypto_serving.model.deepseek.npu_runner import deepseek_v4_decode_layout

        return SelectedModel(
            configure, tokens,
            default_max_requests=deepseek_v4_decode_layout(tokens).decode_batch,
            supports_moe_offload=tokens == 0,
        )
    if speculative_config is not None or legacy_tokens:
        raise ValueError("--speculative-config/--num-speculative-tokens is only supported for DeepSeek V4")
    if family == "glm53":
        from pypto_serving.model.glm53.kernel_api import configure_serving

        return SelectedModel(configure_serving)
    if family in ("qwen3_5_0_8b", "qwen3_8_27b"):
        from pypto_serving.model.qwen3_8_27b.serving_config import configure

        return SelectedModel(configure)
    return SelectedModel(_configure_qwen)
