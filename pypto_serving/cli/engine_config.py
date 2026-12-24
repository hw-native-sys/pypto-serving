# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Translate parsed CLI options into a serving engine configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from pypto_serving.config.parallel import parse_device_ids
from pypto_serving.config.types import EPLB_INTERNAL_FIELDS, EPLB_PUBLIC_FIELDS, EplbConfig, RuntimeConfig
from pypto_serving.model.model_family import detect_model_family, read_model_config
from pypto_serving.model.serving_config import SelectedModel, ServingOptions, select_model
from pypto_serving.tools.profile import ProfileConfig, create_profile_config

if TYPE_CHECKING:
    from pypto_serving.serving.engine.async_engine import EngineConfig


def build_serving_engine_config(args: argparse.Namespace) -> EngineConfig:
    from pypto_serving.serving.agent_scheduling.admission import AgentSchedulingOptions
    from pypto_serving.serving.engine.async_engine import EngineConfig

    if args.backend != "npu":
        raise ValueError(f"Only NPU backend is supported, got: {args.backend}")
    agent_mode = args.agent_scheduling_mode
    agent_config = AgentSchedulingOptions.from_mapping(args.agent_scheduling_config)
    if args.agent_scheduling_config and agent_mode != "enforce":
        raise ValueError("--agent-scheduling-config requires --agent-scheduling-mode enforce")
    model_path = Path(args.model)
    model_dir = model_path.resolve()
    checkpoint = read_model_config(model_dir)
    family = detect_model_family(checkpoint)
    selected = select_model(
        family,
        getattr(args, "speculative_config", None),
        getattr(args, "num_speculative_tokens", None),
        platform=args.platform,
    )
    runtime = _build_runtime_config(args, selected)
    if args.long_prefill_token_threshold is not None:
        long_prefill_token_threshold = args.long_prefill_token_threshold
    elif selected.default_prefill_chunk_threshold is not None:
        long_prefill_token_threshold = selected.default_prefill_chunk_threshold
    else:
        long_prefill_token_threshold = runtime.max_num_batched_tokens
    options = ServingOptions(
        model_dir=str(model_dir),
        checkpoint=checkpoint,
        runtime=runtime,
        platform=args.platform,
        devices=parse_device_ids(args.devices, default_device=args.device),
        dp_size=args.data_parallel_size,
        tp_size=args.tensor_parallel_size,
        ep_size=args.expert_parallel_size,
        data_parallel_routing=args.data_parallel_routing,
        lm_head_tp=getattr(args, "lm_head_tp", None),
        pd_role=args.pd_role,
        enable_chunked_prefill=args.enable_chunked_prefill,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_prefix_caching=args.enable_prefix_caching,
        eplb=_parse_eplb_options(args, supported=selected.supports_eplb),
        max_requests_explicit=args.max_num_seqs is not None,
        engram_storage=getattr(args, "engram_storage", "host"),
    )
    model = selected.configure(options)
    requested_runtime = getattr(args, "chip_runtime", None)
    if requested_runtime is not None and model.runtime.chip_runtime != requested_runtime:
        raise ValueError(f"{model.executor_cls} requires chip runtime {model.runtime.chip_runtime!r}")
    prefix_cache = options.enable_prefix_caching and model.supports_prefix_cache
    if agent_mode == "enforce":
        tokens = model.runtime.num_speculative_tokens
        supported = model.parallel.num_replicas == 1 and (
            family == "qwen"
            or (model.executor_cls == "PyptoDeepSeekV4Executor" and tokens == 1 and prefix_cache)
            or (model.executor_cls == "PyptoDeepSeekV4DSparkExecutor" and tokens in (0, 7) and prefix_cache)
            or (
                model.executor_cls == "PyptoDeepSeekV41Executor"
                and tokens in (0, 3)
                and prefix_cache
            )
            or (
                model.executor_cls == "PyptoDeepSeekV41A3Executor"
                and tokens in (0, 5)
                and prefix_cache
            )
        )
        if not supported:
            raise ValueError(
                "Agent Session Scheduling requires single-replica Qwen, standard DeepSeek V4 "
                "with MTP K=1 and prefix caching enabled, or DSpark K=0/K=7 "
                "with prefix caching enabled, or DeepSeek V4.1 K=0/K=3 (standard) "
                "or K=0/K=5 (A3) with prefix caching enabled"
            )
    first_group = model.parallel.replica_device_groups[0]
    return EngineConfig(
        model_id=args.served_model_name or model_path.name or model_dir.name,
        model_dir=options.model_dir,
        platform=options.platform,
        device_id=first_group[0],
        device_ids=first_group if model.parallel.num_replicas == 1 else (),
        parallel_config=model.parallel,
        executor_cls=model.executor_cls,
        executor_kwargs=model.executor_kwargs,
        runtime_config=model.runtime,
        profile_config=_build_profile_config(args),
        max_num_running_reqs=model.runtime.max_batch_size,
        max_num_scheduled_tokens=model.runtime.max_num_batched_tokens,
        long_prefill_token_threshold=options.long_prefill_token_threshold,
        default_temperature=selected.default_temperature,
        default_chat_max_new_tokens=(
            model.runtime.max_seq_len if selected.default_chat_max_new_tokens_to_max_len else None
        ),
        enable_prefix_cache=prefix_cache,
        enable_dplb=args.enable_dplb,
        enable_chunk_prefill=options.enable_chunked_prefill,
        async_scheduling=args.async_scheduling if model.supports_async_scheduling else False,
        agent_scheduling_mode=agent_mode,
        agent_scheduling_config=agent_config,
    )


def _build_runtime_config(args: argparse.Namespace, selected: SelectedModel) -> RuntimeConfig:
    max_requests = args.max_num_seqs
    if max_requests is None:
        max_requests = selected.default_max_requests
        if args.pd_role:
            from pypto_serving.pd.config import default_max_num_seqs

            max_requests = default_max_num_seqs(args.pd_role)
    token_budget = args.max_num_batched_tokens
    return RuntimeConfig(
        page_size=args.block_size,
        max_batch_size=max_requests,
        max_seq_len=args.max_model_len,
        kv_dtype=args.dtype if args.kv_cache_dtype == "auto" else args.kv_cache_dtype,
        weight_dtype=args.dtype,
        npu_memory_utilization=args.npu_memory_utilization,
        kv_offload_bytes=args.kv_offload_bytes,
        kv_offload_backend=args.kv_offload_backend,
        kv_ssd_bytes=args.kv_ssd_bytes,
        kv_ssd_path=args.kv_ssd_path,
        max_num_batched_tokens=selected.default_token_budget if token_budget is None else token_budget,
        chip_runtime=getattr(args, "chip_runtime", None) or "tensormap_and_ringbuffer",
        bounded_decoder_replay=args.bounded_decoder_replay,
        num_speculative_tokens=selected.num_speculative_tokens,
        prefix_cache_retention_interval=args.prefix_cache_retention_interval,
        ring_dep_pool=args.ring_dep_pool,
        ring_task_window=args.ring_task_window,
        ring_heap=args.ring_heap,
    )


def _parse_eplb_options(args: argparse.Namespace, *, supported: bool) -> EplbConfig | None:
    config = getattr(args, "eplb_config", None)
    tuning = getattr(args, "eplb_tuning", None)
    if not getattr(args, "enable_eplb", False):
        if config is not None:
            raise ValueError("--eplb-config requires --enable-eplb")
        if tuning is not None:
            raise ValueError("--eplb-tuning requires --enable-eplb")
        return None
    if not supported:
        raise ValueError("--enable-eplb requires the DeepSeek V4 DSpark model variant")

    values = {}
    for name, raw, fields, description in (
        ("--eplb-config", config, EPLB_PUBLIC_FIELDS, "the operator fields"),
        ("--eplb-tuning", tuning, EPLB_INTERNAL_FIELDS, "internal EPLB tuning fields"),
    ):
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError(f"{name} must be a JSON object") from error
        if not isinstance(data, dict) or set(data) - fields:
            raise ValueError(
                f"{name} accepts only {description}: {', '.join(sorted(fields))}. "
                "Operator fields and internal tuning fields have separate options."
            )
        values.update(data)
    return EplbConfig(enabled=True, **values)


def _build_profile_config(args: argparse.Namespace) -> ProfileConfig:
    if not args.profile and (args.profile_output is not None or args.profile_level is not None):
        raise ValueError("--profile-output and --profile-level require --profile")
    output = Path(args.profile_output or "./profile_out").expanduser().resolve()
    return create_profile_config(
        enabled=args.profile, output=output, levels=args.profile_level or "e2e,kernel",
    )
