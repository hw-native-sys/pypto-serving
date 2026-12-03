# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pypto_serving.config.parallel import ParallelConfig, parse_device_ids
from pypto_serving.config.types import (
    PREFILL_CHUNK_SIZE_CHOICES,
    EPLB_INTERNAL_FIELDS,
    EPLB_PUBLIC_FIELDS,
    EplbConfig,
    GenerateConfig,
    RuntimeConfig,
)
from pypto_serving.model.model_family import detect_model_family, read_model_config
from pypto_serving.observability.access_log import create_uvicorn_log_config
from pypto_serving.serving.utils.env import (
    configure_runtime_logging,
    graceful_shutdown_timeout_seconds,
)
from pypto_serving.tools.profile import (
    ProfileConfig,
    configure_profiler,
    create_profile_config,
    get_profiler,
    merge_profile,
    profile_span,
    start_profile,
    stop_profile,
)

if TYPE_CHECKING:
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig


_VALID_BACKENDS = {"npu"}
_LEGACY_SERVING_PROFILE_ENV = ("SA_PROFILE_OUTPUT", "SA_PROFILE_LEVEL")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pypto-serving",
        description=(
            "Start PyPTO Serving with an OpenAI-compatible API, or run offline "
            "generation with --prompt."
        ),
    )

    # Model
    parser.add_argument("--model", required=True, help="Path to the model directory.")
    parser.add_argument("--served-model-name", default=None, help="Model name used in the API. Defaults to the model directory name.")

    # Backend and device
    parser.add_argument("--backend", default="npu", choices=sorted(_VALID_BACKENDS), help="Inference backend (default: npu).")
    parser.add_argument("--platform", default="a2a3", help="NPU platform (default: a2a3).")
    parser.add_argument("--device", type=int, default=0, help="NPU device ID (default: 0).")
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated NPU device ids for the requested parallel placement.",
    )
    parser.add_argument(
        "--data-parallel-size",
        "--dp",
        type=int,
        default=1,
        help="Data-parallel size. DeepSeekV4 uses model-local attention DP.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        "--tp",
        type=int,
        default=1,
        help="Tensor-parallel group size.",
    )
    parser.add_argument(
        "--expert-parallel-size",
        "--ep",
        type=int,
        default=1,
        help="Expert-parallel group size.",
    )
    parser.add_argument(
        "--data-parallel-routing",
        default="least_pending_tokens",
        choices=["least_pending_tokens"],
        help="Data-parallel request routing policy.",
    )
    parser.add_argument(
        "--lm-head-tp", type=int, default=None,
        help="Vocabulary head TP, independent of attention TP (default: DP size for V4.1, 4 for V4 DSpark).",
    )
    parser.add_argument("--enable-eplb", action="store_true",
                        help="Enable DSpark expert load balancing on TP4/EP8 or TP4/EP16, including PD nodes.")
    parser.add_argument("--eplb-config", default=None,
                        help="EPLB operator options; requires --enable-eplb and a positive max_migration_bytes.")
    # Experimental maintenance overrides for validation harnesses. Internal
    # tuning fields are deliberately kept out of the operator surface.
    parser.add_argument("--eplb-tuning", default=None, help=argparse.SUPPRESS)
    # Dtype
    parser.add_argument("--dtype", default="bfloat16", help="Weight data type (default: bfloat16).")
    parser.add_argument("--kv-cache-dtype", default="bfloat16", help="KV cache data type. 'auto' follows --dtype (default: bfloat16).")

    # Runtime
    parser.add_argument("--kv-offload-bytes", type=int, default=0,
                        help="Instance-wide DDR prefix-cache capacity in bytes; zero disables offload.")
    parser.add_argument("--kv-offload-backend", choices=("simpler",), default="simpler",
                        help="DDR cache storage/transfer backend (default: simpler).")
    parser.add_argument("--max-model-len", type=int, default=1024, help="Maximum sequence length (prompt + generated; default: 1024).")
    parser.add_argument("--block-size", type=int, default=128, help="KV cache block size (default: 128).")
    parser.add_argument(
        "--npu-memory-utilization",
        type=float,
        default=0.90,
        help="Fraction of total NPU HBM the server is allowed to use "
        "(weights + activations + KV cache). Default: 0.90.",
    )
    parser.add_argument(
        "--ring-dep-pool",
        type=_parse_ring_value,
        default=None,
        metavar="N | N,N,N,N",
        help=(
            "Simpler ring dependency-edge pool capacity, applied per-dispatch "
            "through pypto's RunConfig. A single int broadcasts to all "
            "scope-depth rings; a comma-separated list of 4 ints sizes rings "
            "0..3 (a 0 entry leaves that ring at its default). Default: the "
            "pypto runtime default."
        ),
    )
    parser.add_argument(
        "--ring-task-window",
        type=_parse_ring_value,
        default=None,
        metavar="N | N,N,N,N",
        help=(
            "Simpler ring task-slot window (in-flight tasks), applied "
            "per-dispatch through pypto's RunConfig. A single int broadcasts "
            "to all scope-depth rings; a comma-separated list of 4 ints sizes "
            "rings 0..3 (a 0 entry leaves that ring at its default). Default: "
            "the pypto runtime default."
        ),
    )
    parser.add_argument(
        "--ring-heap",
        type=_parse_ring_value,
        default=None,
        metavar="N | N,N,N,N",
        help=(
            "Simpler per-ring output-heap size in bytes, applied per-dispatch "
            "through pypto's RunConfig. A single int broadcasts to all "
            "scope-depth rings; a comma-separated list of 4 ints sizes rings "
            "0..3 (a 0 entry leaves that ring at its default). Default: the "
            "pypto runtime default."
        ),
    )

    # Generation
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        metavar="TEXT",
        help=(
            "Offline generate mode: run the given prompt(s) to completion and "
            "exit instead of starting the server. Repeat the flag for multiple "
            "prompts (scheduled with continuous batching)."
        ),
    )
    parser.add_argument(
        "--generate-config",
        type=_parse_generate_config,
        default=None,
        metavar="JSON",
        help=(
            "GenerateConfig fields as a JSON object: max_new_tokens, min_tokens, "
            "temperature, top_p, top_k, stop, stream, ignore_eos. Generate "
            "mode: the run's sampling config. Serve mode: server-wide defaults "
            "for request fields that are omitted (default: GenerateConfig "
            "defaults, e.g. max_new_tokens 256, temperature 0.0, top_p 1.0)."
        ),
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=None,
        help=(
            "Maximum DeepSeek V4 MTP draft tokens per iteration. "
            "Any positive value enables MTP; 0 disables it (default: 0)."
        ),
    )
    parser.add_argument(
        "--speculative-config",
        type=_parse_speculative_config,
        default=None,
        metavar="JSON",
        help=(
            "Speculative decoding configuration as JSON. DeepSeek V4 supports "
            "method='mtp' with a positive num_speculative_tokens, and "
            "method='dspark' with its model-specific fixed draft width."
        ),
    )

    # V4.1 prefill
    parser.add_argument(
        "--bounded-decoder-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bounded Decoder Prefill replay for DeepSeek V4.1 (default: True).",
    )
    # Prefill/decode disaggregated serving
    parser.add_argument("--pd-role", choices=("prefill", "decode"), default=None)
    parser.add_argument("--pd-config", default=None, help="Shared PD deployment JSON.")
    parser.add_argument("--pd-node-id", default=None, help="Select a node when its role has multiple endpoints.")

    # Serving
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind the serving server (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Port for the serving server (default: 8000).")
    parser.add_argument(
        "--max-num-seqs", type=int, default=None,
        help="Max concurrent requests (default: 16; PD decode: 72).",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=None,
        help=(
            "Max tokens scheduled per iteration (default: V4.1 1024, other models 4096). "
            "V4.1 uses at most 4096 tokens per prefill iteration."
        ),
    )
    parser.add_argument(
        "--long-prefill-token-threshold",
        type=int,
        default=2048,
        help=(
            "Maximum tokens per request in one chunked-prefill scheduling step. "
            "DeepSeek V4 accepts 1024, 2048, 4096, or 8192; the final prompt "
            "chunk may be smaller (default: 2048). Ignored by PD decode nodes."
        ),
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable prefix caching (default: True). Use --no-enable-prefix-caching to disable.",
    )
    parser.add_argument(
        "--prefix-cache-retention-interval", type=int, default=8192,
        help="DSpark sparse checkpoint interval in source tokens (default: 8192; 0 disables periodic points).",
    )
    parser.add_argument(
        "--async-scheduling", action=argparse.BooleanOptionalAction, default=None,
        help="Overlap engine scheduling with execution (default: enabled for supported executors).",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable chunked prefill (default: True). Use --no-enable-chunked-prefill to disable.",
    )
    parser.add_argument(
        "--agent-scheduling-mode",
        choices=("disabled", "enforce"),
        default="disabled",
        help="Agent Session Scheduling mode (default: disabled). Enforce enables adaptive agent admission.",
    )
    parser.add_argument(
        "--agent-scheduling-config", type=json.loads, default={},
        help=(
            "Experimental Agent Session Scheduling policy bounds as a JSON object. "
            "Requires --agent-scheduling-mode enforce."
        ),
    )

    # Profiling
    parser.add_argument(
        "--profile",
        action="store_true",
        help=(
            "Enable on-demand SA profiling through POST /start_profile and "
            "POST /stop_profile."
        ),
    )
    parser.add_argument(
        "--profile-output",
        default=None,
        metavar="PATH",
        help="Profile output directory or .json path (default: ./profile_out).",
    )
    parser.add_argument(
        "--profile-level",
        default=None,
        metavar="LEVELS",
        help="Comma-separated profile levels: e2e, kernel, or verbose (default: e2e,kernel).",
    )

    # Misc
    parser.add_argument(
        "--show-startup-logs",
        action="store_true",
        help="Show model loading and kernel compilation logs. Startup logs are suppressed by default.",
    )
    return parser


def build_serving_engine_config(args: argparse.Namespace) -> EngineConfig:
    _validate_backend(args.backend)
    if args.pd_role and args.agent_scheduling_mode == "enforce":
        raise ValueError(
            "PD deployment does not support --agent-scheduling-mode enforce. "
            "Use --agent-scheduling-mode disabled."
        )
    if args.max_num_seqs is None:
        if args.pd_role:
            from pypto_serving.pd.config import default_max_num_seqs

            args.max_num_seqs = default_max_num_seqs(args.pd_role)
        else:
            args.max_num_seqs = 16

    from pypto_serving.serving.engine.async_engine import EngineConfig
    from pypto_serving.serving.agent_scheduling.admission import AgentSchedulingOptions

    agent_scheduling_config = AgentSchedulingOptions.from_mapping(args.agent_scheduling_config)
    if args.agent_scheduling_config and args.agent_scheduling_mode != "enforce":
        raise ValueError("--agent-scheduling-config requires --agent-scheduling-mode enforce")

    model_dir = str(Path(args.model).resolve())
    executor_kwargs: dict[str, object] = {}
    devices = parse_device_ids(args.devices, default_device=args.device)
    model_config_data = read_model_config(model_dir)
    model_family = detect_model_family(model_config_data)
    if args.max_num_batched_tokens is None:
        args.max_num_batched_tokens = 1024 if model_family == "deepseek_v41" else 4096
    eplb_config = _resolve_eplb_config(args, model_family, model_config_data)
    if model_family == "deepseek_v41":
        if args.agent_scheduling_mode != "disabled":
            raise ValueError(
                "DeepSeek V4.1 does not support Agent Session Scheduling. "
                "Use --agent-scheduling-mode disabled."
            )
        return _build_v41_engine_config(args, model_dir, model_config_data, devices)
    model_variant = _resolve_model_variant(args)
    _validate_prefill_chunk_size(
        model_family,
        args.long_prefill_token_threshold,
        variant=model_variant,
    )
    num_speculative_tokens = _resolve_num_speculative_tokens(args)
    if model_family == "deepseek_v4":
        executor_kwargs["compile_kernels"] = True
        executor_kwargs["num_speculative_tokens"] = num_speculative_tokens
    elif num_speculative_tokens or model_variant:
        raise ValueError(
            "--speculative-config/--num-speculative-tokens is only supported for DeepSeek V4"
        )
    # DSpark's attention DP/TP are model-local; the executor owns one EP-wide
    # worker group, with a replicated cache partition per attention group.
    dspark_variant = model_family == "deepseek_v4" and model_variant == "dspark"
    if dspark_variant:
        # The dspark world size is flag-driven: --ep is the rank count and the
        # executor freezes the kernel layout (import arguments, cache
        # partitions, packed-prefill capacity) from it.
        executor_kwargs["cache_ranks"] = args.expert_parallel_size
        executor_kwargs["tp_size"] = args.tensor_parallel_size
        executor_kwargs["lm_head_tp_size"] = 4 if args.lm_head_tp is None else args.lm_head_tp
        if eplb_config is not None:
            executor_kwargs["eplb_config"] = eplb_config
    parallel_config = ParallelConfig(
        data_parallel_size=1 if dspark_variant else args.data_parallel_size,
        tensor_parallel_size=1 if dspark_variant else args.tensor_parallel_size,
        expert_parallel_size=args.expert_parallel_size,
        enable_expert_parallel=args.expert_parallel_size > 1,
        devices=devices,
        data_parallel_routing=args.data_parallel_routing,
        placement_mode="overlapped" if model_family in ("deepseek_v4", "glm53") else "replica",
    )
    _validate_model_topology(
        model_family,
        args,
        parallel_config,
        config_data=model_config_data,
        variant=model_variant,
    )
    if args.agent_scheduling_mode != "disabled":
        dspark_agent_scheduling = (
            model_family == "deepseek_v4"
            and model_variant == "dspark"
            and num_speculative_tokens in (0, 7)
            and args.enable_prefix_caching
        )
        supported = parallel_config.num_replicas == 1 and (
            model_family == "qwen"
            or (model_family == "deepseek_v4" and model_variant != "dspark"
                and num_speculative_tokens == 1 and args.enable_prefix_caching)
            or dspark_agent_scheduling
        )
        if not supported:
            raise ValueError(
                "Agent Session Scheduling requires single-replica Qwen, standard DeepSeek V4 "
                "with MTP K=1 and prefix caching enabled, or DSpark K=0/K=7 "
                "with prefix caching enabled"
            )
    first_group = parallel_config.replica_device_groups[0]
    worker_device_ids = first_group if parallel_config.num_replicas == 1 else ()
    # DSpark rebuilds its private drafter context from a prefilled suffix.
    # Arbitrary-depth MTP still lacks a grouped prefix-cache contract.
    enable_prefix_cache = args.enable_prefix_caching
    if model_family == "deepseek_v4" and (
        num_speculative_tokens > 1 and model_variant != "dspark"
    ):
        enable_prefix_cache = False
    return EngineConfig(
        model_id=args.served_model_name or Path(args.model).name,
        model_dir=model_dir,
        platform=args.platform,
        device_id=first_group[0],
        device_ids=worker_device_ids,
        parallel_config=parallel_config,
        executor_cls=_executor_cls_for_model_family(model_family, variant=model_variant),
        executor_kwargs=executor_kwargs,
        runtime_config=_build_runtime_config(
            args,
            model_family=model_family,
            config_data=model_config_data,
        ),
        profile_config=_build_profile_config(args),
        max_num_running_reqs=args.max_num_seqs,
        max_num_scheduled_tokens=args.max_num_batched_tokens,
        long_prefill_token_threshold=args.long_prefill_token_threshold,
        enable_prefix_cache=enable_prefix_cache,
        enable_chunk_prefill=args.enable_chunked_prefill,
        async_scheduling=args.async_scheduling,
        agent_scheduling_mode=args.agent_scheduling_mode,
        agent_scheduling_config=agent_scheduling_config,
    )


def _resolve_eplb_config(args, model_family, model_config_data) -> EplbConfig | None:
    enabled = bool(getattr(args, "enable_eplb", False))
    raw = getattr(args, "eplb_config", None)
    tuning_raw = getattr(args, "eplb_tuning", None)
    if not enabled:
        if raw is not None:
            raise ValueError("--eplb-config requires --enable-eplb")
        if tuning_raw is not None:
            raise ValueError("--eplb-tuning requires --enable-eplb")
        return None
    if model_family != "deepseek_v4" or _resolve_model_variant(args) != "dspark":
        raise ValueError("--enable-eplb requires the DeepSeek V4 DSpark model variant")
    try:
        values = {} if raw is None else json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("--eplb-config must be a JSON object") from error
    if not isinstance(values, dict) or set(values) - EPLB_PUBLIC_FIELDS:
        raise ValueError(
            "--eplb-config accepts only the operator fields: "
            + ", ".join(sorted(EPLB_PUBLIC_FIELDS))
            + "; other EPLB tuning fields are internal")
    if tuning_raw is not None:
        try:
            tuning = json.loads(tuning_raw)
        except json.JSONDecodeError as error:
            raise ValueError("--eplb-tuning must be a JSON object") from error
        if not isinstance(tuning, dict) or set(tuning) - EPLB_INTERNAL_FIELDS:
            raise ValueError(
                "--eplb-tuning accepts only internal EPLB tuning fields: "
                + ", ".join(sorted(EPLB_INTERNAL_FIELDS)))
        values.update(tuning)
    config = EplbConfig(enabled=True, **values)
    config.validate_topology(
        logical_experts=int(model_config_data.get("n_routed_experts", 256)),
        ranks=args.expert_parallel_size, tp_size=args.tensor_parallel_size,
        execution_role=getattr(args, "pd_role", None) or "mixed",
    )
    return config


def _build_v41_engine_config(args, model_dir, raw, devices):
    """Resolve the V4.1 worker boundary before starting any device resources.

    Like DSpark placement, TP/DP are internal to one overlapped EP worker.
    The scheduler uses one cache partition per configured DP/EP rank instead of creating DP replicas.
    """
    from pypto_serving.config.types import KVCacheGroupSpec
    from pypto_serving.model.deepseek_v41.npu_runner import (
        MAX_PREFILL_TOKENS_PER_DP, MissingCompositeInterface, SegmentTopology, load_composite_bindings,
    )
    from pypto_serving.model.deepseek_v41.encoding import V41TextConfig
    from pypto_serving.model.deepseek_v41.weight_loader import RankPlacement, plan_layers
    from pypto_serving.serving.engine.async_engine import EngineConfig

    text = V41TextConfig.from_dict(raw)
    speculative = getattr(args, "speculative_config", None)
    legacy_speculative = getattr(args, "num_speculative_tokens", None)
    if legacy_speculative not in (None, 0):
        raise ValueError("V4.1 requires --speculative-config with method='dspark'")
    if speculative is None:
        dspark_tokens = 0
    else:
        if speculative.get("method") != "dspark":
            raise ValueError("V4.1 --speculative-config requires method='dspark'")
        dspark_tokens = speculative.get("num_speculative_tokens")
        if type(dspark_tokens) is not int or dspark_tokens != 5:
            raise ValueError("V4.1 DSpark requires num_speculative_tokens=5")
    if args.platform != "a5":
        raise ValueError("V4.1 M0 serving requires --platform a5")
    topology = (args.tensor_parallel_size, args.data_parallel_size, args.expert_parallel_size)
    if (args.tensor_parallel_size != 1 or args.data_parallel_size != args.expert_parallel_size
            or args.data_parallel_size not in (4, 8)
            or len(devices) != args.data_parallel_size):
        raise ValueError("V4.1 serving requires TP1 with matching DP/EP size 4 or 8")
    dp_size = args.data_parallel_size
    lm_head_tp = dp_size if getattr(args, "lm_head_tp", None) is None else args.lm_head_tp
    if type(lm_head_tp) is not int or lm_head_tp not in (1, 2, 4, 8) or dp_size % lm_head_tp:
        raise ValueError(
            f"V4.1 --lm-head-tp must be in (1, 2, 4, 8) and divide DP size {dp_size}, got {lm_head_tp}"
        )
    if text.vocab_size % lm_head_tp:
        raise ValueError(
            f"V4.1 --lm-head-tp {lm_head_tp} must divide vocab_size {text.vocab_size}"
        )
    if args.block_size != 128:
        raise ValueError("V4.1 serving requires --block-size 128")
    if not 0 < args.max_model_len <= text.max_position_embeddings:
        raise ValueError("V4.1 --max-model-len must fit the checkpoint position capacity")
    if args.max_num_seqs <= 0 or args.max_num_batched_tokens <= 0:
        raise ValueError("V4.1 batch and token capacities must be positive")

    parallel = ParallelConfig(
        data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=dp_size,
        enable_expert_parallel=True, placement_mode="overlapped", devices=devices,
        data_parallel_routing=args.data_parallel_routing,
    )
    # This resolver intentionally raises while the lib adapter is missing.
    # No default generic KV layout may be substituted for the V4.1 pools.
    if args.max_num_seqs > 12 * dp_size:
        raise ValueError("V4.1 supports at most 12 requests per DP partition")
    request_slots = (args.max_num_seqs + dp_size - 1) // dp_size
    bindings = load_composite_bindings(
        model_dir, args.max_model_len, dp_size=dp_size, lm_head_tp=lm_head_tp,
        request_slots=request_slots)
    bindings.require(plan_layers(raw), RankPlacement(0, tp_size=1, dp_size=dp_size, ep_size=dp_size))
    if bindings.segment_topology is None:
        raise MissingCompositeInterface("V4.1 bindings must declare the selected lib decode capacity")
    prefill_topology = SegmentTopology.for_prefill(
        dp=topology[1],
        max_tokens=min(args.max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP),
        lm_head_tp=lm_head_tp,
    )
    step_tokens = min(args.max_num_batched_tokens, prefill_topology.capacity)
    groups = tuple(bindings.cache_groups)
    if not groups or any(not isinstance(group, KVCacheGroupSpec) for group in groups):
        raise MissingCompositeInterface("V4.1 bindings must provide concrete grouped cache specifications")
    if any(group.num_partitions != dp_size for group in groups):
        raise ValueError(f"V4.1 cache groups must use {dp_size} logical DP partitions")
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("V4.1 cache group names must be unique")
    runtime = dataclasses.replace(
        _build_runtime_config(args, model_family="deepseek_v41", num_speculative_tokens=dspark_tokens),
        kv_cache_groups=groups,
        max_num_batched_tokens=step_tokens,
        max_prefill_tokens_per_request=step_tokens,
        requires_homogeneous_prefill_decode=True,
        supports_chunked_prefill_with_speculation=True,
        speculative_prefix_cache_replay_tokens=128,
        prefix_cache_replay_before_hit=True,
        prefill_chunk_alignment=args.block_size if args.enable_prefix_caching else 1,
    )
    return EngineConfig(
        model_id=args.served_model_name or Path(model_dir).name,
        model_dir=model_dir,
        platform=args.platform,
        device_id=devices[0],
        device_ids=devices,
        parallel_config=parallel,
        executor_cls=_executor_cls_for_model_family("deepseek_v41"),
        executor_kwargs={"lm_head_tp_size": lm_head_tp},
        runtime_config=runtime,
        profile_config=_build_profile_config(args),
        max_num_running_reqs=args.max_num_seqs,
        max_num_scheduled_tokens=step_tokens,
        long_prefill_token_threshold=args.long_prefill_token_threshold,
        # Pipelining needs independently owned mutable snapshots and tickets.
        enable_prefix_cache=args.enable_prefix_caching,
        async_scheduling=False,
        enable_chunk_prefill=args.enable_chunked_prefill,
    )


def _build_runtime_config(
    args: argparse.Namespace,
    *,
    model_family: str = "qwen",
    config_data: dict[str, object] | None = None,
    num_speculative_tokens: int | None = None,
):
    if num_speculative_tokens is None:
        num_speculative_tokens = _resolve_num_speculative_tokens(args)
    kv_dtype = args.kv_cache_dtype
    if kv_dtype == "auto":
        kv_dtype = args.dtype

    kv_cache_groups = ()
    max_prefill_tokens_per_request = None
    prefill_chunk_size_choices = ()
    supports_chunked_prefill_with_speculation = True
    speculative_prefix_cache_replay_tokens = 0
    requires_homogeneous_prefill_decode = False
    if model_family == "deepseek_v4" and _resolve_model_variant(args) == "dspark":
        from pypto_serving.model.deepseek_dspark.npu_runner import (
            DSPARK_PREFILL_MAX_TOKENS,
            DSPARK_SLIDING_WINDOW,
            build_dspark_cache_group_specs,
        )

        config_data = config_data or {}
        compress_ratios = config_data.get("compress_ratios")
        if not isinstance(compress_ratios, list):
            compress_ratios = None
        num_hidden_layers = int(config_data.get("num_hidden_layers", 43))
        max_prefill_tokens_per_request = min(DSPARK_PREFILL_MAX_TOKENS, args.max_num_batched_tokens)
        if (args.pd_role != "decode" and args.enable_chunked_prefill
                and args.long_prefill_token_threshold > 0):
            max_prefill_tokens_per_request = min(
                max_prefill_tokens_per_request, args.long_prefill_token_threshold,
            )
        cache_partitions = args.expert_parallel_size // args.tensor_parallel_size
        kv_cache_groups = build_dspark_cache_group_specs(
            num_hidden_layers,
            compress_ratios,
            max_seq_len=args.max_model_len,
            max_prefill_tokens=max_prefill_tokens_per_request,
            partitions=cache_partitions,
            max_requests_per_partition=(
                (args.max_num_seqs + cache_partitions - 1) // cache_partitions
                if args.max_num_seqs is not None else None
            ),
            decode_only=args.pd_role == "decode",
            prefill_only=args.pd_role == "prefill",
            num_speculative_tokens=num_speculative_tokens,
        )
        if num_speculative_tokens:
            speculative_prefix_cache_replay_tokens = DSPARK_SLIDING_WINDOW
    elif model_family == "deepseek_v4":
        from pypto_serving.model.deepseek.npu_executor import (
            load_deepseek_v4_serving_contract,
        )
        from pypto_serving.model.deepseek.npu_runner import (
            build_deepseek_v4_cache_group_specs,
            deepseek_v4_decode_layout,
        )

        kernel_contract = load_deepseek_v4_serving_contract()
        config_data = config_data or {}
        compress_ratios = config_data.get("compress_ratios")
        if not isinstance(compress_ratios, list):
            compress_ratios = None
        num_hidden_layers = int(config_data.get("num_hidden_layers", 43))
        layout = deepseek_v4_decode_layout(num_speculative_tokens)
        kv_cache_groups = build_deepseek_v4_cache_group_specs(
            num_hidden_layers,
            compress_ratios,
            decode_batch=layout.decode_batch,
            enable_mtp=num_speculative_tokens == 1,
            max_seq_len=args.max_model_len,
        )
        max_prefill_tokens_per_request = int(
            kernel_contract.max_prefill_tokens_per_request
        )
        prefill_chunk_size_choices = PREFILL_CHUNK_SIZE_CHOICES
        requires_homogeneous_prefill_decode = bool(
            kernel_contract.requires_homogeneous_prefill_decode
        )

    runtime = RuntimeConfig(
        page_size=args.block_size,
        max_batch_size=args.max_num_seqs,
        max_seq_len=args.max_model_len,
        device="cpu",
        kv_dtype=kv_dtype,
        weight_dtype=args.dtype,
        npu_memory_utilization=args.npu_memory_utilization,
        kv_offload_bytes=args.kv_offload_bytes,
        kv_offload_backend=args.kv_offload_backend,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_prefill_tokens_per_request=max_prefill_tokens_per_request,
        prefill_chunk_size_choices=prefill_chunk_size_choices,
        bounded_decoder_replay=args.bounded_decoder_replay,
        supports_chunked_prefill_with_speculation=supports_chunked_prefill_with_speculation,
        speculative_prefix_cache_replay_tokens=speculative_prefix_cache_replay_tokens,
        prefix_cache_retention_interval=args.prefix_cache_retention_interval,
        requires_homogeneous_prefill_decode=requires_homogeneous_prefill_decode,
        num_speculative_tokens=num_speculative_tokens,
        kv_cache_groups=kv_cache_groups,
        ring_dep_pool=args.ring_dep_pool,
        ring_task_window=args.ring_task_window,
        ring_heap=args.ring_heap,
    )
    if model_family == "glm53":
        from pypto_serving.model.glm53.kernel_api import build_glm53_runtime_config

        return build_glm53_runtime_config(
            runtime, tp_size=args.tensor_parallel_size,
            max_num_running_reqs=args.max_num_seqs,
            max_num_scheduled_tokens=args.max_num_batched_tokens,
            enable_chunk_prefill=args.enable_chunked_prefill,
            long_prefill_token_threshold=args.long_prefill_token_threshold,
        )
    return runtime


def _resolve_model_variant(args: argparse.Namespace) -> str:
    """Return the DeepSeek V4 serving variant selected by the speculative config."""
    speculative_config = getattr(args, "speculative_config", None)
    if speculative_config is None:
        return ""
    method = speculative_config.get("method")
    if method in ("mtp", "dspark"):
        return str(method)
    raise ValueError(
        "DeepSeek V4 --speculative-config requires method='mtp' or method='dspark'"
    )


def _resolve_num_speculative_tokens(args: argparse.Namespace) -> int:
    """Resolve the vLLM-style config and deprecated standalone alias."""
    speculative_config = getattr(args, "speculative_config", None)
    configured = getattr(args, "num_speculative_tokens", None)
    if speculative_config is not None:
        if configured is not None:
            raise ValueError("--speculative-config cannot be combined with --num-speculative-tokens")
        method = speculative_config.get("method")
        if method == "dspark":
            dspark_tokens = speculative_config.get("num_speculative_tokens", 0)
            if isinstance(dspark_tokens, bool) or not isinstance(dspark_tokens, int) or dspark_tokens < 0:
                raise ValueError("DSpark num_speculative_tokens must be a non-negative integer")
            return dspark_tokens
        if method != "mtp":
            raise ValueError("DeepSeek V4 --speculative-config requires method='mtp'")
        if "num_speculative_tokens" not in speculative_config:
            raise ValueError(
                "DeepSeek V4 --speculative-config requires num_speculative_tokens"
            )
        configured = speculative_config["num_speculative_tokens"]
        if isinstance(configured, bool) or not isinstance(configured, int):
            raise ValueError("num_speculative_tokens must be an integer")
        if configured <= 0:
            raise ValueError("num_speculative_tokens must be positive")
        return configured

    if configured is None:
        return 0
    configured = int(configured)
    if configured < 0:
        raise ValueError("--num-speculative-tokens must be non-negative")
    return configured


def _parse_ring_value(value: str) -> int | list[int]:
    """Parse a ring-sizing CLI value: one int or a comma-separated per-ring list.

    A single int broadcasts to all scope-depth rings; ``a,b,c,d`` sizes rings
    0..3 (a ``0`` entry leaves that ring at its default). Deeper constraints
    (power-of-two minimums, entry count) are enforced by pypto's ``RunConfig``
    at engine start.
    """
    parts = [part.strip() for part in value.split(",")]
    if not all(parts):
        raise argparse.ArgumentTypeError(
            f"ring value must be an int or comma-separated ints, got {value!r}"
        )
    try:
        sizes = [int(part) for part in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"ring value must be an int or comma-separated ints, got {value!r}"
        ) from None
    if any(size < 0 for size in sizes):
        raise argparse.ArgumentTypeError(f"ring sizes must be non-negative, got {value!r}")
    return sizes[0] if len(sizes) == 1 else sizes


def _parse_speculative_config(value: str) -> dict[str, object]:
    """Parse one vLLM-style speculative decoding JSON object."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"--speculative-config must be valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--speculative-config must be a JSON object")
    return parsed


def _parse_generate_config(value: str) -> dict[str, object]:
    """Parse the --generate-config JSON object (GenerateConfig fields)."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"--generate-config must be valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--generate-config must be a JSON object")
    return parsed


def _build_generate_config(data: dict[str, object] | None) -> GenerateConfig:
    """Materialise the parsed --generate-config into a GenerateConfig."""
    if data is None:
        return GenerateConfig()
    valid_fields = {field.name for field in dataclasses.fields(GenerateConfig)}
    unknown = set(data) - valid_fields
    if unknown:
        raise ValueError(
            f"--generate-config has unknown fields: {sorted(unknown)}; "
            f"valid fields: {sorted(valid_fields)}"
        )
    options = dict(data)
    _validate_generate_config_options(options)
    if isinstance(options.get("stop"), list):
        options["stop"] = tuple(options["stop"])
    return GenerateConfig(**options)


def _validate_generate_config_options(options: dict[str, object]) -> None:
    """Check value types and ranges before the engine starts.

    ``argparse`` only verifies that ``--generate-config`` is a JSON object;
    without this gate ``{"stream": "false"}`` would be truthy and enable
    streaming, ``{"stop": "END"}`` would later split into three one-character
    stop strings, and ``{"max_new_tokens": 2.5}`` would only fail deep inside
    the scheduler.
    """

    def is_number(value: object) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def is_positive_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    checks: dict[str, tuple[str, object]] = {
        "max_new_tokens": ("a positive int", is_positive_int),
        "min_tokens": ("a non-negative int", lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0),
        "temperature": ("a non-negative number", lambda v: is_number(v) and v >= 0),
        "top_p": ("a number in (0, 1]", lambda v: is_number(v) and 0 < v <= 1),
        "top_k": ("a positive int or null", lambda v: v is None or is_positive_int(v)),
        "seed": (
            "a non-negative int or null",
            lambda v: v is None
            or (isinstance(v, int) and not isinstance(v, bool) and v >= 0),
        ),
        "stop": ("a list of strings", lambda v: isinstance(v, list) and all(isinstance(item, str) for item in v)),
        "stream": ("a boolean", lambda v: isinstance(v, bool)),
        "ignore_eos": ("a boolean", lambda v: isinstance(v, bool)),
    }
    for name, (expected, check) in checks.items():
        if name in options and not check(options[name]):
            raise ValueError(
                f"--generate-config field {name!r} must be {expected}; "
                f"got {options[name]!r}"
            )


def _build_profile_config(args: argparse.Namespace) -> ProfileConfig:
    if not args.profile and (args.profile_output is not None or args.profile_level is not None):
        raise ValueError("--profile-output and --profile-level require --profile")
    output = Path(args.profile_output or "./profile_out").expanduser().resolve()
    return create_profile_config(
        enabled=args.profile,
        output=output,
        levels=args.profile_level or "e2e,kernel",
    )


def _warn_deprecated_serving_profile_env(args: argparse.Namespace) -> None:
    """Warn when legacy profile environment variables cannot enable HTTP profiling."""
    if args.profile:
        return
    legacy_vars = [name for name in _LEGACY_SERVING_PROFILE_ENV if name in os.environ]
    if not legacy_vars:
        return
    print(
        "WARNING: "
        f"{', '.join(legacy_vars)} are deprecated for HTTP serving and are ignored "
        "without --profile. Use --profile with --profile-output/--profile-level instead.",
        file=sys.stderr,
        flush=True,
    )


def _executor_cls_for_model_family(model_family: str, *, variant: str = "") -> str:
    """Map model family metadata to the worker executor class id."""
    if model_family == "deepseek_v41":
        return "PyptoDeepSeekV41Executor"
    if model_family == "glm53":
        return "PyptoGlm53Executor"
    if model_family == "deepseek_v4":
        if variant == "dspark":
            return "PyptoDeepSeekV4DSparkExecutor"
        return "PyptoDeepSeekV4Executor"
    return "PyptoQwen14BExecutor"


def _validate_prefill_chunk_size(
    model_family: str,
    chunk_size: object,
    *,
    variant: str = "",
) -> None:
    """Reject unsupported user-configured DeepSeek prefill chunk sizes."""
    if model_family != "deepseek_v4" or variant == "dspark":
        return
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size not in PREFILL_CHUNK_SIZE_CHOICES
    ):
        choices = ", ".join(str(size) for size in PREFILL_CHUNK_SIZE_CHOICES)
        raise ValueError(
            "--long-prefill-token-threshold must be one of "
            f"({choices}) for DeepSeek V4, got {chunk_size}"
        )


def _validate_model_topology(
    model_family: str,
    args: argparse.Namespace,
    parallel_config,
    *,
    config_data: dict[str, object] | None = None,
    variant: str = "",
) -> None:
    """Validate model-specific serving topology constraints."""
    if model_family == "glm53":
        from pypto_serving.model.glm53.kernel_api import validate_topology

        validate_topology(
            parallel_config.tensor_parallel_size, parallel_config.expert_parallel_size,
            parallel_config.data_parallel_size, parallel_config.devices,
        )
        return
    if model_family != "deepseek_v4":
        return
    if variant == "dspark":
        _validate_dspark_topology(args)
        return
    if config_data is None:
        config_data = read_model_config(Path(args.model).resolve())
    quantization = config_data.get("quantization_config") or {}
    if quantization.get("quant_method") != "compressed-tensors":
        raise ValueError(
            "DeepSeekV4 serving requires the quantized W8A8 compressed-tensors checkpoint "
            "such as /data/models/dsv4-flash-w8a8; the original checkpoint is too large for 8 NPUs."
        )
    if (
        parallel_config.placement_mode != "overlapped"
        or parallel_config.data_parallel_size != 8
        or parallel_config.expert_parallel_size != 8
        or parallel_config.tensor_parallel_size != 1
    ):
        raise ValueError("DeepSeekV4 serving requires --dp 8 --ep 8 with --tp 1 (the default)")
    if len(parallel_config.devices) != 8:
        raise ValueError("DeepSeekV4 serving requires exactly 8 NPU device ids")
    if args.block_size != 128:
        raise ValueError("DeepSeekV4 kernels require --block-size 128")
    from pypto_serving.model.deepseek.npu_runner import deepseek_v4_decode_layout

    layout = deepseek_v4_decode_layout(_resolve_num_speculative_tokens(args))
    max_global_batch = layout.ranks * layout.decode_batch
    if args.max_num_seqs > max_global_batch:
        raise ValueError(
            "DeepSeekV4 decode kernels support at most "
            f"--max-num-seqs {max_global_batch} ({layout.decode_batch} per rank)"
        )
    max_model_len = layout.decode_csa_state_table_blocks * layout.c4_state_block_size
    if args.max_model_len > max_model_len:
        raise ValueError(
            "DeepSeekV4 pypto-lib decode CSA state tables currently support at most "
            f"--max-model-len {max_model_len}. Increase the decode CSA state table depth "
            "in pypto-lib before serving longer contexts."
        )


def _validate_dspark_topology(args: argparse.Namespace) -> None:
    """Validate one local topology shared by the node's execution stages."""
    from pypto_serving.model.deepseek_dspark.npu_runner import (
        DSparkCacheLayout,
        DSPARK_MAX_SEQ_LEN,
    )

    ranks = args.expert_parallel_size
    lm_head_tp = 4 if args.lm_head_tp is None else args.lm_head_tp
    layout = DSparkCacheLayout.for_ranks(
        ranks, tp_size=args.tensor_parallel_size, lm_head_tp_size=lm_head_tp,
    )
    partitions = layout.partitions
    if args.data_parallel_size != partitions:
        raise ValueError(f"DSpark serving requires --dp {partitions} with --ep {ranks}")
    if len(parse_device_ids(args.devices, default_device=args.device)) != ranks:
        raise ValueError(f"DSpark serving requires exactly {ranks} NPU device ids")
    if args.block_size != 32:
        raise ValueError("DSpark kernels require --block-size 32")
    max_global_batch = partitions * layout.decode_capacity
    if args.max_num_seqs > max_global_batch:
        raise ValueError(
            "DSpark decode kernels support at most "
            f"--max-num-seqs {max_global_batch} ({layout.decode_capacity} per attention group)"
        )
    if args.max_model_len > DSPARK_MAX_SEQ_LEN:
        raise ValueError(
            "DSpark decode cache tables currently support at most "
            f"--max-model-len {DSPARK_MAX_SEQ_LEN}."
        )


def run_serve(
    config: EngineConfig,
    generate_config: GenerateConfig,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> None:
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    configure_runtime_logging()
    try:
        import uvicorn
    except ImportError as e:
        raise ImportError("Serving mode requires uvicorn. Install with: pip install uvicorn") from e

    from pypto_serving.model.tokenizer import load_tokenizer
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine
    from pypto_serving.serving.server.server import create_serving_app

    model_id = config.model_id
    configure_profiler(
        config.profile_config,
        process_name="pypto-serving-api",
        initially_active=False,
    )
    tokenizer = load_tokenizer(config.model_dir)
    async_engine = AsyncLLMEngine(
        config=config,
        tokenizer=tokenizer
    )

    app = create_serving_app(async_engine, model_id, generate_config)

    @app.on_event("startup")
    async def startup():
        await async_engine.start()

    @app.on_event("shutdown")
    async def shutdown():
        await async_engine.stop()
        merge_profile()

    print(f"Starting PyPTO serving on {host}:{port}")
    print(f"  Model: {model_id} (loaded in worker process)")
    print(f"  Platform: {config.platform}, Device groups: {_format_device_groups(config)}")
    print(f"  Parallelism: {_format_parallelism(config)}")
    print(f"  Max running requests: {config.max_num_running_reqs}")
    print(f"  Max scheduled tokens/iter: {config.max_num_scheduled_tokens}")
    print(f"  Configured prefill chunk size: {config.long_prefill_token_threshold}")
    runtime = config.runtime_config
    model_prefill_limit = (
        runtime.max_prefill_tokens_per_request
        if runtime is not None
        else None
    )
    print(
        "  Model prefill token limit: "
        f"{model_prefill_limit if model_prefill_limit is not None else 'unlimited'}"
    )
    prefill_limits = [config.max_num_scheduled_tokens]
    if config.enable_chunk_prefill and config.long_prefill_token_threshold > 0:
        prefill_limits.append(config.long_prefill_token_threshold)
    if model_prefill_limit is not None:
        prefill_limits.append(model_prefill_limit)
    print(f"  Effective prefill chunk size: {min(prefill_limits)}")
    if runtime is not None and runtime.num_speculative_tokens > 0:
        speculation_support = (
            "supported"
            if runtime.supports_chunked_prefill_with_speculation
            else "unsupported"
        )
        print(f"  Chunked prefill with speculative decoding: {speculation_support}")
    print(f"  Prefix cache: {'enabled' if config.enable_prefix_cache else 'disabled'}")
    print(f"  Chunk prefill: {'enabled' if config.enable_chunk_prefill else 'disabled'}")
    endpoints = "/v1/completions, /v1/chat/completions, /v1/models, /health, /metrics"
    if get_profiler().enabled:
        endpoints += ", /start_profile, /stop_profile"
    print(f"  Endpoints: {endpoints}")

    log_config = create_uvicorn_log_config(["/metrics", "/metrics/json"])
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        log_config=log_config,
        timeout_graceful_shutdown=max(1, round(graceful_shutdown_timeout_seconds())),
    )


def run_generate(
    config: EngineConfig,
    prompts: list[str],
    generate_config: GenerateConfig,
) -> None:
    """Run offline generation through the serving engine, then exit.

    Offline and online generation share one engine: the prompts go through the
    same AsyncLLMEngine, scheduler, and worker as HTTP requests.
    """
    import asyncio
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for _n in ("simpler_setup", "pypto", "simpler"):
        logging.getLogger(_n).setLevel(logging.WARNING)

    from pypto_serving.model.tokenizer import load_tokenizer
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine

    if generate_config.stream and len(prompts) > 1:
        raise ValueError("--generate-config stream=true requires a single --prompt")

    configure_profiler(
        config.profile_config,
        process_name="pypto-serving-generate",
        initially_active=False,
    )
    tokenizer = load_tokenizer(config.model_dir)
    async_engine = AsyncLLMEngine(config=config, tokenizer=tokenizer)

    print(f"Generating {len(prompts)} prompt(s): model={config.model_id}")
    asyncio.run(_run_generation(async_engine, config, prompts, generate_config))


async def _run_generation(
    engine: AsyncLLMEngine,
    config: EngineConfig,
    prompts: list[str],
    generate_config: GenerateConfig,
) -> None:
    import time

    await engine.start()
    profile_enabled = config.profile_config.enabled
    try:
        if profile_enabled:
            # Mirror the HTTP profile endpoints: start the main-process
            # recorder as well as every worker's. The recorder was configured
            # initially_active=False, so without this the cli.generate,
            # scheduler, and engine spans would be missing from the trace and
            # only the worker fragments would merge.
            start_profile()
            await engine.start_profile()
        started = time.perf_counter()
        with profile_span(
            "cli.generate",
            cat="request",
            args={
                "model_id": config.model_id,
                "num_prompts": len(prompts),
                "max_new_tokens": generate_config.max_new_tokens,
                "stream": generate_config.stream,
            },
        ):
            num_tokens = await _generate_prompts(engine, prompts, generate_config)
        elapsed = time.perf_counter() - started
        print(
            f"[generate] {num_tokens} tokens in {elapsed:.2f}s "
            f"({num_tokens / elapsed:.1f} tok/s)"
        )
    finally:
        # Profiling cleanup must not strand the worker process and device:
        # engine.stop() runs even when stop_profile/merge_profile raise.
        try:
            if profile_enabled:
                await engine.stop_profile()
                stop_profile()
                merge_profile()
        finally:
            await engine.stop()


async def _generate_prompts(
    engine: AsyncLLMEngine,
    prompts: list[str],
    generate_config: GenerateConfig,
) -> int:
    """Generate all prompts; returns the total number of completion tokens."""
    if generate_config.stream:
        return await _generate_stream(engine, prompts[0], generate_config)

    results = await engine.generate_batch(prompts, generate_config)
    for index, result in enumerate(results):
        print(f"-- prompt {index + 1}/{len(prompts)} --")
        print(f"text: {result.text}")
        token_ids = result.token_ids
        print(f"token_ids: {token_ids[:64]}{'...' if len(token_ids) > 64 else ''}")
        print(f"finish_reason: {result.finish_reason}")
    return sum(len(result.token_ids) for result in results)


async def _generate_stream(
    engine: AsyncLLMEngine,
    prompt: str,
    generate_config: GenerateConfig,
) -> int:
    request_id = engine.generate_request_id()
    previous_text = ""
    token_count = 0
    async for output in engine.add_request(request_id, prompt, generate_config):
        delta = output.text[len(previous_text):] if output.text else ""
        previous_text = output.text or previous_text
        if output.token_id is not None:
            token_count += 1
        if delta:
            print(delta, end="", flush=True)
        if output.finished:
            print()
            print(f"finish_reason: {engine.normalize_finish_reason(output.finish_reason)}")
            token_count = output.completion_tokens or token_count
    return token_count


def _format_device_groups(config: EngineConfig) -> str:
    parallel_config = config.parallel_config
    if parallel_config is None:
        return str(list(config.worker_device_ids()))
    return str([list(group) for group in parallel_config.replica_device_groups])


def _format_parallelism(config: EngineConfig) -> str:
    parallel_config = config.parallel_config
    if parallel_config is None:
        return f"replicas=1, worker_group_size={len(config.worker_device_ids())}"
    return (
        f"mode={parallel_config.placement_mode}, replicas={parallel_config.num_replicas}, "
        f"dp={parallel_config.data_parallel_size}, tp={parallel_config.tensor_parallel_size}, "
        f"ep={parallel_config.expert_parallel_size}"
    )


def _validate_backend(backend: str) -> None:
    if backend != "npu":
        raise ValueError(f"Only NPU backend is supported, got: {backend}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _warn_deprecated_serving_profile_env(args)

    with _startup_log_context(enabled=not args.show_startup_logs):
        config = build_serving_engine_config(args)
        generate_config = _build_generate_config(args.generate_config)

    if args.pd_role:
        from pypto_serving.pd.integration import run

        run(args, config, generate_config)
    elif args.pd_config or args.pd_node_id:
        raise ValueError("PD options require --pd-role")
    elif args.prompt:
        run_generate(config, prompts=args.prompt, generate_config=generate_config)
    else:
        run_serve(
            config,
            generate_config,
            host=args.host,
            port=args.port,
        )
    return 0


@contextlib.contextmanager
def _startup_log_context(*, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return

    old_log_level = os.environ.get("PTO_LOG_LEVEL")
    os.environ.setdefault("PTO_LOG_LEVEL", "error")
    sys.stdout.flush()
    sys.stderr.flush()
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)
        if old_log_level is None:
            os.environ.pop("PTO_LOG_LEVEL", None)
        else:
            os.environ["PTO_LOG_LEVEL"] = old_log_level


if __name__ == "__main__":
    raise SystemExit(main())
