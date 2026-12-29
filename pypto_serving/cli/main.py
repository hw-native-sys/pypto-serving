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
from typing import TYPE_CHECKING

from pypto_serving.cli.engine_config import build_serving_engine_config
from pypto_serving.config.types import GenerateConfig, RuntimeConfig
from pypto_serving.observability import pd_diag
from pypto_serving.observability.servingbench_trace import add_trace_argument, trace_session
from pypto_serving.observability.access_log import create_uvicorn_log_config
from pypto_serving.serving.utils.env import (
    configure_runtime_logging,
    graceful_shutdown_timeout_seconds,
)
from pypto_serving.tools.profile import (
    configure_profiler,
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

    add_trace_argument(parser)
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
    parser.add_argument(
        "--engram-storage",
        dest="engram_storage",
        choices=("host", "device"),
        default="host",
        help="Engram table lookup placement for DeepSeek V4.1 A3 (default: host).",
    )

    # Runtime
    parser.add_argument("--kv-offload-bytes", type=int, default=0,
                        help="Instance-wide DDR prefix-cache capacity in bytes; zero disables offload.")
    parser.add_argument("--moe-offload-expert-slots", type=int, default=0,
                        help="Per-rank HBM expert slots for DeepSeek V4 Flash W8A8 AR only (0 disables). "
                             "Set at most one nonzero MoE offload option.")
    parser.add_argument("--moe-offload-cache-bytes", type=int, default=0,
                        help="Per-rank HBM budget in bytes for DeepSeek V4 Flash W8A8 AR only (0 disables). "
                             "Covers expert weights and scales, excluding slot_state. "
                             "Set at most one nonzero MoE offload option.")
    parser.add_argument("--kv-offload-backend", choices=("simpler",), default="simpler",
                        help="DDR cache storage/transfer backend (default: simpler).")
    parser.add_argument("--kv-ssd-bytes", type=int, default=0,
                        help="Local SSD prefix-cache capacity in bytes; zero disables SSD offload.")
    parser.add_argument("--kv-ssd-path", default=None,
                        help="Existing local SSD directory for this A5 V4.1 instance.")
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
        "--chip-runtime", choices=("tensormap_and_ringbuffer", "host_build_graph"),
        help="Chip runtime for PROGRAM kernels. Defaults to the model's runtime.",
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
        type=_parse_json_object,
        default=None,
        metavar="JSON",
        help=(
            "GenerateConfig fields as a JSON object: max_new_tokens, min_tokens, "
            "temperature, top_p, top_k, stop, stream, ignore_eos. Generate "
            "mode: the run's sampling config. Serve mode: server-wide defaults "
            "for request fields that are omitted (default: GenerateConfig "
            "defaults; DeepSeek V4.1 chat defaults max_new_tokens to "
            "--max-model-len while /v1/completions keeps 256, and A5 defaults "
            "temperature to 1.0 vs 0.0 otherwise)."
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
        type=_parse_json_object,
        default=None,
        metavar="JSON",
        help=(
            "Speculative decoding configuration as JSON. DeepSeek V4 supports "
            "method='mtp' with a positive num_speculative_tokens, or method='dspark'. "
            "V4.1 DSpark requires num_speculative_tokens from 1 to 7."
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
        help=(
            "Max concurrent requests per DP partition (node total for V4.1 A3) "
            "(default: 16; V4.1: 16; V4: 4; PD decode: 72)."
        ),
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=None,
        help=(
            "Max tokens scheduled per DP partition per iteration "
            "(default: 4096; global step budget scales by DP size)."
        ),
    )
    parser.add_argument(
        "--long-prefill-token-threshold",
        type=int,
        default=None,
        help=(
            "Maximum tokens per request in one chunked-prefill scheduling step. "
            "DeepSeek V4 accepts 1024, 2048, 4096, or 8192; the final prompt "
            "chunk may be smaller (default: 2048, or per-DP --max-num-batched-tokens "
            "for DeepSeek V4.1). Ignored by PD decode nodes."
        ),
    )
    parser.add_argument(
        "--enable-dplb", action=argparse.BooleanOptionalAction, default=False,
        help=(
            "Balance grouped DP admission by request count and KV length (default: off). "
            "In PD mode, consider reusable prefixes on Prefill and runnable pressure on Decode."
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


def _parse_json_object(value: str) -> dict[str, object]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"must be valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def _build_generate_config(
    data: dict[str, object] | None,
    *,
    default_temperature: float = 0.0,
) -> GenerateConfig:
    """Materialise the parsed --generate-config into a GenerateConfig."""
    if data is None:
        return GenerateConfig(temperature=default_temperature)
    valid_fields = {field.name for field in dataclasses.fields(GenerateConfig)}
    unknown = set(data) - valid_fields
    if unknown:
        raise ValueError(
            f"--generate-config has unknown fields: {sorted(unknown)}; "
            f"valid fields: {sorted(valid_fields)}"
        )
    options = dict(data)
    _validate_generate_config_options(options)
    if "temperature" not in options:
        options["temperature"] = default_temperature
    if isinstance(options.get("stop"), list):
        options["stop"] = tuple(options["stop"])
    return GenerateConfig(**options)


def _build_runtime_config(
    args: argparse.Namespace,
    *,
    model_family: str = "qwen",
    num_speculative_tokens: int | None = None,
) -> RuntimeConfig:
    """Keep the runtime-only test entry point backed by the shared builder."""
    from pypto_serving.cli.engine_config import _build_runtime_config as build_runtime_config
    from pypto_serving.model.serving_config import SelectedModel

    default_tokens = 0 if num_speculative_tokens is None else num_speculative_tokens
    selected = SelectedModel(lambda _options: None, default_tokens, 4096)
    return build_runtime_config(args, selected)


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


def run_serve(
    config: EngineConfig,
    generate_config: GenerateConfig,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    chat_default_max_new_tokens: int | None = None,
    install_trace=None,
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

    app = create_serving_app(
        async_engine,
        model_id,
        generate_config,
        chat_default_max_new_tokens=chat_default_max_new_tokens,
    )

    @app.on_event("startup")
    async def startup():
        await async_engine.start()

    @app.on_event("shutdown")
    async def shutdown():
        await async_engine.stop()
        merge_profile()

    if install_trace is not None:
        install_trace(app)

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
        timeout_keep_alive=120,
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
    if pd_diag.standalone():
        with pd_diag.lifecycle(request_id, "generate_complete"):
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
    else:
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.servingbench_trace is not None and args.pd_role and args.prompt:
        parser.error("--pd-role cannot trace offline prompts")
    _warn_deprecated_serving_profile_env(args)

    with _startup_log_context(enabled=not args.show_startup_logs):
        config = build_serving_engine_config(args)
        generate_config = _build_generate_config(
            args.generate_config,
            default_temperature=config.default_temperature,
        )
        config.sampling_capabilities().validate(generate_config)
        chat_default_max_new_tokens = (
            None
            if args.generate_config and "max_new_tokens" in args.generate_config
            else config.default_chat_max_new_tokens
        )

    if args.pd_role:
        from pypto_serving.pd.integration import run

        run(args, config, generate_config, chat_default_max_new_tokens=chat_default_max_new_tokens)
    elif args.pd_config or args.pd_node_id:
        raise ValueError("PD options require --pd-role")
    elif args.prompt:
        with trace_session("offline", args.servingbench_trace):
            run_generate(config, prompts=args.prompt, generate_config=generate_config)
    else:
        with trace_session("mixed", args.servingbench_trace) as install:
            run_serve(
                config,
                generate_config,
                host=args.host,
                port=args.port,
                chat_default_max_new_tokens=chat_default_max_new_tokens,
                **({"install_trace": install} if args.servingbench_trace is not None else {}),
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
