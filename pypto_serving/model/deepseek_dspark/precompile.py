# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only JIT precompilation for DeepSeek V4 DSpark serving programs.

Compiles the DSpark prefill, decode, bootstrap, drafter, and markov programs
into PyPTO's persistent JIT cache (``PYPTO_CACHE=1`` / ``PYPTO_CACHE_DIR``)
using canonical logical device IDs ``[0, ..., ep - 1]`` without acquiring NPU
devices. Subsequent serving launches on any physical ``ep``-card subset reuse
the cached artifacts via :class:`KernelCompiler`'s canonical-device rebinding.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import time

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config

from .npu_executor import _find_pypto_lib_dspark_dir, load_dspark_kernel_modules
from .npu_runner import DSparkCacheLayout

_LOG = logging.getLogger(__name__)


def _cache_bypass_reason() -> str | None:
    try:
        import pypto  # noqa: PLC0415

        stats = pypto.cache_stats()
        if getattr(stats, "bypasses", 0):
            return str(getattr(stats, "last_bypass_reason", "unknown"))
    except Exception:  # noqa: BLE001
        return None
    return None


def _dspark_compile_targets(
    modules: dict[str, object],
    *,
    speculative: bool,
    execution_role: str = "mixed",
    capture_prefill_tail: bool = False,
) -> list[tuple[str, object]]:
    """Build the ordered ``(name, jit_fn)`` list matching ``DeepSeekV4DSparkPyptoExecutor``."""
    normal_speculation = speculative and os.environ.get("PYPTO_DSPARK_BOOTSTRAP_METADATA_DEVICE") != "0"
    prefill_async_flag = os.environ.get("PYPTO_DSPARK_PREFILL_ASYNC")
    source_only = execution_role == "prefill" and capture_prefill_tail
    prefill_async = (
        prefill_async_flag == "1"
        or (prefill_async_flag is None and (normal_speculation or source_only))
    )
    device_bootstrap_metadata = speculative and (
        os.environ.get("PYPTO_DSPARK_BOOTSTRAP_METADATA_DEVICE") == "1"
        or (normal_speculation and prefill_async)
    )
    bootstrap_one_l2_flag = os.environ.get("PYPTO_DSPARK_BOOTSTRAP_ONE_L2")
    bootstrap_one_l2_enabled = (
        bootstrap_one_l2_flag == "1"
        or (bootstrap_one_l2_flag is None and normal_speculation and prefill_async)
    )
    if bootstrap_one_l2_enabled and not device_bootstrap_metadata:
        raise ValueError("One-L2 DSpark bootstrap requires device bootstrap metadata")
    device_bootstrap = device_bootstrap_metadata or (
        speculative and os.environ.get("PYPTO_DSPARK_BOOTSTRAP_DEVICE") == "1"
    )
    prefill_device_tail = capture_prefill_tail or (
        speculative
        and (device_bootstrap or os.environ.get("PYPTO_DSPARK_PREFILL_TAIL_DEVICE") == "1")
    )
    if prefill_async and (
        (not speculative and not source_only)
        or (device_bootstrap and not device_bootstrap_metadata)
    ):
        raise ValueError(
            "Async DSpark prefill requires speculation or target-only source capture; bootstrap needs metadata"
        )

    # Order small bootstrap/tail helpers first so --skip-if-uncacheable fails
    # fast (~1s) before spending minutes on prefill and decode graphs.
    small_targets: list[tuple[str, object]] = []
    heavy_targets: list[tuple[str, object]] = []
    if prefill_device_tail:
        small_targets.append(("dspark_prefill_capture", modules["prefill_state"].l3_capture_prefill_tail))
        if speculative:
            small_targets.append(("dspark_prefill_extract", modules["prefill_state"].l3_extract_prefill_tail))
        if device_bootstrap_metadata:
            small_targets.append((
                "dspark_prefill_extract_batched",
                modules["prefill_state"].l3_extract_prefill_tails,
            ))
    if device_bootstrap:
        small_targets.append((
            "dspark_bootstrap_tokens",
            modules["prefill_bootstrap"].l3_prepare_bootstrap_tokens,
        ))
        small_targets.append((
            "dspark_bootstrap_publish",
            modules["prefill_bootstrap"].l3_publish_bootstrap,
        ))
        if device_bootstrap_metadata:
            small_targets.append((
                "dspark_bootstrap_metadata",
                modules["prefill_bootstrap_metadata"].l3_prepare_bootstrap_metadata,
            ))
    if execution_role != "decode":
        heavy_targets.append(("dspark_prefill", modules["prefill_fwd"].l3_prefill_fwd))
    if speculative:
        heavy_targets.append(("dspark_decode_one_l2", modules["decode_fwd_dspark"].l3_decode_fwd_dspark))
    elif execution_role != "prefill":
        heavy_targets.append(("dspark_decode", modules["decode_fwd"].l3_decode_fwd))
    if device_bootstrap and device_bootstrap_metadata and bootstrap_one_l2_enabled:
        heavy_targets.append((
            "dspark_bootstrap_one_l2_batched",
            modules["prefill_bootstrap_one_l2"].l3_bootstrap_one_l2,
        ))
    if speculative:
        heavy_targets.append(("dspark_drafter_bootstrap", modules["dspark_drafter"].l3_dspark_drafter))
        heavy_targets.append(("dspark_markov_sample", modules["dspark_markov"].l3_distributed_markov_sample))
    return small_targets + heavy_targets


def precompile_dspark_programs(
    *,
    platform: str = "a2a3",
    ep: int = 8,
    tp: int = 4,
    lm_head_tp: int = 4,
    num_speculative_tokens: int = 7,
    execution_role: str = "mixed",
    lib_root: str | Path | None = None,
    skip_if_uncacheable: bool = False,
) -> dict[str, object]:
    """Compile all DSpark serving L3 programs on CPU into PyPTO's JIT cache."""
    if execution_role not in ("mixed", "prefill", "decode"):
        raise ValueError(f"invalid DSpark execution role: {execution_role!r}")
    layout = DSparkCacheLayout.for_ranks(
        ep, tp_size=tp, lm_head_tp_size=lm_head_tp,
        num_speculative_tokens=num_speculative_tokens,
    )
    kernel_dir = _find_pypto_lib_dspark_dir(None if lib_root is None else str(lib_root))
    device_ids = list(range(layout.ranks))
    run_config = build_pypto_run_config(
        platform=platform,
        device_ids=device_ids,
        pypto_build_dir=None,
    )
    compiler = KernelCompiler(run_config=run_config, canonicalize_devices=True, warmup=True)
    speculative = num_speculative_tokens > 0
    modules = load_dspark_kernel_modules(kernel_dir, layout, speculative=speculative)
    targets = _dspark_compile_targets(
        modules,
        speculative=speculative,
        execution_role=execution_role,
    )

    started = time.perf_counter()
    compiled: dict[str, object] = {}
    for index, (name, entry) in enumerate(targets):
        compiled[name] = compiler.compile(name, entry)
        if index == 0 and skip_if_uncacheable:
            bypass_reason = _cache_bypass_reason()
            if bypass_reason is not None:
                _LOG.warning(
                    "Skipping remaining DSpark CPU precompile because PyPTO JIT cache bypassed: %s",
                    bypass_reason,
                )
                return compiled

    elapsed = time.perf_counter() - started
    _LOG.info("DSpark CPU precompile finished in %.2fs (%d programs)", elapsed, len(compiled))

    try:
        import pypto  # noqa: PLC0415

        stats = pypto.cache_stats()
        _LOG.info("PyPTO JIT cache stats: %s", stats)
        if getattr(stats, "bypasses", 0):
            _LOG.warning(
                "PyPTO JIT cache bypassed %d time(s): %s",
                stats.bypasses,
                getattr(stats, "last_bypass_reason", "unknown"),
            )
    except Exception:  # noqa: BLE001
        pass
    return compiled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Precompile DeepSeek V4 DSpark L3 programs on CPU into PyPTO's JIT cache.",
    )
    parser.add_argument("--platform", default="a2a3", choices=("a2a3", "a2a3sim"))
    parser.add_argument("--ep", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--tp", type=int, default=4, choices=(1, 2, 4))
    parser.add_argument("--lm-head-tp", type=int, default=4, choices=(2, 4, 8, 16))
    parser.add_argument("--num-speculative-tokens", type=int, default=7)
    parser.add_argument(
        "--execution-role",
        default="mixed",
        choices=("mixed", "prefill", "decode"),
    )
    parser.add_argument("--pypto-lib-root", default=None)
    parser.add_argument(
        "--skip-if-uncacheable",
        action="store_true",
        help="Skip remaining precompilation if the active PyPTO build bypasses JIT caching.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s")
    precompile_dspark_programs(
        platform=args.platform,
        ep=args.ep,
        tp=args.tp,
        lm_head_tp=args.lm_head_tp,
        num_speculative_tokens=args.num_speculative_tokens,
        execution_role=args.execution_role,
        lib_root=args.pypto_lib_root,
        skip_if_uncacheable=args.skip_if_uncacheable,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
