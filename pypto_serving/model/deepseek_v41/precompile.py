# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only JIT precompilation for DeepSeek V4.1 serving programs.

Compiles the V4.1 decode, prefill, and generation-head programs into PyPTO's
persistent JIT cache (``PYPTO_CACHE=1`` / ``PYPTO_CACHE_DIR``) using canonical
logical device IDs ``[0, ..., dp - 1]`` without acquiring NPU devices.
Subsequent serving launches on any physical ``dp``-card subset reuse the cached
artifacts via :class:`KernelCompiler`'s canonical-device rebinding.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib
import logging
import os
from pathlib import Path
import tempfile
import time

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.serving.utils.env import sanitize_pythonpath

from .dspark_runtime import draft_profile
from .npu_runner import (
    MAX_PREFILL_TOKENS_PER_DP,
    MissingCompositeInterface,
    SegmentTopology,
    compile_decode_fwd,
    compile_decode_fwd_dspark,
    compile_prefill_fwd,
    load_segment_modules,
    prefill_ring_heap,
    selected_decode_topology,
)

_LOG = logging.getLogger(__name__)


def _resolve_lib_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env_root = os.environ.get("PYPTO_LIB_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return (Path(__file__).resolve().parents[3] / "pypto-lib").resolve()


def _probe_v41_extern_cacheable() -> str | None:
    """Return an uncacheable reason if V4.1 extern kernels cannot be cached yet."""
    try:
        from pypto.runtime import _artifact_sources as artifact_sources  # noqa: PLC0415
        from pypto.runtime._extern_includes import UnsupportedArtifactInput  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return None
    package_external = getattr(artifact_sources, "_package_external", None)
    if package_external is None:
        return None
    try:
        li = importlib.import_module("models.deepseek_v4_1_flash.lightning_indexer")
        source = getattr(li, "LI_SOURCE", None)
        includes = getattr(li, "LI_INCLUDES", None)
        if source is None or includes is None:
            return None
        with tempfile.TemporaryDirectory() as tmp:
            package_external(
                Path(tmp),
                {"source": str(source), "extra_include_dirs": [str(p) for p in includes]},
                0,
            )
    except UnsupportedArtifactInput as exc:
        return str(exc)
    except Exception:  # noqa: BLE001
        return None
    return None


def _cache_bypass_reason() -> str | None:
    try:
        import pypto  # noqa: PLC0415

        stats = pypto.cache_stats()
        if getattr(stats, "bypasses", 0):
            return str(getattr(stats, "last_bypass_reason", "unknown"))
    except Exception:  # noqa: BLE001
        return None
    return None


def precompile_v41_programs(
    *,
    platform: str = "a5",
    dp: int = 4,
    max_num_batched_tokens: int = 1024,
    max_num_seqs: int = 16,
    num_speculative_tokens: int = 3,
    chip_runtime: str = "host_build_graph",
    lm_head_tp: int | None = None,
    lib_root: str | Path | None = None,
    skip_if_uncacheable: bool = False,
) -> dict[str, object]:
    """Compile all V4.1 serving L3 programs on CPU into PyPTO's JIT cache."""
    sanitize_pythonpath()
    if dp not in (4, 8):
        raise ValueError(f"V4.1 precompile requires dp in (4, 8), got {dp}")
    with draft_profile(num_speculative_tokens):
        return _precompile(
            platform=platform, dp=dp, max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            num_speculative_tokens=num_speculative_tokens, chip_runtime=chip_runtime,
            lm_head_tp=lm_head_tp, lib_root=lib_root, skip_if_uncacheable=skip_if_uncacheable,
        )


def _precompile(*, platform, dp, max_num_batched_tokens, max_num_seqs, num_speculative_tokens, chip_runtime,
                lm_head_tp, lib_root, skip_if_uncacheable):
    resolved_lm_head_tp = dp if lm_head_tp is None else lm_head_tp
    decode_batch = max(16, int(max_num_seqs))
    root = _resolve_lib_root(None if lib_root is None else str(lib_root))
    decode_topology = selected_decode_topology(
        root, dp_size=dp, lm_head_tp=resolved_lm_head_tp, request_slots=decode_batch,
    )
    prefill_topology = SegmentTopology.for_prefill(
        dp=dp,
        max_tokens=min(max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP),
        lm_head_tp=resolved_lm_head_tp,
        max_requests=decode_batch,
    )
    device_ids = list(range(dp))
    run_config = replace(
        build_pypto_run_config(
            platform=platform,
            device_ids=device_ids,
            pypto_build_dir=None,
            runtime=chip_runtime,
        ),
        ring_heap=(
            [4 << 30, 0, 0, 0]
            if chip_runtime == "host_build_graph"
            else prefill_ring_heap(prefill_topology.capacity)
        ),
        ring_dep_pool=(16384, 16384, 32764, 16384) if dp == 4 else None,
    )
    compiler = KernelCompiler(run_config=run_config, canonicalize_devices=True, warmup=True)
    load_segment_modules(root, decode_topology)

    started = time.perf_counter()
    use_dspark = bool(num_speculative_tokens)
    compiled: dict[str, object] = {}

    # Compile the small generation head first (~3-5s) so toolchain/cache
    # bypasses fail fast before spending ~10 min on decode and prefill.
    decode_mod = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
    head_entry = getattr(decode_mod, "l3_generation_head", None)
    if head_entry is None:
        raise MissingCompositeInterface("V4.1 decode_fwd must export l3_generation_head")
    compiled["generation_head"] = compiler.compile("v41_generation_head", head_entry)
    if skip_if_uncacheable:
        bypass_reason = _cache_bypass_reason()
        if bypass_reason is not None:
            _LOG.warning(
                "Skipping V4.1 decode/prefill CPU precompile because PyPTO JIT cache bypassed: %s",
                bypass_reason,
            )
            return compiled
        extern_reason = _probe_v41_extern_cacheable()
        if extern_reason is not None:
            _LOG.info(
                "Skipping V4.1 decode/prefill CPU precompile: extern kernel inputs are not yet "
                "cacheable in this PyPTO build (%s)",
                extern_reason,
            )
            return compiled

    if use_dspark:
        dspark_programs, _ = compile_decode_fwd_dspark(compiler, root, decode_topology)
        compiled.update(dspark_programs)
    else:
        abi = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
        decode_program, _ = compile_decode_fwd(compiler, abi.l3_decode_fwd, decode_topology)
        compiled["decode"] = decode_program
    prefill_program, _ = compile_prefill_fwd(compiler, root, prefill_topology, dspark=use_dspark)
    compiled["prefill"] = prefill_program
    if os.environ.get("PYPTO_V41_VISION") == "1":
        compiled["vision_prefill"], _ = compile_prefill_fwd(
            compiler, root, prefill_topology, dspark=use_dspark, vision=True,
        )
    elapsed = time.perf_counter() - started
    _LOG.info("V4.1 CPU precompile finished in %.2fs (%d programs)", elapsed, len(compiled))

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
        description="Precompile DeepSeek V4.1 L3 programs on CPU into PyPTO's JIT cache.",
    )
    parser.add_argument("--platform", default="a5", choices=("a5", "a5sim"))
    parser.add_argument("--dp", type=int, default=4, choices=(4, 8))
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--num-speculative-tokens", type=int, default=3)
    parser.add_argument(
        "--chip-runtime",
        default="host_build_graph",
        choices=("tensormap_and_ringbuffer", "host_build_graph"),
    )
    parser.add_argument("--lm-head-tp", type=int, default=None)
    parser.add_argument("--pypto-lib-root", default=None)
    parser.add_argument(
        "--skip-if-uncacheable",
        action="store_true",
        help="Skip decode/prefill precompilation if the active PyPTO build bypasses caching for them.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s | %(message)s")
    precompile_v41_programs(
        platform=args.platform,
        dp=args.dp,
        max_num_batched_tokens=args.max_num_batched_tokens,
        num_speculative_tokens=args.num_speculative_tokens,
        chip_runtime=args.chip_runtime,
        lm_head_tp=args.lm_head_tp,
        lib_root=args.pypto_lib_root,
        skip_if_uncacheable=args.skip_if_uncacheable,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
