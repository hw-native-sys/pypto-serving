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
import time

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config

from .npu_runner import (
    MAX_PREFILL_TOKENS_PER_DP,
    SegmentTopology,
    compile_decode_fwd,
    compile_decode_fwd_dspark,
    compile_prefill_fwd,
    load_segment_modules,
    prefill_ring_heap,
)

_LOG = logging.getLogger(__name__)


def _resolve_lib_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env_root = os.environ.get("PYPTO_LIB_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return (Path(__file__).resolve().parents[3] / "pypto-lib").resolve()


def precompile_v41_programs(
    *,
    platform: str = "a5",
    dp: int = 4,
    max_num_batched_tokens: int = 1024,
    num_speculative_tokens: int = 5,
    chip_runtime: str = "tensormap_and_ringbuffer",
    lm_head_tp: int = 1,
    lib_root: str | Path | None = None,
) -> dict[str, object]:
    """Compile all V4.1 serving L3 programs on CPU into PyPTO's JIT cache."""
    if dp not in (4, 8):
        raise ValueError(f"V4.1 precompile requires dp in (4, 8), got {dp}")
    root = _resolve_lib_root(None if lib_root is None else str(lib_root))
    topology = SegmentTopology(tp=1, dp=dp, lm_head_tp=lm_head_tp)
    prefill_topology = SegmentTopology.for_prefill(
        dp=dp,
        max_tokens=min(max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP),
        lm_head_tp=lm_head_tp,
    )
    device_ids = list(range(dp))
    run_config = replace(
        build_pypto_run_config(
            platform=platform,
            device_ids=device_ids,
            pypto_build_dir=None,
            runtime=chip_runtime,
        ),
        ring_heap=prefill_ring_heap(prefill_topology.capacity),
        ring_dep_pool=(16384, 16384, 32764, 16384) if dp == 4 else None,
    )
    compiler = KernelCompiler(run_config=run_config)
    load_segment_modules(root, topology)

    started = time.perf_counter()
    use_dspark = bool(num_speculative_tokens)
    compiled: dict[str, object] = {}
    if use_dspark:
        dspark_programs, _ = compile_decode_fwd_dspark(compiler, root, topology)
        compiled.update(dspark_programs)
    else:
        abi = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
        decode_program, _ = compile_decode_fwd(compiler, abi.l3_decode_fwd, topology)
        compiled["decode"] = decode_program
    prefill_program, _ = compile_prefill_fwd(compiler, root, prefill_topology, dspark=use_dspark)
    compiled["prefill"] = prefill_program
    head_entry = importlib.import_module("models.deepseek_v4_1_flash.prefill_fwd").l3_generation_head
    compiled["generation_head"] = compiler.compile("v41_generation_head", head_entry)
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
    parser.add_argument("--num-speculative-tokens", type=int, default=5)
    parser.add_argument(
        "--chip-runtime",
        default="tensormap_and_ringbuffer",
        choices=("tensormap_and_ringbuffer", "host_build_graph"),
    )
    parser.add_argument("--lm-head-tp", type=int, default=1)
    parser.add_argument("--pypto-lib-root", default=None)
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
