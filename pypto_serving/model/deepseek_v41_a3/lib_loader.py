# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load and compile DeepSeek V4.1 A3 W8A8 kernels from pypto-lib."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import logging
import os
from pathlib import Path
import sys
import threading
from types import ModuleType

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config

from .weights import AttentionFormat

DEFAULT_A3_RING_HEAP = (2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2)
DEFAULT_A3_PREFILL_RING_HEAP = (4 * 1024**3, 4 * 1024**3, 4 * 1024**3, 2 * 1024**3)
DEFAULT_A3_W4A8_PREFILL_RING_HEAP = (4 * 1024**3, 4 * 1024**3, 4 * 1024**3, 4 * 1024**3)
DEFAULT_A3_RING_DEP_POOL = 131072
W8A8_SUBDIR = Path("models") / "deepseek_v4_1_flash_w8a8"
_VARIANT_NAME_PATCH_LOCK = threading.Lock()


def supports_fused_dspark(
    *,
    speculative: bool,
    has_decode: bool = True,
    tp_size: int,
    engram_storage: str,
) -> bool:
    """Return whether A3 Decode can use the single-graph fused DSpark K=5 entry."""
    return bool(speculative and has_decode and tp_size in (1, 2) and engram_storage == "device")


def _resolve_fused_moe(
    phases: tuple[str, ...],
    *,
    fused_moe: bool | None = None,
    warn: bool = True,
) -> bool:
    """Resolve and validate the A3 Decode FusedDeepMoE toggle from explicit arg or env."""
    if fused_moe is not None:
        requested = bool(fused_moe)
        if requested and phases != ("decode",):
            raise ValueError(
                f"fused_moe=True requires decode-only phases=('decode',), got phases={phases}"
            )
        return requested
    raw = os.environ.get("PYPTO_V41_A3_FUSED_MOE", "0")
    if raw not in ("0", "1"):
        raise ValueError("PYPTO_V41_A3_FUSED_MOE must be 0 or 1")
    requested = raw == "1"
    if requested and phases != ("decode",):
        if warn:
            logging.getLogger(__name__).warning(
                "Ignoring PYPTO_V41_A3_FUSED_MOE=1 for phases=%s. Use --phase decode for precompilation.",
                phases,
            )
        return False
    return requested


def select_fused_dspark_capacity(
    request_slots: int,
    *,
    tp_size: int = 1,
) -> int:
    """Select fused DSpark decode capacity (16, 32, or 80) respecting single-rank 64-row MoE limits."""
    if tp_size not in (1, 2):
        raise ValueError(f"Fused DSpark decode requires tp_size in (1, 2), got {tp_size}")
    if request_slots <= 0:
        raise ValueError(f"request_slots must be positive, got {request_slots}")
    if request_slots <= 2:
        return 16
    if request_slots <= 4 or tp_size == 1:
        return 32
    return 80


def fused_dspark_max_reqs(decode_capacity: int, *, tp_size: int = 1) -> int:
    """Return per-DP request capacity matching decode_metadata.DSPARK_MAX_REQS."""
    if decode_capacity == 16:
        return 2
    if decode_capacity == 32:
        return 5 if tp_size == 1 else 4
    if decode_capacity == 80:
        return 12
    raise ValueError(f"Unsupported fused DSpark decode_capacity={decode_capacity}; expected 16, 32, or 80")


def resolve_w8a8_dir(explicit_lib_root: str | Path | None = None) -> Path:
    """Locate pypto-lib/models/deepseek_v4_1_flash_w8a8 without external forks."""
    if explicit_lib_root is not None:
        root = Path(explicit_lib_root).expanduser().resolve()
    elif os.environ.get("PYPTO_LIB_ROOT"):
        root = Path(os.environ["PYPTO_LIB_ROOT"]).expanduser().resolve()
    else:
        repo_lib = Path(__file__).resolve().parents[3] / "pypto-lib"
        root = repo_lib if (repo_lib / W8A8_SUBDIR).is_dir() else (Path.cwd() / "pypto-lib")
        root = root.resolve()
    package_dir = root / W8A8_SUBDIR
    if not (package_dir / "config.py").is_file():
        raise FileNotFoundError(f"DeepSeek V4.1 A3 W8A8 kernels are missing: {package_dir}")
    return package_dir


def load_w8a8_modules(
    *,
    attention_format: AttentionFormat,
    tp_size: int = 4,
    dp_size: int = 4,
    ep_size: int = 16,
    request_slots: int = 1,
    decode_capacity: int = 16,
    capture_decode_taps: bool = False,
    phases: tuple[str, ...] = ("prefill", "decode"),
    include_dspark_context: bool = False,
    include_dspark_drafter: bool = False,
    include_fused_dspark: bool = False,
    engram_storage: str = "host",
    fused_moe: bool | None = None,
    lib_root: str | Path | None = None,
) -> dict[str, ModuleType]:
    """Configure w8a8/config.py before importing the flat kernel modules."""
    w8a8_dir = resolve_w8a8_dir(lib_root)
    # Add both pypto-lib root (for `golden` and shared packages) and w8a8_dir (for flat imports).
    for entry in (str(w8a8_dir.parents[1]), str(w8a8_dir)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    # Precompilation and the service must bind the same graph and routed weight layout.
    resolved_fused_moe = _resolve_fused_moe(phases, fused_moe=fused_moe, warn=True)
    cfg = importlib.import_module("config")
    configure_kwargs: dict[str, object] = {
        "input_dtype": attention_format.input_dtype,
        "rms_norm_eps": attention_format.rms_norm_eps,
        "tp": tp_size,
        "dp": dp_size,
        "ep": ep_size,
        "request_slots": request_slots,
        "decode_capacity": decode_capacity,
        "capture_decode_taps": capture_decode_taps,
        "engram_storage": engram_storage,
        "fused_moe": resolved_fused_moe,
    }
    if "routed_weight_dtype" in inspect.signature(cfg.configure).parameters:
        configure_kwargs["routed_weight_dtype"] = attention_format.routed_weight_dtype
    elif attention_format.routed_weight_dtype != "I8":
        raise RuntimeError(
            f"routed_weight_dtype={attention_format.routed_weight_dtype!r} requires a pypto-lib "
            "revision with W4A8 routed_weight_dtype support in config.configure()"
        )
    cfg.configure(**configure_kwargs)
    loaded: dict[str, ModuleType] = {
        "config": cfg,
        "engram": importlib.import_module("engram"),
        "utils": importlib.import_module("utils"),
    }
    if engram_storage == "device":
        loaded["engram_device"] = importlib.import_module("engram_device")
    if "prefill" in phases:
        loaded["prefill_fwd"] = importlib.import_module("prefill_fwd")
    if "decode" in phases:
        loaded["decode_fwd"] = importlib.import_module("decode_fwd")
        if cfg.FUSED_MOE:
            importlib.import_module("decode_moe").validate_fused_rows(decode_capacity)
        logging.getLogger(__name__).info(
            "[a3-decode] fused_moe=%s packed_routed_weights=%s routed_weight_dtype=%s",
            cfg.FUSED_MOE, cfg.PACKED_ROUTED_WEIGHTS, getattr(cfg, "ROUTED_WEIGHT_DTYPE", "I8"),
        )
        loaded["input_pack"] = importlib.import_module("input_pack")
    if include_dspark_context or include_dspark_drafter:
        loaded["dspark_context"] = importlib.import_module("dspark_context")
    if include_dspark_drafter:
        loaded["dspark_drafter"] = importlib.import_module("dspark_drafter")
        loaded["dspark_markov"] = importlib.import_module("dspark_markov")
    if include_fused_dspark:
        decode_meta = importlib.import_module("decode_metadata")
        decode_dspark = importlib.import_module("decode_fwd_dspark")
        expected_reqs = fused_dspark_max_reqs(decode_capacity, tp_size=tp_size)
        kernel_reqs = getattr(decode_meta, "DSPARK_MAX_REQS", None)
        if kernel_reqs != expected_reqs:
            raise ValueError(
                f"Fused DSpark request extent mismatch for decode_capacity={decode_capacity}: "
                f"serving expects {expected_reqs}, pypto-lib exposes DSPARK_MAX_REQS={kernel_reqs}"
            )
        loaded["decode_metadata"] = decode_meta
        loaded["decode_fwd_dspark"] = decode_dspark
    return loaded


def build_a3_run_config(
    *,
    device_ids: tuple[int, ...] | list[int],
    pypto_build_dir: str | None = None,
    ring_heap: int | tuple[int, ...] | None = None,
    ring_dep_pool: int | tuple[int, ...] | None = None,
    ring_task_window: int | tuple[int, ...] | None = None,
    include_prefill: bool = False,
    routed_int4: bool = False,
    aicpu_thread_num: int = 4,
    num_sub_workers: int = 0,
):
    """Build a PyPTO RunConfig for Ascend A3 with CLI/env ring overrides."""
    base = build_pypto_run_config(
        platform="a2a3",
        device_ids=list(device_ids),
        pypto_build_dir=pypto_build_dir,
        aicpu_thread_num=aicpu_thread_num,
        num_sub_workers=num_sub_workers,
        runtime="tensormap_and_ringbuffer",
    )
    if include_prefill:
        default_heap = DEFAULT_A3_W4A8_PREFILL_RING_HEAP if routed_int4 else DEFAULT_A3_PREFILL_RING_HEAP
    else:
        default_heap = DEFAULT_A3_RING_HEAP
    overrides: dict[str, object] = {
        "ring_heap": default_heap if ring_heap is None else ring_heap,
        "ring_dep_pool": DEFAULT_A3_RING_DEP_POOL if ring_dep_pool is None else ring_dep_pool,
    }
    if ring_task_window is not None:
        overrides["ring_task_window"] = ring_task_window
    return dataclasses.replace(base, **overrides)


@contextlib.contextmanager
def _avoid_dunder_variant_names():
    """Work around PyPTO JIT generating '__N' variant suffixes rejected by IR auto-name checks."""
    try:
        import pypto.jit.decorator as jit_dec
    except Exception:
        yield
        return
    with _VARIANT_NAME_PATCH_LOCK:
        orig_alloc = getattr(jit_dec, "_allocate_generated_names", None)
        gen_names_for = getattr(jit_dec, "_generated_names_for", None)
        if orig_alloc is None or gen_names_for is None:
            yield
            return

        def _safe_allocate_generated_names(items):
            used: set[str] = set()
            names: dict[object, str] = {}
            next_suffix: dict[str, int] = {}
            for key, jit_func in items:
                if key in names:
                    continue
                base = jit_func.__name__
                candidate = base
                suffix = next_suffix.get(base, 2)
                while not used.isdisjoint(gen_names_for(jit_func, candidate)):
                    candidate = f"{base}_v{suffix}"
                    suffix += 1
                next_suffix[base] = suffix
                names[key] = candidate
                used.update(gen_names_for(jit_func, candidate))
            return names

        jit_dec._allocate_generated_names = _safe_allocate_generated_names
        try:
            yield
        finally:
            jit_dec._allocate_generated_names = orig_alloc


def compile_a3_programs(
    modules: dict[str, ModuleType],
    *,
    run_config,
    phases: tuple[str, ...],
    tp_size: int = 4,
    include_dspark_context: bool = False,
    include_dspark_drafter: bool = False,
    include_fused_dspark: bool = False,
    canonicalize_devices: bool = True,
    warmup: bool = False,
) -> dict[str, object]:
    """Compile the requested A3 phase and DSpark L3 entries through PyPTO's JIT cache."""
    compiler = KernelCompiler(
        run_config=run_config,
        canonicalize_devices=canonicalize_devices,
        warmup=warmup,
    )
    compiled: dict[str, object] = {}
    routed_tag = "_i4" if getattr(modules["config"], "ROUTED_WEIGHT_DTYPE", "I8") == "I4" else ""
    ctx = _avoid_dunder_variant_names() if routed_tag else contextlib.nullcontext()
    with ctx:
        if "prefill" in phases:
            prefill_name = (
                f"v41_a3_prefill_fwd_device_engram{routed_tag}"
                if getattr(modules["config"], "ENGRAM_STORAGE", "host") == "device"
                else f"v41_a3_prefill_fwd{routed_tag}"
            )
            compiled["prefill"] = compiler.compile(prefill_name, modules["prefill_fwd"].l3_prefill_fwd)
        if "decode" in phases:
            cap = getattr(modules["config"], "DECODE_CAPACITY", 16)
            tp_tag = "" if tp_size == 1 else f"_tp{tp_size}"
            compiled["decode"] = compiler.compile(
                f"v41_a3_decode_fwd{tp_tag}_cap{cap}{routed_tag}", modules["decode_fwd"].l3_decode_fwd
            )
            if "input_pack" in modules:
                compiled["input_pack"] = compiler.compile("v41_a3_input_pack", modules["input_pack"].l3_input_pack)
        if "engram_device" in modules:
            compiled["engram_device"] = compiler.compile(
                "v41_a3_engram_device", modules["engram_device"].l3_device_lookup
            )
        if include_fused_dspark and "decode_fwd_dspark" in modules:
            cap = getattr(modules["config"], "DECODE_CAPACITY", 16)
            tp_tag = "" if tp_size == 1 else f"_tp{tp_size}"
            compiled["decode_dspark"] = compiler.compile(
                f"v41_a3_decode_fwd_dspark{tp_tag}_cap{cap}{routed_tag}",
                modules["decode_fwd_dspark"].l3_decode_fwd_dspark,
            )
        if include_dspark_context or include_dspark_drafter:
            from .dspark import build_l3_context_tp

            ctx_fn = build_l3_context_tp(modules["dspark_context"], tp_size)
            compiled["dspark_context"] = compiler.compile(f"v41_a3_dspark_context_tp{tp_size}", ctx_fn)
        if include_dspark_drafter:
            from .dspark import build_l3_markov_ep16

            compiled["dspark_drafter"] = compiler.compile(
                f"v41_a3_dspark_drafter_tp{tp_size}", modules["dspark_drafter"].l3_drafter
            )
            markov_fn = build_l3_markov_ep16(modules["dspark_markov"])
            compiled["dspark_markov"] = compiler.compile("v41_a3_dspark_markov_ep16", markov_fn)
    return compiled
