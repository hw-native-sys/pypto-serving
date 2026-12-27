# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident full-graph resources and device dispatch."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from pypto.runtime import StackedDeviceTensor

from pypto_serving.tools.profile import profile_span

from pypto_serving.config.types import DecodeResult, PrefillResult
from pypto_serving.model.common.runner.buffer_set import alloc_device_buffer

from .dspark_resources import (
    DSPARK_DRAFT_LAYERS,
    DSPARK_DRAFT_PAGES_PER_SLOT,
    DSPARK_DRAFT_WINDOW,
    DSPARK_MAIN_HIDDEN_SIZE,
    DSPARK_MAX_BATCH_PER_DP,
    DSPARK_WINDOW,
)
from .dspark_runtime import (
    DECODE_STAGE_ORDER,
    DSparkLoweredInputs,
    DSparkLoweringProvider,
)
from .weight_loader import (
    ResidentFullDecodeWeights,
    V41WeightLoader,
)
from .weight_loader import _PACKED_QKV_FIELDS, _UNPACKED_QKV_FIELDS
from pypto_serving.config.types import ExecutorFatalError
from .cache_pools import (
    DecodeFullCachePools,
)
from .metadata import (
    InputStateRuntime,
    ResidentEngramWeights,
    collect_final_logits,
    pad_single_decode,
    prepare_final_output_rows,
)
from .topology import (
    LayerState,
    MissingCompositeInterface,
    SAMPLING_EPS,
    SegmentTopology,
    _LOG,
    _SAMPLING_INPUTS,
    _encode_sampling_seed,
    _stage_sampling,
)


_DSPARK_DECODE_REQUEST_BUCKETS = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64)


def _bucket_dspark_decode_requests(max_requests: int, max_slots: int = DSPARK_MAX_BATCH_PER_DP) -> int:
    """Round per-DP decode request count up to a power-of-two bucket.

    Rounding active DP ranks up to a shared power-of-two bucket keeps A5
    Calendar PGO's (local_bs, group_max_bs) cache working set bounded while
    unassigned rows stay inactive (slot_ids == -1).
    """
    if max_requests <= 0:
        return 0
    for bucket in _DSPARK_DECODE_REQUEST_BUCKETS:
        if max_requests <= bucket:
            return min(bucket, max_slots)
    return max_slots


def _normalize_v41_calendar_pgo_env(raw: str) -> str | None:
    """Normalize env string to upstream simpler CalendarPgoMode or None (off)."""
    val = raw.strip().lower()
    if not val or val in ("off", "0_off", "none"):
        return None
    if val in ("static", "3", "disabled", "2"):
        # Upstream simpler#3737 uses CalendarPgoMode::Disabled ("disabled")
        # for static outer + graph plan caching with zero PGO training.
        return "disabled"
    if val in ("default", "0"):
        return "default"
    if val in ("graph_only", "1"):
        return "graph_only"
    return val


def _v41_calendar_pgo_mode(role: str) -> str | None:
    """Return configured A5 HBG calendar_pgo_mode for 'prefill' or 'decode'.

    Defaults to static outer + graph plan caching (CalendarPgoMode::Disabled,
    wire value ``"disabled"``) for both roles. If prefill shape bucketing is
    explicitly turned off without overriding ``PYPTO_V41_PREFILL_CALENDAR_PGO_MODE``,
    prefill falls back to ``None`` (``disable_pgo=True``) to avoid dynamic-shape
    cache miss overhead.
    """
    if role == "prefill":
        raw = os.environ.get("PYPTO_V41_PREFILL_CALENDAR_PGO_MODE", "")
        if raw.strip():
            return _normalize_v41_calendar_pgo_env(raw)
        bkt = os.environ.get("PYPTO_V41_PREFILL_SHAPE_BUCKETING", "").strip().lower()
        if bkt in ("0", "false", "no", "off"):
            return None
        return "disabled"
    if role == "decode":
        raw = os.environ.get("PYPTO_V41_DECODE_CALENDAR_PGO_MODE", "")
        if raw.strip():
            return _normalize_v41_calendar_pgo_env(raw)
        legacy = os.environ.get("PYPTO_V41_ENABLE_DECODE_PGO", "").strip()
        if legacy == "1":
            return "default"
        if legacy == "0":
            return None
        return "disabled"
    return None


def _is_calendar_pgo_active(mode: str | None) -> bool:
    return mode is not None and mode not in ("", "off", "0_off", "none")


def _with_calendar_pgo_mode(run_config, role: str):
    mode = _v41_calendar_pgo_mode(role)
    if mode is None or run_config is None:
        return run_config
    if not hasattr(run_config, "calendar_pgo_mode"):
        return run_config
    return replace(run_config, calendar_pgo_mode=mode)


def _needs_outer_calendar_hash(run_config) -> bool:
    if run_config is None or not hasattr(run_config, "outer_calendar_hash"):
        return False
    mode = getattr(run_config, "calendar_pgo_mode", 0)
    return mode in (0, 1, 2, "default", "graph_only", "disabled")


def _tensor_content_bytes(value, *, positive_mask: bool = False) -> bytes:
    if isinstance(value, torch.Tensor):
        arr = value.numpy() if (value.device.type == "cpu" and value.is_contiguous()) else (
            value.detach().cpu().contiguous().numpy()
        )
        if positive_mask:
            return (arr > 0).astype(np.uint8, copy=False).tobytes()
        return arr.tobytes()
    if isinstance(value, np.ndarray):
        arr = (value > 0).astype(np.uint8, copy=False) if positive_mask else value
        return np.ascontiguousarray(arr).tobytes()
    return repr(value).encode("ascii", errors="ignore")


_PREFILL_DYNAMIC_SHAPE_KEYS = (
    "history_slots",
    "main_slots",
    "main_map",
    "c2a_index_block_table",
    "c1a_index_block_table",
    "state_block_table",
    "query_start_loc",
    "sampling_temperatures",
    "dspark_target_hidden",
    "draft_context_slots",
)

_DECODE_DYNAMIC_SHAPE_KEYS = (
    "draft_head_hidden",
    "target_window_table",
    "target_c2a_table",
    "target_c1a_table",
    "c2a_index_block_table",
    "c1a_index_block_table",
    "draft_table",
)


def _compute_prefill_outer_calendar_hash(arguments: dict[str, object]) -> int:
    """Compute a 64-bit outer Calendar bucket hash matching l3_prefill_fwd's orchestration topology."""
    hasher = hashlib.blake2b(digest_size=8, person=b"v41pref0")
    counts = arguments.get("counts")
    if counts is not None:
        hasher.update(_tensor_content_bytes(counts))
    draft_num_tokens = arguments.get("draft_num_tokens")
    if draft_num_tokens is not None:
        hasher.update(b"|d|")
        hasher.update(_tensor_content_bytes(draft_num_tokens, positive_mask=True))
    for name in _PREFILL_DYNAMIC_SHAPE_KEYS:
        val = arguments.get(name)
        shape = getattr(val, "shape", None)
        if shape is None and isinstance(val, tuple) and val:
            elem_shapes = getattr(val[0], "shapes", None)
            if elem_shapes is not None:
                shape = (len(val), *tuple(int(d) for d in elem_shapes))
        if shape is not None:
            hasher.update(b"|")
            hasher.update(repr(tuple(int(d) for d in shape)).encode("ascii"))
    return int.from_bytes(hasher.digest(), "little")


def _compute_dspark_decode_outer_calendar_hash(
    bound_args: tuple[object, ...],
    param_indices: dict[str, int],
) -> int:
    """Compute a 64-bit outer Calendar bucket hash matching l3_decode_fwd_dspark's topology."""
    hasher = hashlib.blake2b(digest_size=8, person=b"v41dec00")
    for key in ("attention_num_tokens", "moe_num_tokens"):
        idx = param_indices.get(key)
        if idx is not None:
            hasher.update(b"|")
            hasher.update(_tensor_content_bytes(bound_args[idx]))
    for key in _DECODE_DYNAMIC_SHAPE_KEYS:
        idx = param_indices.get(key)
        if idx is not None:
            val = bound_args[idx]
            shape = getattr(val, "shape", None)
            if shape is None and isinstance(val, tuple) and val:
                elem_shapes = getattr(val[0], "shapes", None)
                if elem_shapes is not None:
                    shape = (len(val), *tuple(int(d) for d in elem_shapes))
            if shape is not None:
                hasher.update(b"|")
                hasher.update(repr(tuple(int(d) for d in shape)).encode("ascii"))
    return int.from_bytes(hasher.digest(), "little")


def _with_outer_calendar_hash(run_config, outer_hash: int | None):
    if outer_hash is None or not _needs_outer_calendar_hash(run_config):
        return run_config
    return replace(run_config, outer_calendar_hash=outer_hash)


_PREFILL_SWIMLANE_MATCHES = 0
_PREFILL_SWIMLANE_CAPTURED = False


def _maybe_enable_prefill_swimlane(run_config, arguments: dict[str, object]):
    """Optionally enable one-shot L2 chip swimlane capture on a matching prefill dispatch."""
    global _PREFILL_SWIMLANE_MATCHES, _PREFILL_SWIMLANE_CAPTURED
    if _PREFILL_SWIMLANE_CAPTURED or run_config is None:
        return run_config, False
    target_raw = os.environ.get("PYPTO_V41_PREFILL_SWIMLANE_STEP", "").strip()
    if not target_raw:
        return run_config, False
    target_step = int(target_raw)
    if target_step <= 0:
        return run_config, False
    min_tokens = int(os.environ.get("PYPTO_V41_PREFILL_SWIMLANE_MIN_TOKENS", "0") or "0")
    min_ranks = int(os.environ.get("PYPTO_V41_PREFILL_SWIMLANE_MIN_RANKS", "0") or "0")
    counts = arguments.get("counts")
    if counts is not None and (min_tokens > 0 or min_ranks > 0):
        arr = counts.detach().cpu().numpy() if isinstance(counts, torch.Tensor) else np.asarray(counts)
        active_tokens = arr[:, 0] if arr.ndim >= 2 and arr.shape[1] >= 1 else arr.reshape(-1)
        n_active_ranks = int(np.sum(active_tokens > 0))
        min_rank_tok = int(np.min(active_tokens)) if active_tokens.size else 0
        if n_active_ranks < min_ranks or min_rank_tok < min_tokens:
            return run_config, False
    _PREFILL_SWIMLANE_MATCHES += 1
    if _PREFILL_SWIMLANE_MATCHES != target_step:
        return run_config, False
    _PREFILL_SWIMLANE_CAPTURED = True
    level = int(os.environ.get("PYPTO_V41_PREFILL_SWIMLANE_LEVEL", "1") or "1")
    return replace(run_config, enable_chip_swimlane=level), True


def _preserve_swimlane_capture(handle) -> None:
    """Copy a captured swimlane directory out of the transient DFX session if requested."""
    out_dir = os.environ.get("PYPTO_V41_PREFILL_SWIMLANE_OUT", "").strip()
    capture_dir = getattr(handle, "capture_directory", None)
    if not out_dir or capture_dir is None:
        return
    src = Path(capture_dir)
    if not src.exists():
        return
    dst = Path(out_dir)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def _select_disable_pgo_programs(programs, prefill_program):
    """Return V4.1 programs that should opt out of A5 Calendar PGO.

    Dynamic serving hits frequent Calendar PGO cache misses and multi-second
    phase-placement stalls on large outer phases (simpler#3528, simpler#3592)
    and risks cross-rank PGO ordering divergence (simpler#3567, fix pending in
    simpler#3660). Disable A5 Calendar PGO by default for all programs; allow
    enabling online or static Calendar caching per role via
    PYPTO_V41_PREFILL_CALENDAR_PGO_MODE / PYPTO_V41_DECODE_CALENDAR_PGO_MODE
    (or legacy PYPTO_V41_ENABLE_DECODE_PGO=1).
    """
    prefill_active = _is_calendar_pgo_active(_v41_calendar_pgo_mode("prefill"))
    decode_active = _is_calendar_pgo_active(_v41_calendar_pgo_mode("decode"))
    disabled = []
    for prog in programs:
        if prefill_program is not None and prog is prefill_program:
            if not prefill_active:
                disabled.append(prog)
        elif not decode_active:
            disabled.append(prog)
    return tuple(disabled)


def make_segment_worker(
    programs,
    run_config,
    inherited_host_tensors=(),
    *,
    window_sources=None,
    disable_pgo_programs=(),
    enable_pgo_programs=(),
    **worker_options,
):
    """Retain both programs' communication windows as in the V4 runner.

    Attention waits for (epoch - 1) * 2 before publishing the next phase.
    The runtime's default reset-on-reuse policy would erase that completion
    signal and stall the second layer. Each compiled program owns its windows.
    """
    import inspect

    from pypto.runtime import DistributedWorker

    disable_pgo_compiled = frozenset(
        getattr(program, "compiled", program)
        for program in disable_pgo_programs
        if program is not None
    )
    enable_pgo_compiled = frozenset(
        getattr(program, "compiled", program)
        for program in enable_pgo_programs
        if program is not None
    )

    class SegmentWorker(DistributedWorker):
        def _register_and_start_worker(self, loaded, config, *extra_args, **extra_kwargs):
            if not disable_pgo_compiled and not enable_pgo_compiled:
                super()._register_and_start_worker(loaded, config, *extra_args, **extra_kwargs)
                return
            w = self._w
            try:
                from simpler.worker import ChipCallable
                has_disable_pgo = "disable_pgo" in inspect.signature(w.register).parameters
            except (ImportError, TypeError, ValueError):
                has_disable_pgo = False
            cfg = getattr(w, "_config", {}) or {}
            if not (
                has_disable_pgo
                and getattr(w, "level", None) in (2, 3)
                and cfg.get("platform") in ("a5", "a5sim")
                and cfg.get("runtime") == "host_build_graph"
            ):
                super()._register_and_start_worker(loaded, config, *extra_args, **extra_kwargs)
                return
            disabled_ccs = {
                id(cc): name
                for prog, chip_callables, _ in loaded
                if prog in disable_pgo_compiled
                for name, cc in chip_callables.items()
                if isinstance(cc, ChipCallable)
            }
            enabled_ccs = {
                id(cc): name
                for prog, chip_callables, _ in loaded
                if prog in enable_pgo_compiled and prog not in disable_pgo_compiled
                for name, cc in chip_callables.items()
                if isinstance(cc, ChipCallable)
            }
            if not disabled_ccs and not enabled_ccs:
                super()._register_and_start_worker(loaded, config, *extra_args, **extra_kwargs)
                return
            orig_register = w.register

            def _register_with_pgo_policy(target, *args, **kwargs):
                if id(target) in disabled_ccs:
                    _LOG.info(
                        "V4.1 disabling A5 Calendar caching for ChipCallable %s",
                        disabled_ccs[id(target)],
                    )
                    kwargs["disable_pgo"] = True
                    return orig_register(target, *args, **kwargs)
                if id(target) in enabled_ccs:
                    # Override pypto#3992's automatic host-tensor opt-out because
                    # V4.1 supplies host-tensor-aware outer_calendar_hash seeds.
                    _LOG.info(
                        "V4.1 enabling A5 Calendar caching for ChipCallable %s",
                        enabled_ccs[id(target)],
                    )
                    kwargs["disable_pgo"] = False
                    return orig_register(target, *args, **kwargs)
                return orig_register(target, *args, **kwargs)

            w.register = _register_with_pgo_policy
            try:
                super()._register_and_start_worker(loaded, config, *extra_args, **extra_kwargs)
            finally:
                w.register = orig_register

        def _reset_persistent_domains(self, orch, domains, reset_buffers):
            # Preserve checkpoint-initialized host windows when resetting epochs.
            scratch = {name: domain for name, domain in domains.items() if not domain[0][-1]}
            super()._reset_persistent_domains(orch, scratch, reset_buffers)

    return SegmentWorker(
        [program.compiled for program in programs], config=run_config,
        persistent=True,
        inherited_host_tensors=inherited_host_tensors, window_sources=window_sources, **worker_options,
    )


_ENGRAM_WINDOW_PARAMS = frozenset(("engram_payload",))


def _uses_external_engram_windows(*param_name_sets):
    """Return whether Engram-enabled HOST programs share external Host windows."""
    modes = set()
    for names in param_name_sets:
        if not names:
            continue
        name_set = set(names)
        window_params = _ENGRAM_WINDOW_PARAMS & name_set
        if window_params or "engram_ids" in name_set:
            modes.add(bool(window_params))
    if len(modes) > 1:
        raise MissingCompositeInterface(
            "V4.1 prefill and decode Engram window ABIs disagree; "
            "all Engram programs must use shared external windows or internal windows"
        )
    return modes == {True}


def _bind_engram_window_arguments(arguments, param_names, engram, *, phase):
    """Bind shared external Engram DomainTensor when declared by the program ABI."""
    if "engram_payload" not in param_names:
        return
    if engram is None or engram.payload is None:
        raise MissingCompositeInterface(
            f"V4.1 {phase} requires shared external Engram Host windows"
        )
    arguments["engram_payload"] = engram.payload


def _program_array_param_names(program, param_names):
    compiled = getattr(program, "compiled", None)
    get_metadata = getattr(compiled, "_get_metadata", None)
    if not callable(get_metadata):
        return frozenset()
    try:
        infos, _, _ = get_metadata()
    except (AttributeError, TypeError, ValueError):
        return frozenset()
    if len(infos) != len(param_names):
        return frozenset()
    return frozenset(
        name
        for name, info in zip(param_names, infos, strict=True)
        if getattr(info, "array_extent", None) is not None
    )


def _bind_program_array_args(worker, program, param_names, arguments):
    """Bind shared CPU tensors as per-rank Simpler tensor tuples for HOST pl.Array params."""
    raw_worker = getattr(worker, "_w", None)
    if raw_worker is None:
        return arguments
    array_params = _program_array_param_names(program, param_names)
    if not array_params:
        return arguments
    cpu_keys = [
        name for name in array_params
        if name in arguments and isinstance(arguments[name], torch.Tensor)
    ]
    if not cpu_keys:
        return arguments
    from pypto.runtime.distributed_runner import bind_host_tensors

    bound = dict(arguments)
    for name in cpu_keys:
        tensor = arguments[name]
        if tensor.device.type != "cpu" or not tensor.is_shared() or tensor.ndim < 2:
            raise ValueError(
                f"HOST tensor array {name!r} requires a shared CPU tensor shaped [ranks, *element_shape]"
            )
        bound[name] = tuple(bind_host_tensors(raw_worker, {"shards": list(tensor.unbind(0))})["shards"])
    return bound


def bind_routed_weight_panels(worker, program, param_names, arguments):
    """Borrow native FP4 panel views without changing the prefill weight bank."""
    from pypto.ir.compiled_program import _to_torch_dtype
    from pypto.runtime import StackedDeviceTensor

    result = dict(arguments)
    infos, _, _ = program.compiled._get_metadata()
    for name, info in zip(param_names, infos, strict=True):
        if name not in ("routed_w1", "routed_w2", "routed_w3"):
            continue
        base = arguments[name]
        extent = getattr(info, "array_extent", None)
        expected = (extent, *info.shape) if extent is not None else tuple(info.shape)
        if base.dtype != torch.uint8 or _to_torch_dtype(info.dtype) != torch.uint8:
            raise ValueError(f"{name}: incompatible resident FP4 panel view dtype {base.dtype} -> {info.dtype}")
        if tuple(base.shape) == expected:
            continue
        if (len(base.shape) != 4 or len(expected) != 4
                or tuple(base.shape[:2]) != expected[:2]
                or base.shape[-1] != 128 or expected[-1] != 32768
                or base.shape[-2] != expected[-2] * 256):
            raise ValueError(f"{name}: incompatible resident FP4 panel view {base.shape} -> {expected}")
        shards = tuple(worker.view_tensor(shard, expected[1:], byte_offset=0, worker_id=rank)
                       for rank, shard in zip(base.worker_ids, base.shards, strict=True))
        result[name] = StackedDeviceTensor(shards, expected, base.worker_ids)
    return result


def _copy_stacked_host_to_device(worker, host: torch.Tensor, device) -> None:
    if device is host or not hasattr(device, "shards"):
        return
    for rank, shard in enumerate(device.shards):
        destination = shard.data_ptr
        if callable(destination):
            destination = destination()
        rank_host = host[rank].contiguous()
        worker.copy_to(
            destination, rank_host.data_ptr(),
            rank_host.numel() * rank_host.element_size(), dst_offset=0,
            worker_id=device.worker_ids[rank],
        )


class ResidentRopeTables:
    """Keep shared V4.1 target RoPE cos/sin tables resident on every rank."""

    def __init__(self, worker, world: int, max_seq_len: int,
                 rope_tables, compressed_rope_tables):
        self.worker = worker
        self._owned = []
        width = rope_tables[0].shape[1]
        shape = (world, 2, max_seq_len, width)
        base_cos = rope_tables[0][:max_seq_len]
        base_sin = rope_tables[1][:max_seq_len]
        comp_cos = compressed_rope_tables[0][:max_seq_len]
        comp_sin = compressed_rope_tables[1][:max_seq_len]
        try:
            self.freqs_cos = self._upload(shape, base_cos, comp_cos)
            self.freqs_sin = self._upload(shape, base_sin, comp_sin)
            self.qkv_rope_tables = self._upload(
                (world, 2, max_seq_len, 2 * width),
                torch.cat((base_cos, base_sin), dim=-1),
                torch.cat((comp_cos, comp_sin), dim=-1),
            )
        except BaseException:
            self.close()
            raise

    def _upload(self, shape, base: torch.Tensor, compressed: torch.Tensor):
        device = alloc_device_buffer(self.worker, shape, torch.float32, stacked=True)
        self._owned.append(device)
        if hasattr(device, "shards"):
            rank_table = torch.stack((base, compressed), dim=0).contiguous()
            nbytes = rank_table.numel() * rank_table.element_size()
            src_ptr = rank_table.data_ptr()
            for rank, shard in enumerate(device.shards):
                destination = shard.data_ptr
                if callable(destination):
                    destination = destination()
                self.worker.copy_to(
                    destination, src_ptr, nbytes, dst_offset=0,
                    worker_id=device.worker_ids[rank],
                )
        return device

    def close(self):
        for tensor in reversed(self._owned):
            self.worker.free_stacked_tensor(tensor)
        self._owned.clear()


class DecodeForwardSegment:
    """Bind one full-backbone dispatch to resident weights, caches and metadata."""

    _METADATA = {
        "qkv_rope_tables": "qkv_rope_tables",
        "token_to_req_indices": "c2a_request_ids",
        "position_ids": "c2a_position_ids",
        "c2a_index_block_table": "c2a_index_block_table",
        "c1a_index_block_table": "c1a_index_block_table",
        "query_start_loc": "c2a_query_start_loc",
        "state_block_table": "c2a_state_block_table",
        "engram_ids": "engram_ids",
        "dspark_target_hidden": "dspark_target_hidden",
    }

    def __init__(self, worker, program, param_names, run_config, topology,
                 counts_are_tensor,
                 weights, cache, metadata, final, engram=None, *, rope=None):
        self.worker, self.program = worker, program
        self.param_names = tuple(param_names)
        self.run_config, self.topology = run_config, topology
        self.counts_are_tensor = counts_are_tensor
        self.metadata = metadata
        self.arguments = self.bind_arguments(param_names, weights, cache, metadata, engram,
                                             counts_are_tensor=counts_are_tensor, rope=rope)
        self.arguments = bind_routed_weight_panels(worker, program, param_names, self.arguments)
        self.failed = False

    @classmethod
    def bind_arguments(cls, param_names, weights, cache, metadata, engram, *,
                       counts_are_tensor=False, rope=None):
        excluded = _UNPACKED_QKV_FIELDS if "wqkv" in param_names else _PACKED_QKV_FIELDS
        arguments = {
            name: weights.full(name)
            for name in weights.layout_names
            if name not in excluded
        }
        arguments.update({name: cache.full(name) for name in cache._full})
        for name, source in cls._METADATA.items():
            if rope is not None and name in ("freqs_cos", "freqs_sin", "qkv_rope_tables"):
                arguments[name] = getattr(rope, name)
            elif source in metadata.fields:
                arguments[name] = metadata.fields[source]
        arguments.update({name: metadata.fields[name] for name in (
            "window_indices", "c2a_compressed_slots", "c1a_compressed_slots",
        )})
        arguments["window_slots"] = metadata.fields.get(
            "decode_window_slots", metadata.fields["window_slots"],
        )
        if engram is not None and "engram_ids" in param_names:
            arguments.update(engram_ids=metadata.fields["engram_ids"],
                            engram_wkv=engram.wkv,
                            engram_wkv_scale=engram.wkv_scale,
                            engram_weight=engram.weight)
        _bind_engram_window_arguments(arguments, param_names, engram, phase="decode")
        arguments["moe_num_tokens"] = metadata.fields["moe_counts"]
        if counts_are_tensor:
            if metadata.topology.tp != 1:
                raise ValueError("decode attention counts share MoE rows only at TP1")
            arguments["attention_num_tokens"] = metadata.fields["moe_counts"]
        missing = set(param_names) - set(arguments) - {
            "x_hc", "pre_mix", "attention_num_tokens"}
        extra = set(arguments) - set(param_names)
        if missing or extra:
            raise ValueError(f"full decode ABI mismatch: missing={sorted(missing)} extra={sorted(extra)}")
        return arguments

    def run(self, state, *, group_counts):
        with profile_span('v41.DecodeForwardSegment.run', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("full decode failed; close the worker before retrying")
            if state.layout != "tp_local_token":
                raise ValueError("full decode requires TP-local state")
            if (len(group_counts) != self.topology.dp or
                    any(count <= 0 or count > self.topology.capacity for count in group_counts)):
                raise ValueError("full decode requires nonempty token rows within capacity on all DP ranks")
            if not self.counts_are_tensor and len(set(group_counts)) != 1:
                raise ValueError("scalar-count full decode requires equal token rows on all DP ranks")
            bound = dict(self.arguments, x_hc=state.residual, pre_mix=state.pre_mix)
            if not self.counts_are_tensor:
                bound["attention_num_tokens"] = ctypes.c_int32(group_counts[0])
            bound = _bind_program_array_args(self.worker, self.program, self.param_names, bound)
            if not getattr(self.worker, "_persistent", False):
                raise RuntimeError("full decode requires a persistent worker")
            try:
                with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                    self.worker.run(self.program.compiled,
                                    *(bound[name] for name in self.param_names), config=self.run_config)
            except BaseException:
                self.failed = True
                raise
            return state


@dataclass(frozen=True)
class FinalOutputHostResources:
    norm_weight: torch.Tensor
    head_weight: torch.Tensor
    logit_row_indices: torch.Tensor
    logits: torch.Tensor
    sampled_ids: torch.Tensor
    sampling_temperatures: torch.Tensor
    sampling_top_ks: torch.Tensor
    sampling_top_ps: torch.Tensor
    sampling_seeds: torch.Tensor
    sampling_positions: torch.Tensor

    @property
    def inherited_host_tensors(self):
        return self.norm_weight, self.head_weight

    @property
    def all_host_tensors(self):
        return (self.norm_weight, self.head_weight, self.logit_row_indices,
                self.logits, self.sampled_ids, self.sampling_temperatures,
                self.sampling_top_ks, self.sampling_top_ps, self.sampling_seeds,
                self.sampling_positions)


def load_final_output_host_resources(model_dir, topology: SegmentTopology, *,
                                     max_logit_rows: int = 16, chunk_rows: int = 1024,
                                     max_host_bytes: int = 16 << 30) -> FinalOutputHostResources:
    """Load LM-head TP vocabulary shards before the worker forks."""
    if (not isinstance(topology, SegmentTopology) or topology.tp != 1
            or topology.dp not in (4, 8)):
        raise ValueError("V4.1 final output requires TP1/DP4 or TP1/DP8 placement")
    if any(type(value) is not int or value <= 0 for value in
           (max_logit_rows, chunk_rows, max_host_bytes)):
        raise ValueError("final output capacities and memory budget must be positive")
    lm_head_tp = topology.lm_head_tp
    loader = V41WeightLoader(model_dir, tp_size=lm_head_tp, tp_rank=0,
                             ep_size=topology.world, ep_rank=0)
    vocab, hidden = loader.config.vocab_size, loader.config.hidden_size
    if vocab % lm_head_tp:
        raise ValueError("LM-head vocabulary must divide LM-head TP size")
    shard_rows = vocab // lm_head_tp
    sampled_pad = 8
    required_bytes = (topology.world * shard_rows * hidden * 2
                      + topology.world * hidden * 2
                      + topology.world * max_logit_rows * vocab * 4
                      + topology.world * max_logit_rows * (1 + sampled_pad) * 4
                      + topology.world * max_logit_rows * (2 * 4 + 2 * 4 + 8))
    if required_bytes > max_host_bytes:
        raise ValueError(f"final output host buffers require {required_bytes} bytes")

    norm = torch.empty((topology.world, hidden), dtype=torch.bfloat16).share_memory_()
    head = torch.empty((topology.world, hidden, shard_rows), dtype=torch.bfloat16).share_memory_()
    indices = torch.full((topology.world, max_logit_rows), -1, dtype=torch.int32).share_memory_()
    logits = torch.zeros((topology.world, max_logit_rows, vocab), dtype=torch.float32).share_memory_()
    sampled = torch.full((topology.world, max_logit_rows, sampled_pad), -1,
                         dtype=torch.int32).share_memory_()
    # Default to normalized greedy controls for rows without a request sampling policy.
    sampling_temperatures = torch.full(
        (topology.world, max_logit_rows), SAMPLING_EPS, dtype=torch.float32,
    ).share_memory_()
    sampling_top_ks = torch.full((topology.world, max_logit_rows), -1, dtype=torch.int32).share_memory_()
    sampling_top_ps = torch.ones((topology.world, max_logit_rows), dtype=torch.float32).share_memory_()
    sampling_seeds = torch.zeros((topology.world, max_logit_rows), dtype=torch.int64).share_memory_()
    sampling_positions = torch.zeros((topology.world, max_logit_rows), dtype=torch.int32).share_memory_()

    norm_value = loader.load("norm.weight").weight
    if norm_value.dtype != torch.bfloat16 or tuple(norm_value.shape) != (hidden,):
        raise ValueError("checkpoint final Norm weight disagrees with the lib output ABI")
    norm.copy_(norm_value.expand_as(norm))
    from models.deepseek_v4_1_flash.quant import pack_bf16_nz

    # Keep each head.weight read inside V41WeightLoader's conservative estimate budget
    # (total * 12 + 1 MiB) even for larger hidden dimensions.
    max_budget_rows = max(1, (loader.max_load_bytes - (1 << 20)) // (12 * hidden * 2))
    effective_chunk_rows = min(chunk_rows, max_budget_rows)

    def _load_tp_shard(tp_rank: int):
        rank_loader = (loader if tp_rank == 0 else V41WeightLoader(
            model_dir, tp_size=lm_head_tp, tp_rank=tp_rank,
            ep_size=topology.world, ep_rank=tp_rank))
        with rank_loader.store.slice_session() as session:
            for start in range(0, shard_rows, effective_chunk_rows):
                stop = min(start + effective_chunk_rows, shard_rows)
                value = rank_loader.load_rows("head.weight", start, stop, session=session).weight
                if value.dtype != torch.bfloat16 or tuple(value.shape) != (stop - start, hidden):
                    raise ValueError("checkpoint LM-head shard disagrees with the lib output ABI")
                head[tp_rank, :, start:stop].copy_(value.t())
        head[tp_rank].copy_(pack_bf16_nz(head[tp_rank]))

    if lm_head_tp > 1:
        previous_threads = torch.get_num_threads()
        if previous_threads != 1:
            torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(max_workers=lm_head_tp) as pool:
                list(pool.map(_load_tp_shard, range(lm_head_tp)))
        finally:
            if previous_threads != 1:
                torch.set_num_threads(previous_threads)
    else:
        _load_tp_shard(0)
    for group in range(1, topology.world // lm_head_tp):
        for tp_rank in range(lm_head_tp):
            head[group * lm_head_tp + tp_rank].copy_(head[tp_rank])
    return FinalOutputHostResources(
        norm, head, indices, logits, sampled, sampling_temperatures,
        sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
    )


class FinalOutputWeights:
    """Keep output weights and optional decode logits resident.

    The host resources must exist before the shared DistributedWorker forks.
    The caller owns and closes the worker after this runtime releases its tensors.
    """

    def __init__(self, worker, topology: SegmentTopology, host: FinalOutputHostResources, *, device_logits=False):
        if not isinstance(host, FinalOutputHostResources) or not isinstance(topology, SegmentTopology):
            raise ValueError("final output requires host resources and a segment topology")
        world = topology.world
        if any(not tensor.is_shared() for tensor in host.all_host_tensors):
            raise ValueError("final output host buffers must be shared before worker creation")
        expected_logit_rows = (topology.decode_batch + 15) // 16 * 16
        if (host.norm_weight.dtype != torch.bfloat16 or host.norm_weight.shape != (world, host.head_weight.shape[1])
                or host.head_weight.dtype != torch.bfloat16 or host.head_weight.shape[0] != world
                or host.logit_row_indices.dtype != torch.int32
                or host.logit_row_indices.shape != (world, expected_logit_rows)
                or host.logits.dtype != torch.float32
                or host.logits.shape != (world, expected_logit_rows, host.head_weight.shape[-1] * topology.lm_head_tp)
                or host.sampled_ids.dtype != torch.int32
                or host.sampled_ids.shape != (world, expected_logit_rows, 8)
                or host.sampling_temperatures.dtype != torch.float32
                or host.sampling_temperatures.shape != (world, expected_logit_rows)
                or host.sampling_top_ks.dtype != torch.int32
                or host.sampling_top_ks.shape != (world, expected_logit_rows)
                or host.sampling_top_ps.dtype != torch.float32
                or host.sampling_top_ps.shape != (world, expected_logit_rows)
                or host.sampling_seeds.dtype != torch.int64
                or host.sampling_seeds.shape != (world, expected_logit_rows)
                or host.sampling_positions.dtype != torch.int32
                or host.sampling_positions.shape != (world, expected_logit_rows)):
            raise ValueError("final output host buffers disagree with the lib TP1/DP ABI")
        self.worker, self.host, self.topology = worker, host, topology
        self._resident = []
        try:
            self.norm_weight = worker.alloc_stacked_tensor(host.norm_weight)
            self._resident.append(self.norm_weight)
            self.head_weight = worker.alloc_stacked_tensor(host.head_weight)
            self._resident.append(self.head_weight)
            self.device_logits = None
            if device_logits:
                self.device_logits = alloc_device_buffer(worker, host.logits.shape, host.logits.dtype, stacked=True)
                self._resident.append(self.device_logits)
            self.sampling_temperatures = worker.alloc_stacked_tensor(host.sampling_temperatures)
            self._resident.append(self.sampling_temperatures)
            self.sampling_top_ks = worker.alloc_stacked_tensor(host.sampling_top_ks)
            self._resident.append(self.sampling_top_ks)
            self.sampling_top_ps = worker.alloc_stacked_tensor(host.sampling_top_ps)
            self._resident.append(self.sampling_top_ps)
            self.sampling_seeds = worker.alloc_stacked_tensor(host.sampling_seeds)
            self._resident.append(self.sampling_seeds)
            self.sampling_positions = worker.alloc_stacked_tensor(host.sampling_positions)
            self._resident.append(self.sampling_positions)
        except BaseException:
            self.close()
            raise

    def close(self):
        for tensor in reversed(self._resident):
            self.worker.free_stacked_tensor(tensor)
        self._resident.clear()


class PrefillForwardSegment:
    """Run the lib's complete 40-layer prefill using resident decode weights."""

    def __init__(self, worker, program, param_names, run_config, topology,
                 weights, metadata, cache, final, engram=None, *,
                 dspark_weights=None, dspark_cache=None, embedding_weight=None,
                 rope=None):
        self.worker, self.program = worker, program
        self.param_names = tuple(param_names)
        self.run_config, self.metadata = run_config, metadata
        self._dispatch_run_config = _with_calendar_pgo_mode(run_config, "prefill")
        self._uses_device_embedding = (
            "embedding_weight" in self.param_names and embedding_weight is not None
        )
        self._embedding_weight = embedding_weight if self._uses_device_embedding else None
        self._rope = rope
        self._initial_pre = None
        self.failed = False
        self._owned = []
        try:
            self.hidden_states = alloc_device_buffer(
                worker, (topology.world, topology.local_capacity,
                         final.host.head_weight.shape[1]), torch.bfloat16, stacked=True)
            self._owned.append(self.hidden_states)
            self.residual = self.hidden_states
            self.pre_mix = None
            meta_args = dict(metadata.full_arguments())
            if self._rope is not None:
                meta_args["freqs_cos"] = self._rope.freqs_cos
                meta_args["freqs_sin"] = self._rope.freqs_sin
            if ("initial_pre" in self.param_names
                    and "full_initial_pre" in metadata.fields
                    and hasattr(worker, "copy_to")):
                host_initial_pre = metadata.fields["full_initial_pre"]
                self._initial_pre = alloc_device_buffer(
                    worker, tuple(host_initial_pre.shape), host_initial_pre.dtype, stacked=True,
                )
                self._owned.append(self._initial_pre)
                _copy_stacked_host_to_device(worker, host_initial_pre, self._initial_pre)
                meta_args["initial_pre"] = self._initial_pre
            if self._uses_device_embedding:
                meta_args.pop("embedding", None)
                meta_args["embedding_weight"] = self._embedding_weight
            self.arguments = dict(
                meta_args,
                **{
                    name: weights.full(name)
                    for name in weights.layout_names
                    if name not in _PACKED_QKV_FIELDS
                },
                **cache.prefill_full_views(),
                final_norm_weight=final.norm_weight, lm_head_weight=final.head_weight,
                hidden_states=self.hidden_states,
                logits=final.device_logits if getattr(final, "device_logits", None) is not None else final.host.logits,
                sampled_ids=final.host.sampled_ids,
            )
            if ("dspark_target_hidden" in self.param_names
                    and "dspark_target_hidden" not in self.arguments):
                self.dspark_target_hidden = alloc_device_buffer(
                    worker, (topology.world, topology.local_capacity, DSPARK_MAIN_HIDDEN_SIZE),
                    torch.bfloat16, stacked=True)
                self._owned.append(self.dspark_target_hidden)
                self.arguments["dspark_target_hidden"] = self.dspark_target_hidden
            else:
                self.dspark_target_hidden = None
            if "draft_window_cache" in self.param_names:
                if dspark_weights is None or dspark_cache is None:
                    raise MissingCompositeInterface(
                        "V4.1 DSpark prefill requires resident draft weights and cache"
                    )
                self.arguments.update(
                    draft_main_proj_weight=dspark_weights.full("main_proj_weight"),
                    draft_main_proj_scale=dspark_weights.full("main_proj_scale"),
                    draft_main_norm_weight=dspark_weights.full("main_norm_weight"),
                    draft_wkv=dspark_weights.full("wkv"),
                    draft_wkv_scale=dspark_weights.full("wkv_scale"),
                    draft_kv_norm_weight=dspark_weights.full("kv_norm_weight"),
                    draft_window_cache=dspark_cache.window_cache,
                )
            # Keep the binding readable against one older cached prefill
            # artifact while the source tree tracks the current lib ABI.
            for name in _SAMPLING_INPUTS:
                if name in self.param_names:
                    self.arguments[name] = getattr(final, name)
            if engram is not None and "engram_ids" in param_names:
                self.arguments.update(engram_ids=metadata.fields["engram_ids"],
                                      engram_wkv=engram.wkv,
                                      engram_wkv_scale=engram.wkv_scale,
                                      engram_weight=engram.weight)
            elif "engram_ids" not in param_names:
                self.arguments.pop("engram_ids", None)
            _bind_engram_window_arguments(self.arguments, self.param_names, engram, phase="prefill")
            if len(self.param_names) != len(set(self.param_names)) or set(self.param_names) != set(self.arguments):
                missing = sorted(set(self.param_names) - set(self.arguments))
                extra = sorted(set(self.arguments) - set(self.param_names))
                raise ValueError(
                    f"lib full prefill ABI differs from the serving binding: "
                    f"missing={missing} extra={extra}"
                )
        except BaseException:
            self.close()
            raise

    def _build_arguments(self, *, metadata=None, sampling_inputs=None, logits=None, sampled_ids=None):
        meta = self.metadata if metadata is None else metadata
        arguments = dict(self.arguments)
        if meta is not self.metadata:
            meta_args = dict(meta.full_arguments())
            if self._rope is not None:
                meta_args["freqs_cos"] = self._rope.freqs_cos
                meta_args["freqs_sin"] = self._rope.freqs_sin
            if self._initial_pre is not None:
                meta_args["initial_pre"] = self._initial_pre
            if self._uses_device_embedding:
                meta_args.pop("embedding", None)
                meta_args["embedding_weight"] = self._embedding_weight
            arguments.update(meta_args)
            if "engram_ids" in self.param_names and "engram_ids" in meta.fields:
                arguments["engram_ids"] = meta.fields["engram_ids"]
            elif "engram_ids" not in self.param_names:
                arguments.pop("engram_ids", None)
        arguments.update(meta.dynamic_full_arguments())
        if sampling_inputs is not None:
            arguments.update(sampling_inputs)
        if logits is not None and "logits" in self.param_names:
            arguments["logits"] = logits
        if sampled_ids is not None and "sampled_ids" in self.param_names:
            arguments["sampled_ids"] = sampled_ids
        return _bind_program_array_args(self.worker, self.program, self.param_names, arguments)

    def run(self, *, metadata=None, sampling_inputs=None, logits=None):
        with profile_span('v41.PrefillForwardSegment.run', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("full prefill failed; recreate the worker before reuse")
            if not getattr(self.worker, "_persistent", False):
                raise RuntimeError("full prefill requires a persistent worker")
            try:
                arguments = self._build_arguments(
                    metadata=metadata, sampling_inputs=sampling_inputs, logits=logits,
                )
                dispatch_cfg = getattr(self, "_dispatch_run_config", self.run_config)
                if _needs_outer_calendar_hash(dispatch_cfg):
                    dispatch_cfg = _with_outer_calendar_hash(
                        dispatch_cfg, _compute_prefill_outer_calendar_hash(arguments),
                    )
                with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                    self.worker.run(self.program.compiled,
                                    *(arguments[name] for name in self.param_names),
                                    config=dispatch_cfg)
            except BaseException:
                self.failed = True
                raise
            return LayerState(self.residual, self.pre_mix, "tp_local_token")

    def submit(self, *, metadata=None, sampling_inputs=None, logits=None, sampled_ids=None):
        """Submit one full-graph prefill run asynchronously without blocking."""
        with profile_span('v41.PrefillForwardSegment.submit', cat='v41.host', level='verbose'):
            if self.failed:
                raise RuntimeError("full prefill failed; recreate the worker before reuse")
            if not getattr(self.worker, "_persistent", False):
                raise RuntimeError("full prefill requires a persistent worker")
            try:
                arguments = self._build_arguments(
                    metadata=metadata, sampling_inputs=sampling_inputs,
                    logits=logits, sampled_ids=sampled_ids,
                )
                dispatch_cfg = getattr(self, "_dispatch_run_config", self.run_config)
                if _needs_outer_calendar_hash(dispatch_cfg):
                    dispatch_cfg = _with_outer_calendar_hash(
                        dispatch_cfg, _compute_prefill_outer_calendar_hash(arguments),
                    )
                dispatch_cfg, captured_swimlane = _maybe_enable_prefill_swimlane(dispatch_cfg, arguments)
                with profile_span("v41.worker.submit", cat="v41.host", level="verbose"):
                    handle = self.worker.submit(self.program.compiled,
                                                *(arguments[name] for name in self.param_names),
                                                config=dispatch_cfg)
                if captured_swimlane:
                    _preserve_swimlane_capture(handle)
                return handle
            except BaseException:
                self.failed = True
                raise

    def close(self):
        for tensor in reversed(self._owned):
            self.worker.free_stacked_tensor(tensor)
        self._owned.clear()


class ResidentDSparkWeights:
    """Upload deferred DSpark weights one EP rank and layer at a time.

    The checkpoint contract deliberately exposes bounded ``load_layer_packed``
    reads.  Keep that property here: the worker owns the final ``[EP, 3, ...]``
    tensors while only one rank/layer temporary exists on the host.
    """

    def __init__(self, worker, model_dir, world, *, native_moe=False):
        from .dspark_weights import V41DSparkWeightContract
        from .weight_loader import V41WeightLoader

        self.worker = worker
        self.tensors = {}
        self._owned = []
        contracts = [
            V41DSparkWeightContract(V41WeightLoader(
                model_dir, tp_size=1, tp_rank=0, ep_size=world, ep_rank=rank,
                max_load_bytes=512 << 20, native_moe=native_moe,
            )) for rank in range(world)
        ]
        copy_pool = ThreadPoolExecutor(max_workers=world) if world > 1 else None
        try:
            # Heads are replicated over EP.  Read them once and upload one copy
            # to every rank; the three draft layers remain rank-local.
            heads = contracts[0].load_heads().tensors
            for name, value in heads.items():
                shards = []
                for rank in range(world):
                    shard = worker.alloc_tensor(tuple(value.shape), value.dtype, worker_id=rank)
                    self._owned.append((rank, shard))
                    shards.append(shard)
                self._copy_all_ranks(worker, shards, value, copy_pool=copy_pool)
                shape, worker_ids = (world, *value.shape), tuple(range(world))
                self.tensors[name] = StackedDeviceTensor(shards, shape, worker_ids)

            layer_shapes = {}
            layer_handles = {}
            split_contract = all(
                hasattr(c, "load_layer_shared_packed") and hasattr(c, "load_layer_routed_packed")
                for c in contracts
            )
            # Stream one draft layer at a time across EP ranks, overlapping
            # rank-local packing and per-rank H2D transfers.
            for layer in range(3):
                if split_contract:
                    if copy_pool is not None:
                        shared_future = copy_pool.submit(contracts[0].load_layer_shared_packed, layer)
                        routed_futures = [
                            copy_pool.submit(contract.load_layer_routed_packed, layer)
                            for contract in contracts
                        ]
                        shared_packed = shared_future.result()
                        per_rank_packed = [future.result() for future in routed_futures]
                    else:
                        shared_packed = contracts[0].load_layer_shared_packed(layer)
                        per_rank_packed = [contracts[0].load_layer_routed_packed(layer)]
                    for name, value in shared_packed.items():
                        shape = tuple(value.shape)
                        previous = layer_shapes.get(name)
                        if previous is not None and previous != (shape, value.dtype):
                            raise ValueError(f"DSpark rank/layer shape mismatch for {name}")
                        layer_shapes[name] = (shape, value.dtype)
                        handles = layer_handles.setdefault(name, [None] * world)
                        for rank in range(world):
                            if handles[rank] is None:
                                handles[rank] = worker.alloc_tensor(
                                    (3, *shape), value.dtype, worker_id=rank)
                                self._owned.append((rank, handles[rank]))
                        self._copy_all_ranks(
                            worker, handles, value,
                            offset=layer * value.numel() * value.element_size(),
                            copy_pool=copy_pool,
                        )
                    shared_packed = None
                else:
                    if copy_pool is not None:
                        per_rank_packed = list(copy_pool.map(
                            lambda contract: contract.load_layer_packed(layer).tensors, contracts,
                        ))
                    else:
                        per_rank_packed = [contracts[0].load_layer_packed(layer).tensors]
                copy_jobs = []
                for rank, packed in enumerate(per_rank_packed):
                    for name, value in packed.items():
                        shape = tuple(value.shape)
                        previous = layer_shapes.get(name)
                        if previous is not None and previous != (shape, value.dtype):
                            raise ValueError(f"DSpark rank/layer shape mismatch for {name}")
                        layer_shapes[name] = (shape, value.dtype)
                        handles = layer_handles.setdefault(name, [None] * world)
                        if handles[rank] is None:
                            handles[rank] = worker.alloc_tensor(
                                (3, *shape), value.dtype, worker_id=rank)
                            self._owned.append((rank, handles[rank]))
                        copy_jobs.append((
                            handles[rank], value, rank,
                            layer * value.numel() * value.element_size(),
                        ))
                if copy_pool is not None:
                    by_rank = [[] for _ in range(world)]
                    for job in copy_jobs:
                        by_rank[job[2]].append(job)

                    def _upload_rank(jobs):
                        for dst, src, rank, offset in jobs:
                            self._copy(worker, dst, src, rank, offset=offset)

                    for _ in copy_pool.map(_upload_rank, by_rank):
                        pass
                    by_rank.clear()
                    job = None
                else:
                    for dst, src, rank, offset in copy_jobs:
                        self._copy(worker, dst, src, rank, offset=offset)
                packed = value = None
                del per_rank_packed, copy_jobs
            for name, (shape, dtype) in layer_shapes.items():
                handles = layer_handles[name]
                if any(handle is None for handle in handles):
                    raise ValueError(f"DSpark layer field {name} was not loaded for every EP rank")
                self.tensors[name] = StackedDeviceTensor(
                    tuple(handles), (world, 3, *shape), tuple(range(world)))
        except BaseException:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
            self.close()
            raise
        finally:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)

    @classmethod
    def _copy_all_ranks(cls, worker, shards, source, *, offset=0, copy_pool=None):
        if copy_pool is not None:
            def _copy_rank(rank_and_shard):
                rank, shard = rank_and_shard
                cls._copy(worker, shard, source, rank, offset=offset)

            for _ in copy_pool.map(_copy_rank, enumerate(shards)):
                pass
        else:
            for rank, shard in enumerate(shards):
                cls._copy(worker, shard, source, rank, offset=offset)

    @staticmethod
    def _copy(worker, destination, source, rank, *, offset=0):
        destination_ptr = destination.data_ptr
        if callable(destination_ptr):
            destination_ptr = destination_ptr()
        worker.copy_to(
            destination_ptr, source.data_ptr(), source.numel() * source.element_size(),
            dst_offset=offset, worker_id=rank,
        )

    def full(self, name):
        return self.tensors[name]

    def close(self):
        for rank, tensor in reversed(self._owned):
            self.worker.free_tensor(tensor, worker_id=rank)
        self._owned.clear()
        self.tensors.clear()


class ResidentDSparkEmbedding:
    """Stream the full target embedding into one device shard per EP rank."""

    def __init__(self, worker, model_dir, world, *, chunk_rows=2048):
        from pypto.runtime import StackedDeviceTensor
        from .weight_loader import V41WeightLoader

        self.worker = worker
        self._owned = []
        loader = V41WeightLoader(model_dir, tp_size=1, tp_rank=0, ep_size=world, ep_rank=0)
        vocab, hidden = loader.config.vocab_size, loader.config.hidden_size
        shards = []
        copy_pool = ThreadPoolExecutor(max_workers=world) if world > 1 else None
        try:
            for rank in range(world):
                shard = worker.alloc_tensor((vocab, hidden), torch.bfloat16, worker_id=rank)
                self._owned.append((rank, shard))
                shards.append(shard)
            row_bytes = hidden * 2
            store = getattr(loader, "store", None)
            use_session = store is not None and hasattr(store, "slice_session")
            with ExitStack() as stack:
                session = stack.enter_context(store.slice_session()) if use_session else None
                for start in range(0, vocab, chunk_rows):
                    stop = min(start + chunk_rows, vocab)
                    value = (
                        loader.load_rows("embed.weight", start, stop, session=session).weight
                        if use_session
                        else loader.load_rows("embed.weight", start, stop).weight
                    )
                    if value.dtype != torch.bfloat16:
                        raise ValueError("DSpark target embedding must be BF16")
                    ResidentDSparkWeights._copy_all_ranks(
                        worker, shards, value, offset=start * row_bytes, copy_pool=copy_pool,
                    )
                    del value
        except BaseException:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
            self.close()
            raise
        finally:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
        self.tensor = StackedDeviceTensor(tuple(shards), (world, vocab, hidden), tuple(range(world)))

    def close(self):
        for rank, tensor in reversed(self._owned):
            self.worker.free_tensor(tensor, worker_id=rank)
        self._owned.clear()
        self.tensor = None


class ResidentDSparkCache:
    """Private sliding-window KV pools for the three draft layers."""

    @staticmethod
    def slot_shape():
        from models.deepseek_v4_1_flash.config import WINDOW_CACHE_BYTES

        return DSPARK_DRAFT_PAGES_PER_SLOT, DSPARK_WINDOW, 1, WINDOW_CACHE_BYTES

    def __init__(self, worker, world, *, max_batch_per_dp: int = DSPARK_MAX_BATCH_PER_DP, exportable=False):
        self.worker = worker
        self.max_batch_per_dp = max_batch_per_dp
        pages, *row_shape = self.slot_shape()
        blocks = max_batch_per_dp * pages
        self.window_cache = alloc_device_buffer(
            worker, (world, DSPARK_DRAFT_LAYERS, blocks, *row_shape),
            torch.uint8, stacked=True, exportable=exportable)

    def clear_slot(self, rank, slot, zero):
        """Keep unwritten rows clean when PD transfers the whole private slot."""
        slot_bytes = zero.numel() * zero.element_size()
        shard = self.window_cache.shards[rank]
        max_batch_per_dp = getattr(self, "max_batch_per_dp", DSPARK_MAX_BATCH_PER_DP)
        for layer in range(DSPARK_DRAFT_LAYERS):
            self.worker.copy_to(
                shard.data_ptr, zero.data_ptr(), slot_bytes,
                dst_offset=(layer * max_batch_per_dp + slot) * slot_bytes,
                worker_id=self.window_cache.worker_ids[rank],
            )

    def close(self):
        for name in ("window_cache",):
            tensor = getattr(self, name, None)
            if tensor is not None:
                self.worker.free_stacked_tensor(tensor)
                setattr(self, name, None)


class ResidentDSparkBuffers:
    """Persistent device state, scratch, and RoPE buffers for proposal-first DSpark decode."""

    def __init__(self, worker, host_resources):
        from .dspark_resources import DSparkHostState

        self.worker = worker
        self.host = host_resources
        self._owned = []
        self._dirty_slots: set[tuple[int, int]] = set()
        try:
            self.state = DSparkHostState(
                slot_ids=host_resources.state.slot_ids,
                generations=host_resources.state.generations,
                tokens=self._alloc(host_resources.state.tokens),
                meta=self._alloc(host_resources.state.meta),
                mtp_token_ids_pool=self._alloc(host_resources.state.mtp_token_ids_pool),
                mtp_confidence_pool=self._alloc(host_resources.state.mtp_confidence_pool),
                mtp_logprobs_index_pool=self._alloc(host_resources.state.mtp_logprobs_index_pool),
                mtp_logprobs_pool=self._alloc(host_resources.state.mtp_logprobs_pool),
            )
            self.decode_workspace = {
                name: self._alloc(host_resources.decode_workspace[name])
                for name in _DSPARK_RESIDENT_DECODE_SCRATCH
            }
            self.rope_tables = {
                name: self._alloc(value)
                for name, value in host_resources.rope_tables.items()
            }
        except BaseException:
            self.close()
            raise

    def bind_engram_tables(self, host):
        """Upload rank-indexed Engram lookup tables once for DSpark decode."""
        world = self.host.state.tokens.shape[0]
        tables = {}
        for field in ("token_map", "multipliers", "primes", "offsets"):
            table = getattr(host, field).contiguous()
            tables[f"engram_{field}"] = self._alloc(table.unsqueeze(0).expand(world, *table.shape))
        return tables

    def _alloc(self, host):
        value = alloc_device_buffer(self.worker, tuple(host.shape), host.dtype, stacked=True)
        self._owned.append(value)
        self._copy(host, value)
        return value

    def _copy(self, host, device):
        if device is host:
            return
        for rank, shard in enumerate(device.shards):
            destination = shard.data_ptr
            if callable(destination):
                destination = destination()
            self.worker.copy_to(
                destination, host[rank].data_ptr(),
                host[rank].numel() * host.element_size(), dst_offset=0,
                worker_id=device.worker_ids[rank],
            )

    def _copy_slot_header(self, rank: int, slot: int) -> None:
        from .dspark_resources import _STATE_HEADER_WIDTH

        host = self.host.state
        tokens_row = host.tokens[rank, slot]
        tokens_bytes = tokens_row.numel() * tokens_row.element_size()
        tokens_shard = self.state.tokens.shards[rank]
        tokens_dst = tokens_shard.data_ptr() if callable(tokens_shard.data_ptr) else tokens_shard.data_ptr
        self.worker.copy_to(
            tokens_dst, tokens_row.data_ptr(), tokens_bytes,
            dst_offset=slot * tokens_bytes, worker_id=self.state.tokens.worker_ids[rank],
        )
        meta_row_bytes = host.meta.shape[2] * host.meta.element_size()
        meta_header = host.meta[rank, slot, :_STATE_HEADER_WIDTH]
        meta_shard = self.state.meta.shards[rank]
        meta_dst = meta_shard.data_ptr() if callable(meta_shard.data_ptr) else meta_shard.data_ptr
        self.worker.copy_to(
            meta_dst, meta_header.data_ptr(),
            meta_header.numel() * meta_header.element_size(),
            dst_offset=slot * meta_row_bytes, worker_id=self.state.meta.worker_ids[rank],
        )

    def initialize_slot(
        self, rank: int, slot: int, *, generation: int, prompt_length: int,
        anchor_token: int, position_limit: int, engram_history=None,
        defer_device_copy: bool = False,
    ) -> None:
        self.host.state.initialize_slot(
            rank, slot, generation=generation, prompt_length=prompt_length,
            anchor_token=anchor_token, position_limit=position_limit,
            engram_history=engram_history,
        )
        if defer_device_copy:
            self._dirty_slots.add((rank, slot))
        else:
            self._dirty_slots.discard((rank, slot))
            self._copy_slot_header(rank, slot)

    def reset_slot(self, rank: int, slot: int, generation: int) -> None:
        self.host.state.reset_slot(rank, slot, generation=generation)
        self._dirty_slots.discard((rank, slot))
        self._copy_slot_header(rank, slot)

    def reset_slot_host_only(
        self, rank: int, slot: int, generation: int, *, mark_dirty: bool = False,
    ) -> None:
        self.host.state.reset_slot(rank, slot, generation=generation)
        if mark_dirty:
            self._dirty_slots.add((rank, slot))
        else:
            self._dirty_slots.discard((rank, slot))

    def has_dirty_slots(self) -> bool:
        return bool(self._dirty_slots)

    def flush_dirty_slots(self) -> int:
        if not self._dirty_slots:
            return 0
        pending = sorted(self._dirty_slots)
        flushed = 0
        for rank, slot in pending:
            self._copy_slot_header(rank, slot)
            self._dirty_slots.discard((rank, slot))
            flushed += 1
        return flushed

    def stage_dirty_slots_into(
        self,
        slot_buffers,
        *,
        exclude: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset(),
    ) -> int:
        """Stage non-excluded dirty slot headers into per-step ping-pong host buffers."""
        from .dspark_resources import _STATE_HEADER_WIDTH

        slot_buffers.init_slot_mask.zero_()
        if not self._dirty_slots:
            return 0
        host = self.host.state
        staged = 0
        for rank, slot in sorted(self._dirty_slots):
            if (rank, slot) in exclude:
                continue
            slot_buffers.init_state_tokens[rank, slot].copy_(host.tokens[rank, slot])
            slot_buffers.init_state_meta[rank, slot, :_STATE_HEADER_WIDTH].copy_(
                host.meta[rank, slot, :_STATE_HEADER_WIDTH]
            )
            slot_buffers.init_slot_mask[rank, slot] = 1
            self._dirty_slots.discard((rank, slot))
            staged += 1
        return staged

    def close(self):
        for tensor in reversed(self._owned):
            self.worker.free_stacked_tensor(tensor)
        self._owned.clear()


_DSPARK_RESIDENT_DECODE_SCRATCH = frozenset((
    "x_hc", "pre_mix", "position_ids", "request_ids", "window_slots", "window_indices",
    "c2a_slots", "c1a_slots", "query_starts", "target_hidden_padded",
    "target_sampled_ids", "num_sampled", "anchor_ids", "first_query_positions",
    "context_slots", "context_rope_cos", "context_rope_sin", "query_rope_cos", "query_rope_sin",
    "draft_head_hidden", "draft_ids", "confidences", "committed",
))


class _DSparkOrchestratorRunner:
    """Adapt the lib's callable stage runner to resident serving resources."""

    def __init__(self, resources, phase="decode"):
        if phase != "decode":
            raise ValueError("DSpark proposal-first orchestrator only supports 'decode'")
        self.resources = resources
        self.expected = DECODE_STAGE_ORDER
        self.index = 0

    def __call__(self, _entry, arguments):
        if self.index >= len(self.expected):
            raise RuntimeError("V4.1 DSpark lib emitted more stages than its ABI")
        stage = self.expected[self.index]
        self.index += 1
        self.resources.dispatch_dspark(stage, arguments)

    def finish(self):
        if self.index != len(self.expected):
            raise RuntimeError(
                "V4.1 DSpark lib emitted an incomplete stage sequence: "
                f"{self.index}/{len(self.expected)}"
            )


class V41ResidentResources:
    """Own resident buffers and their shared host mappings until worker close.

    This is the resource lifetime for a production binding, not an executable
    binding by itself: the caller still has to lower every prefill/decode ABI
    argument and dispatch the compiled layer programs.
    """

    def __init__(self, programs, run_config, *, weight_bank, weight_layout, weight_slices, weight_param_names,
                 cache_plan, state_reset, page_resets, final_host,
                 prefill_host, topology, decode_head_program, decode_head_param_names,
                 engram_host=None,
                 decode_input_host=None, decode_host=None, worker_factory=make_segment_worker,
                 prefill_program=None, prefill_param_names=None,
                 prefill_hosts=None, model_dir=None,
                 dspark_programs=None, dspark_param_names=None, max_seq_len=None,
                 dspark_weight_contract=None, dspark_lowering_provider=None,
                 dspark_host_resources=None, exportable_cache_fields=frozenset(), chip_service_factories=None):
        if decode_host is not None and (decode_input_host is None or
                decode_host.topology != decode_input_host.topology):
            raise ValueError("decode metadata and input must share one TP-local topology")
        resolved_prefill_hosts = (
            tuple(prefill_hosts) if prefill_hosts is not None else (prefill_host,)
        )
        prefill_inherited = tuple(
            t for h in resolved_prefill_hosts for t in h.inherited_host_tensors
        )
        inherited = ((() if decode_input_host is None else decode_input_host.inherited_host_tensors)
                     + prefill_inherited
                     + (() if decode_host is None else decode_host.inherited_host_tensors)
                     + (() if engram_host is None else engram_host.inherited_host_tensors)
                     + final_host.all_host_tensors
                     + (() if dspark_host_resources is None
                        else dspark_host_resources.inherited_host_tensors())
                     + (state_reset, *page_resets.values()))
        export_draft = DSPARK_DRAFT_WINDOW in exportable_cache_fields
        self._draft_slot_reset = None
        if export_draft:
            self._draft_slot_reset = torch.zeros(ResidentDSparkCache.slot_shape(), dtype=torch.uint8).share_memory_()
            inherited += (self._draft_slot_reset,)
        if any(not tensor.is_shared() for tensor in inherited):
            raise ValueError("all inherited V4.1 host buffers must be shared before worker creation")
        if weight_bank is not None:
            weight_bank.finish(weight_param_names)
            inherited = tuple(weight_bank.tensors.values()) + inherited
        use_external_engram = (
            engram_host is not None
            and _uses_external_engram_windows(
                prefill_param_names,
                weight_param_names,
                (dspark_param_names or {}).get("decode"),
            )
        )
        worker_started = time.perf_counter()
        with ExitStack() as sources:
            worker_kwargs = {}
            if chip_service_factories is not None:
                worker_kwargs["chip_service_factories"] = chip_service_factories
            if engram_host is not None and not use_external_engram:
                worker_kwargs["window_sources"] = sources.enter_context(engram_host.window_sources.open())
            if worker_factory is make_segment_worker:
                disable_pgo_programs = _select_disable_pgo_programs(programs, prefill_program)
                enable_pgo_programs = tuple(
                    prog for prog in programs if prog not in disable_pgo_programs
                )
                if disable_pgo_programs:
                    worker_kwargs["disable_pgo_programs"] = disable_pgo_programs
                if enable_pgo_programs:
                    worker_kwargs["enable_pgo_programs"] = enable_pgo_programs
            self.worker = worker_factory(programs, run_config, inherited, **worker_kwargs)
            self._window_sources = sources.pop_all()
        _LOG.info("V4.1 distributed worker startup %.2fs", time.perf_counter() - worker_started)
        try:
            import pypto  # noqa: PLC0415

            _LOG.info("V4.1 PyPTO JIT cache stats: %s", pypto.cache_stats())
        except Exception:  # noqa: BLE001
            pass
        self.run_config = run_config
        self._topology = topology
        self._decode_run_config = _with_calendar_pgo_mode(run_config, "decode")
        self.host_resources = (decode_input_host, prefill_host, decode_host,
                               final_host, dspark_host_resources, state_reset, page_resets)
        self.prefill_host = prefill_host
        self.engram_host = engram_host
        self.decode_host = decode_host
        self.dspark_host_resources = dspark_host_resources
        self.dspark_weights = None
        self.dspark_embedding = None
        self.dspark_cache = None
        self.dspark_buffers = None
        self.dspark_engram_tables = None
        self.rope = None
        self.ledger = None
        self._dspark_decode_arg_cache = {}
        self._dspark_decode_arg_cache_key = None
        self._owned = []
        self._step = None
        self._active_prefill_steps = {}
        self._output_rows = None
        self._group_counts = None
        self._prefill_fwd = None
        self._decode_fwd = None
        self._decode_binding = None
        self._first_dispatches = set()
        self._decode_head_program = decode_head_program
        self._decode_head_param_names = tuple(decode_head_param_names)
        self._weight_param_names = tuple(weight_param_names)
        self._prefill_binding = (prefill_program, prefill_param_names, run_config, prefill_host.topology)
        self.dspark_programs = dict(dspark_programs or {})
        self.dspark_param_names = dict(dspark_param_names or {})
        self._validate_resident_decode_contract()
        self.weights = None
        self.dspark_weight_contract = dspark_weight_contract
        if dspark_lowering_provider is not None and not hasattr(
                dspark_lowering_provider, "lower_decode"):
            raise TypeError(
                "V4.1 DSpark lowering provider must expose lower_decode"
            )
        self.dspark_lowering_provider: DSparkLoweringProvider | None = dspark_lowering_provider
        self.failed = False
        self.closed = False
        try:
            with closing(weight_slices):
                self.weights = ResidentFullDecodeWeights(
                    self.worker, weight_layout, weight_param_names, weight_slices)
            _log_host_memory("backbone upload")
            self.decode_input = (None if decode_input_host is None else
                                 self._own(InputStateRuntime(self.worker, decode_input_host)))
            self.final = self._own(FinalOutputWeights(
                self.worker, topology, final_host, device_logits=True,
            ))
            rope_host = decode_host if decode_host is not None else prefill_host
            if (rope_host is not None
                    and getattr(rope_host, "tables", None)
                    and getattr(rope_host, "compressed_tables", None)
                    and hasattr(self.worker, "copy_to")):
                self.rope = self._own(ResidentRopeTables(
                    self.worker, topology.world, rope_host.max_seq_len,
                    rope_host.tables[""], rope_host.compressed_tables,
                ))
            if self._decode_head_program is not None:
                self._decode_head_arguments = {
                    "x_hc": None,
                    "pre_mix": None,
                    "final_norm_weight": self.final.norm_weight,
                    "lm_head_weight": self.final.head_weight,
                    "logit_rows": final_host.logit_row_indices,
                    "sampling_temperatures": self.final.sampling_temperatures,
                    "sampling_top_ks": self.final.sampling_top_ks,
                    "sampling_top_ps": self.final.sampling_top_ps,
                    "sampling_seeds": self.final.sampling_seeds,
                    "sampling_positions": self.final.sampling_positions,
                    "logits": final_host.logits,
                    "sampled_ids": final_host.sampled_ids,
                }
                head_params = set(self._decode_head_param_names)
                if (len(head_params) != len(self._decode_head_param_names)
                        or head_params != self._decode_head_arguments.keys()):
                    missing = sorted(head_params - self._decode_head_arguments.keys())
                    extra = sorted(self._decode_head_arguments.keys() - head_params)
                    raise MissingCompositeInterface(
                        "V4.1 generation-head ABI differs from the serving binding "
                        f"(declared={self._decode_head_param_names}, missing={missing}, extra={extra})"
                    )
            else:
                self._decode_head_arguments = {}
            engram_started = time.perf_counter()
            self.engram = (None if engram_host is None else self._own(
                ResidentEngramWeights(self.worker, engram_host, external_domain=use_external_engram)))
            if use_external_engram:
                _LOG.info("V4.1 engram host domain %.2fs", time.perf_counter() - engram_started)
                _log_host_memory("engram host domain")
            cache_dspark_started = time.perf_counter()
            cache = self._own(DecodeFullCachePools(
                self.worker, cache_plan, state_reset, page_resets, exportable_fields=exportable_cache_fields))
            self.cache = cache
            plan = cache.plan
            self.prefill_hosts = resolved_prefill_hosts
            for ph in self.prefill_hosts:
                ph.window_pages = plan.physical_group_blocks[plan.family_groups.window]
                ph.window_scratch_base = None
            for metadata_host in (*self.prefill_hosts, decode_host):
                if metadata_host is not None:
                    metadata_host.compressed_pages = {
                        family: plan.physical_group_blocks[getattr(plan.family_groups, family)]
                        for family in ("c2a", "c1a")
                    }
            if self.dspark_host_resources is not None:
                if dspark_weight_contract is None:
                    raise MissingCompositeInterface(
                        "V4.1 DSpark resources require the deferred checkpoint contract"
                    )
                self.dspark_weights = self._own(
                    ResidentDSparkWeights(self.worker, dspark_weight_contract.loader.model_dir,
                                          topology.world, native_moe=weight_layout.native_moe)
                )
                self.dspark_embedding = self._own(
                    ResidentDSparkEmbedding(self.worker, dspark_weight_contract.loader.model_dir,
                                            topology.world)
                )
                self.dspark_cache = self._own(
                    ResidentDSparkCache(
                        self.worker, topology.world,
                        max_batch_per_dp=self.dspark_host_resources.layout.max_batch_per_dp,
                        exportable=export_draft,
                    )
                )
                self.dspark_buffers = self._own(
                    ResidentDSparkBuffers(self.worker, self.dspark_host_resources)
                )
                if engram_host is not None:
                    self.dspark_engram_tables = self.dspark_buffers.bind_engram_tables(engram_host)
            elif (prefill_program is not None and model_dir is not None
                    and prefill_param_names is not None
                    and "embedding_weight" in prefill_param_names):
                self.dspark_embedding = self._own(
                    ResidentDSparkEmbedding(self.worker, model_dir, topology.world)
                )
            _LOG.info("V4.1 cache and dspark setup %.2fs", time.perf_counter() - cache_dspark_started)
            if prefill_program is not None:
                if prefill_param_names is None or prefill_host.full_hidden_size is None:
                    raise ValueError("full prefill binding requires its ABI and metadata")
                self._activate_prefill()
            if decode_host is not None:
                plan = cache.plan
                if decode_host.max_requests < plan.physical_request_slots:
                    raise ValueError("decode metadata must reserve the filler state slot")
                if decode_host.window_pages < plan.physical_group_blocks[plan.family_groups.window]:
                    raise ValueError("decode window metadata must cover the filler page")
                for family in ("c2a", "c1a"):
                    group = getattr(plan.family_groups, family)
                    if decode_host.compressed_pages[family] < plan.physical_group_blocks[group]:
                        raise ValueError(f"decode {family} metadata must cover the filler page")
            if weight_bank is not None:
                self.worker.release_inherited_host_tensor_refs()
        except BaseException:
            self.close()
            raise

    def _own(self, resource):
        self._owned.append(resource)
        return resource

    @property
    def supports_device_dspark_state(self) -> bool:
        params = self.dspark_param_names.get("decode")
        if not params:
            return False
        param_set = set(params)
        return "engram_history" not in param_set and "sampling_positions" not in param_set

    @property
    def supports_async_dspark_prepare(self) -> bool:
        return (
            bool(self.dspark_programs)
            and self.dspark_host_resources is not None
            and len(self.dspark_host_resources.decode_slots) >= 2
            and "decode" in self.dspark_programs
            and self.supports_device_dspark_state
        )

    @property
    def supports_async_dspark_reclaim(self) -> bool:
        return self.supports_async_dspark_prepare and callable(getattr(self.worker, "submit", None))

    def _build_dspark_target_model(self, resources, *, slot_buffers=None):
        from .dspark_resources import _TARGET_DYNAMIC_KEYS

        arguments = DecodeForwardSegment.bind_arguments(
            self._weight_param_names, self.weights, self.cache, self.decode_host, self.engram,
            rope=getattr(self, "rope", None),
        )
        target = {name: value for name, value in arguments.items()
                  if name not in _TARGET_DYNAMIC_KEYS}
        target["embedding_weight"] = self.dspark_embedding.tensor
        target.update(final_norm_weight=self.final.norm_weight, lm_head_weight=self.final.head_weight)
        workspace = slot_buffers.workspace if slot_buffers is not None else resources.decode_workspace
        tables = slot_buffers.cache_tables if slot_buffers is not None else resources.cache_tables
        for name in ("attention_num_tokens", "moe_num_tokens", "state_block_table"):
            target[name] = workspace[name]
        target["c2a_index_block_table"] = tables["target_c2a"]
        target["c1a_index_block_table"] = tables["target_c1a"]
        if self.engram_host is not None:
            if self.dspark_engram_tables is None:
                raise MissingCompositeInterface(
                    "V4.1 DSpark Engram lookup tables were not initialized"
                )
            target.update(self.dspark_engram_tables)
        return target

    def _resolve_dspark_state(self, request_id):
        """Resolve the stable scheduler slot before/after bootstrap."""
        if self.ledger is None or request_id not in self.ledger.owners:
            raise MissingCompositeInterface(
                f"V4.1 DSpark request {request_id!r} has no scheduler state"
            )
        owner = self.ledger.owners[request_id]
        return owner.slot, owner.generation

    @staticmethod
    def _host_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        return torch.as_tensor(value)

    def _get_or_init_dspark_table_cache(self, tables, dp_size: int):
        """Return per-buffer-slot numpy views and incremental staged-row shadow state."""
        cache = getattr(self, "_dspark_table_stage_cache", None)
        if cache is None:
            cache = {}
            self._dspark_table_stage_cache = cache
        win_t = tables["target_window"]
        c1a_t = tables["target_c1a"]
        c2a_t = tables["target_c2a"]
        draft_t = tables["draft"]
        cache_id = id(tables)
        ptrs = (
            win_t.data_ptr(), c1a_t.data_ptr(), c2a_t.data_ptr(), draft_t.data_ptr(),
            win_t.shape, c1a_t.shape, c2a_t.shape, draft_t.shape, dp_size,
        )
        entry = cache.get(cache_id)
        if entry is not None and entry["ptrs"] == ptrs:
            return entry
        for value in tables.values():
            value.fill_(-1)
        pages_per_slot = draft_t.shape[-1]
        max_batch = win_t.shape[1]
        draft_rows = tuple(
            np.arange(slot * pages_per_slot, (slot + 1) * pages_per_slot, dtype=np.int32)
            for slot in range(max_batch)
        )
        entry = {
            "ptrs": ptrs,
            "np_window": win_t.numpy(),
            "np_c1a": c1a_t.numpy(),
            "np_c2a": c2a_t.numpy(),
            "np_draft": draft_t.numpy(),
            "draft_rows": draft_rows,
            "win_cap": win_t.shape[-1],
            "c1a_cap": c1a_t.shape[-1],
            "c2a_cap": c2a_t.shape[-1],
            "window_state": [[() for _ in range(max_batch)] for _ in range(dp_size)],
            "c1a_state": [[() for _ in range(max_batch)] for _ in range(dp_size)],
            "c2a_state": [[() for _ in range(max_batch)] for _ in range(dp_size)],
            "draft_state": [[-1] * max_batch for _ in range(dp_size)],
            "active_counts": [0] * dp_size,
        }
        cache[cache_id] = entry
        return entry

    def _stage_dspark_tables(
        self, resources, batch, request_ranks, request_rows, *, slot_buffers=None, owner_slots=None,
    ):
        tables = slot_buffers.cache_tables if slot_buffers is not None else resources.cache_tables
        dp_size = resources.layout.dp_size
        if not getattr(batch, "block_ids_by_group", None):
            # Preserve exact error semantics; invalidate cache since caller may retry.
            for value in tables.values():
                value.fill_(-1)
            cache = getattr(self, "_dspark_table_stage_cache", None)
            if cache is not None:
                cache.pop(id(tables), None)
            raise MissingCompositeInterface(
                "V4.1 DSpark requires scheduler block_ids_by_group for all cache families"
            )
        entry = self._get_or_init_dspark_table_cache(tables, dp_size)
        np_window = entry["np_window"]
        np_c1a = entry["np_c1a"]
        np_c2a = entry["np_c2a"]
        np_draft = entry["np_draft"]
        draft_rows = entry["draft_rows"]
        win_cap = entry["win_cap"]
        c1a_cap = entry["c1a_cap"]
        c2a_cap = entry["c2a_cap"]
        window_state = entry["window_state"]
        c1a_state = entry["c1a_state"]
        c2a_state = entry["c2a_state"]
        draft_state = entry["draft_state"]
        prev_active = entry["active_counts"]
        families = self.cache.plan.family_groups
        window_name, c2a_name, c1a_name = families.window, families.c2a, families.c1a
        new_active = [0] * dp_size
        max_batch = getattr(resources.layout, "max_batch_per_dp", DSPARK_MAX_BATCH_PER_DP)
        try:
            for index, (rank, row) in enumerate(zip(request_ranks, request_rows, strict=True)):
                if not 0 <= rank < dp_size or not 0 <= row < max_batch:
                    raise ValueError("DSpark batch row exceeds the selected DP topology")
                if row + 1 > new_active[rank]:
                    new_active[rank] = row + 1
                groups = batch.block_ids_by_group[index]

                # Window pages (sliding ring, <= 3 pages)
                raw_win = groups.get(window_name, ())
                win_pages = raw_win if type(raw_win) is tuple else tuple(raw_win)
                win_n = len(win_pages)
                if not win_n:
                    raise MissingCompositeInterface(f"DSpark request is missing {window_name} pages")
                if win_n > win_cap:
                    raise ValueError(f"DSpark {window_name} page table exceeds its ABI capacity")
                prev_win = window_state[rank][row]
                if win_pages != prev_win:
                    np_window[rank, row, :win_n] = win_pages
                    if win_n < len(prev_win):
                        np_window[rank, row, win_n:len(prev_win)] = -1
                    window_state[rank][row] = win_pages

                # C1A full-history pages (append-only for live requests)
                raw_c1a = groups.get(c1a_name, ())
                c1a_pages = raw_c1a if type(raw_c1a) is tuple else tuple(raw_c1a)
                c1a_n = len(c1a_pages)
                if not c1a_n:
                    raise MissingCompositeInterface(f"DSpark request is missing {c1a_name} pages")
                if c1a_n > c1a_cap:
                    raise ValueError(f"DSpark {c1a_name} page table exceeds its ABI capacity")
                prev_c1a = c1a_state[rank][row]
                prev_c1a_n = len(prev_c1a)
                if c1a_n == prev_c1a_n and (c1a_pages is prev_c1a or c1a_pages == prev_c1a):
                    pass
                elif c1a_n > prev_c1a_n and prev_c1a_n > 0 and c1a_pages[:prev_c1a_n] == prev_c1a:
                    np_c1a[rank, row, prev_c1a_n:c1a_n] = c1a_pages[prev_c1a_n:]
                    c1a_state[rank][row] = c1a_pages
                else:
                    np_c1a[rank, row, :c1a_n] = c1a_pages
                    if c1a_n < prev_c1a_n:
                        np_c1a[rank, row, c1a_n:prev_c1a_n] = -1
                    c1a_state[rank][row] = c1a_pages

                # C2A full-history pages (append-only for live requests)
                raw_c2a = groups.get(c2a_name, ())
                c2a_pages = raw_c2a if type(raw_c2a) is tuple else tuple(raw_c2a)
                c2a_n = len(c2a_pages)
                if not c2a_n:
                    raise MissingCompositeInterface(f"DSpark request is missing {c2a_name} pages")
                if c2a_n > c2a_cap:
                    raise ValueError("DSpark C2A page table exceeds its ABI capacity")
                prev_c2a = c2a_state[rank][row]
                prev_c2a_n = len(prev_c2a)
                if c2a_n == prev_c2a_n and (c2a_pages is prev_c2a or c2a_pages == prev_c2a):
                    pass
                elif c2a_n > prev_c2a_n and prev_c2a_n > 0 and c2a_pages[:prev_c2a_n] == prev_c2a:
                    np_c2a[rank, row, prev_c2a_n:c2a_n] = c2a_pages[prev_c2a_n:]
                    c2a_state[rank][row] = c2a_pages
                else:
                    np_c2a[rank, row, :c2a_n] = c2a_pages
                    if c2a_n < prev_c2a_n:
                        np_c2a[rank, row, c2a_n:prev_c2a_n] = -1
                    c2a_state[rank][row] = c2a_pages

                # Draft table follows the stable state slot, even when batch row shifts.
                if owner_slots is not None:
                    slot = owner_slots[batch.request_ids[index]]
                else:
                    slot, _generation = self._resolve_dspark_state(batch.request_ids[index])
                if not 0 <= slot < max_batch:
                    raise ValueError("DSpark draft cache slot exceeds its capacity")
                if draft_state[rank][row] != slot:
                    np_draft[rank, :, row] = draft_rows[slot]
                    draft_state[rank][row] = slot

            # Clear any previously active rows that vacated on this rank.
            for rank in range(dp_size):
                old_count = prev_active[rank]
                cur_count = new_active[rank]
                if cur_count < old_count:
                    for row in range(cur_count, old_count):
                        pw = window_state[rank][row]
                        if pw:
                            np_window[rank, row, :len(pw)] = -1
                            window_state[rank][row] = ()
                        pc1 = c1a_state[rank][row]
                        if pc1:
                            np_c1a[rank, row, :len(pc1)] = -1
                            c1a_state[rank][row] = ()
                        pc2 = c2a_state[rank][row]
                        if pc2:
                            np_c2a[rank, row, :len(pc2)] = -1
                            c2a_state[rank][row] = ()
                        if draft_state[rank][row] != -1:
                            np_draft[rank, :, row] = -1
                            draft_state[rank][row] = -1
                prev_active[rank] = cur_count
        except BaseException:
            # Invalidate shadow state on partial error so the next call resets cleanly.
            self._dspark_table_stage_cache.pop(id(tables), None)
            raise

    def _stage_dspark_decode(
        self, resources, batch, *, buffer_slot: int = 0, async_mode: bool = False,
        owner_states=None, max_seq_len: int | None = None,
    ):
        draft_tokens = resources.layout.draft_tokens
        rows_per_request = draft_tokens + 1
        with profile_span('v41.V41ResidentResources._stage_dspark_decode', cat='v41.host', level='verbose'):
            request_ids = tuple(batch.request_ids)
            partitions = tuple(int(value) for value in batch.cache_partitions)
            if len(partitions) != len(request_ids):
                raise ValueError("DSpark decode partitions must match request order")
            rows_by_rank = {}
            request_rows = []
            for rank in partitions:
                row = rows_by_rank.get(rank, 0)
                rows_by_rank[rank] = row + 1
                request_rows.append(row)
            slot_buffers = resources.decode_slot(buffer_slot)
            slot_buffers.init_slot_mask.zero_()
            workspace = slot_buffers.workspace
            device_state = self.supports_device_dspark_state
            zero_names = (
                "active_widths", "accepted_ids", "accepted_counts", "last_sampled",
                "attention_num_tokens", "moe_num_tokens",
                "sampling_seeds",
            )
            if not device_state:
                zero_names = (*zero_names, "sampling_positions")
            for name in zero_names:
                workspace[name].zero_()
            sampling_params = batch.sampling_params
            if sampling_params and len(sampling_params) != len(request_ids):
                raise ValueError("DSpark decode sampling parameters must match request order")
            workspace["sampling_temperatures"].fill_(SAMPLING_EPS)
            workspace["sampling_top_ps"].fill_(1.0)
            workspace["state_block_table"].fill_(-1)
            if not device_state:
                workspace["engram_history"].fill_(-1)
            slot_buffers.slot_ids.fill_(-1)
            slot_buffers.generations.zero_()
            np_slot_ids = slot_buffers.slot_ids.numpy()
            np_generations = slot_buffers.generations.numpy()
            np_state_bt = workspace["state_block_table"].numpy()
            np_attn_tok = workspace["attention_num_tokens"].numpy()
            np_moe_tok = workspace["moe_num_tokens"].numpy()
            np_temps = workspace["sampling_temperatures"].numpy() if sampling_params else None
            np_top_ps = workspace["sampling_top_ps"].numpy() if sampling_params else None
            np_seeds = workspace["sampling_seeds"].numpy() if sampling_params else None
            tokens = self._host_tensor(batch.token_ids).reshape(-1).tolist()
            # DecodeBatch.seq_lens includes the sampled anchor token, as in
            # decode_requests; the anchor sits at seq_len - 1.
            positions = [int(end) - 1 for end in self._host_tensor(batch.seq_lens).reshape(-1).tolist()]
            if len(tokens) != len(request_ids) or len(positions) != len(request_ids):
                raise ValueError("DSpark decode token and position rows must match requests")
            dp_size = resources.layout.dp_size
            if owner_states is None:
                ledger = self.ledger
                seq_limit = ledger.max_seq_len if max_seq_len is None else max_seq_len
                owners = ledger.owners
                owner_slots = None
            else:
                seq_limit = self.ledger.max_seq_len if max_seq_len is None else max_seq_len
                owners = None
                owner_slots = {rid: state[0] for rid, state in owner_states.items()}
            max_batch = getattr(resources.layout, "max_batch_per_dp", DSPARK_MAX_BATCH_PER_DP)
            for index, (request_id, rank, row) in enumerate(
                    zip(request_ids, partitions, request_rows, strict=True)):
                if not 0 <= rank < dp_size or row >= max_batch:
                    raise ValueError("DSpark batch row exceeds the selected DP topology")
                if owner_states is not None:
                    slot, generation, state_length, state_anchor = owner_states[request_id]
                else:
                    request_state = owners[request_id]
                    slot = request_state.slot
                    generation = request_state.generation
                    state_length = request_state.length
                    state_anchor = request_state.anchor_token
                pos = positions[index]
                if async_mode:
                    if not 0 <= pos < seq_limit:
                        raise ValueError("DSpark active target rows exceed the request position limit")
                    sampling_width = rows_per_request
                else:
                    if pos != state_length:
                        raise ValueError("DSpark scheduler position disagrees with the committed anchor")
                    if state_anchor is not None and int(tokens[index]) != state_anchor:
                        raise ValueError("DSpark scheduler token disagrees with the committed anchor")
                    width = 1 + (draft_tokens if state_length + draft_tokens < seq_limit else 0)
                    if not 0 <= pos < pos + width <= seq_limit:
                        raise ValueError("DSpark active target rows exceed the request position limit")
                    sampling_width = width
                np_slot_ids[rank, row] = slot
                np_generations[rank, row] = generation
                if sampling_params:
                    params = sampling_params[index]
                    if params.temperature >= SAMPLING_EPS:
                        np_temps[rank, row] = params.temperature
                        np_top_ps[rank, row] = params.top_p
                        np_seeds[rank, row] = _encode_sampling_seed(request_id, params.seed)
                    if not device_state:
                        start = row * rows_per_request
                        workspace["sampling_positions"][rank, start:start + sampling_width] = torch.arange(
                            pos + 1, pos + 1 + sampling_width,
                            dtype=torch.int32,
                        )
                np_state_bt[rank, row, 0] = slot
                tok_count = (row + 1) * rows_per_request
                np_attn_tok[rank] = tok_count
                np_moe_tok[rank] = tok_count
                if not device_state and self.engram_host is not None:
                    if owner_states is not None:
                        raise RuntimeError(
                            "lockless DSpark staging with owner_states requires device_state=True"
                        )
                    history = self.engram_host.host.engram_history_row(request_id, pos)
                    workspace["engram_history"][rank, row] = torch.tensor(history, dtype=torch.int32)
            # pypto-lib#2362 stabilizes DSpark decode Calendar topology across
            # arbitrary active request counts, so decode bucketing defaults off.
            bucket_mode = os.environ.get("PYPTO_V41_DECODE_BUCKETING", "0")
            if rows_by_rank and bucket_mode != "0":
                max_slots = int(slot_buffers.slot_ids.shape[1])
                bucket_reqs = _bucket_dspark_decode_requests(max(rows_by_rank.values()), max_slots)
                bucket_tokens = bucket_reqs * rows_per_request
                if bucket_mode == "all":
                    np_attn_tok[:] = bucket_tokens
                    np_moe_tok[:] = bucket_tokens
                else:
                    for active_rank in rows_by_rank:
                        np_attn_tok[active_rank] = bucket_tokens
                        np_moe_tok[active_rank] = bucket_tokens
            self._stage_dspark_tables(
                resources, batch, partitions, request_rows,
                slot_buffers=slot_buffers, owner_slots=owner_slots,
            )
            return tuple(partitions), tuple(request_rows)

    def initialize_dspark_prefill(
        self, ledger, request_ids, sampled_token_ids, *, defer_device_copy: bool = False,
    ):
        """Initialize proposal-first slot state directly after prefill sampling."""
        with profile_span("v41.V41ResidentResources.initialize_dspark_prefill", cat="v41.host", level="verbose"):
            if not self.dspark_programs:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            position_limit = ledger.max_seq_len
            for request_id, token_id in zip(request_ids, sampled_token_ids, strict=True):
                owner = ledger.owners.get(request_id)
                if owner is None:
                    raise MissingCompositeInterface(
                        f"V4.1 DSpark request {request_id!r} has no scheduler state"
                    )
                if owner.length != owner.prompt_length:
                    raise ValueError(
                        f"DSpark prefill initialization requires a completed prompt for {request_id!r}"
                    )
                rank, slot = owner.partition, owner.slot
                if owner.anchor_token is not None or int(token_id) < 0:
                    raise ValueError("DSpark prefill requires a fresh slot and a nonnegative anchor token")
                generation = owner.generation
                engram_history = (
                    self.engram_host.host.engram_history_row(request_id, owner.prompt_length)
                    if self.engram_host is not None else None
                )
                if self.dspark_buffers is not None:
                    self.dspark_buffers.initialize_slot(
                        rank, slot, generation=generation,
                        prompt_length=owner.prompt_length,
                        anchor_token=int(token_id),
                        position_limit=position_limit,
                        engram_history=engram_history,
                        defer_device_copy=defer_device_copy,
                    )
                else:
                    self.dspark_host_resources.state.initialize_slot(
                        rank, slot, generation=generation,
                        prompt_length=owner.prompt_length,
                        anchor_token=int(token_id),
                        position_limit=position_limit,
                        engram_history=engram_history,
                    )
                owner.anchor_token = int(token_id)

    def _dspark_payload(self, *, model, batch, phase, resources, **extra):
        from .dspark_resources import _DRAFT_MODEL_KEYS, _MARKOV_MODEL_KEYS

        if phase != "decode":
            raise ValueError("DSpark proposal-first payload builder only supports 'decode'")
        if resources is not self.dspark_host_resources:
            raise ValueError("DSpark payload resources do not belong to this resident worker")
        if self.dspark_weights is None or self.dspark_embedding is None or self.dspark_cache is None:
            raise MissingCompositeInterface("resident DSpark weights/cache are not initialized")
        draft = {name: self.dspark_weights.full(name) for name in _DRAFT_MODEL_KEYS
                  if name in self.dspark_weights.tensors}
        draft["embedding_weight"] = self.dspark_embedding.tensor
        draft["window_cache"] = self.dspark_cache.window_cache
        heads = self.dspark_weights
        markov = {name: heads.full(name) for name in _MARKOV_MODEL_KEYS
                  if name in heads.tensors}
        markov["lm_head_weight"] = self.final.head_weight
        slot_buffers = resources.decode_slot(0)
        ranks, rows = self._stage_dspark_decode(resources, batch, buffer_slot=0)
        workspace = slot_buffers.workspace
        target = self._build_dspark_target_model(resources, slot_buffers=slot_buffers)
        outputs = {name: workspace[name] for name in (
            "accepted_counts", "accepted_ids", "last_sampled", "active_widths")}
        outputs["request_rows"] = rows
        state = replace(
            resources.state,
            slot_ids=slot_buffers.slot_ids,
            generations=slot_buffers.generations,
        )
        return DSparkLoweredInputs(
            state=state, workspace=workspace, target_model=target,
            draft_model=draft, markov_model=markov,
            cache_tables=slot_buffers.cache_tables, rope_tables=resources.rope_tables,
            outputs=outputs, request_ranks=ranks,
        )

    def _activate_prefill(self):
        with profile_span('v41.V41ResidentResources._activate_prefill', cat='v41.host', level='verbose'):
            if self._prefill_fwd is not None:
                return
            program, names, run_config, topology = self._prefill_binding
            if program is None:
                raise RuntimeError("full prefill was not registered")
            emb_weight = (
                self.dspark_embedding.tensor
                if getattr(self, "dspark_embedding", None) is not None
                else None
            )
            self._prefill_fwd = PrefillForwardSegment(
                self.worker, program, names, run_config, topology,
                self.weights, self.prefill_host, self.cache, self.final, self.engram,
                dspark_weights=self.dspark_weights, dspark_cache=self.dspark_cache,
                embedding_weight=emb_weight, rope=getattr(self, "rope", None))

    def _activate_decode(self):
        with profile_span('v41.V41ResidentResources._activate_decode', cat='v41.host', level='verbose'):
            if self._decode_fwd is not None:
                return
            if self._decode_binding is None:
                raise RuntimeError("full decode was not registered")
            program, names, run_config, counts_are_tensor = self._decode_binding
            self._decode_fwd = DecodeForwardSegment(
                self.worker, program, names, run_config, self.decode_host.topology,
                counts_are_tensor, self.weights, self.cache, self.decode_host, self.final, self.engram,
                rope=getattr(self, "rope", None))

    def prefill_host_slot(self, buffer_slot: int = 0):
        hosts = getattr(self, "prefill_hosts", None)
        if not hosts:
            if buffer_slot != 0:
                raise IndexError(f"prefill buffer_slot {buffer_slot} out of range")
            return self.prefill_host
        return hosts[buffer_slot]

    @property
    def supports_device_prefill_embedding(self) -> bool:
        return (
            self._prefill_fwd is not None
            and bool(getattr(self._prefill_fwd, "_uses_device_embedding", False))
        )

    def begin_step(
        self, embeddings, step, *, prefill_slot: int = 0, pre_staged: bool = False,
        allow_pipelined_prefill: bool = False,
        engram_commits=None,
        skip_draft_slot_clear: bool = False,
    ):
        with profile_span('v41.V41ResidentResources.begin_step', cat='v41.host', level='verbose'):
            active_prefills = getattr(self, "_active_prefill_steps", None)
            if active_prefills is None:
                active_prefills = {}
                self._active_prefill_steps = active_prefills
            if allow_pipelined_prefill:
                if (self.closed or self._step is not None
                        or step.phase != "prefill" or prefill_slot in active_prefills):
                    raise RuntimeError("V4.1 worker is closed or prefill slot is already active")
                if (
                    active_prefills
                    and not skip_draft_slot_clear
                    and any(request.starts_prefill for request in step.requests)
                ):
                    raise ValueError("cannot pipeline an initial prefill chunk")
            elif self.closed or self._step is not None or active_prefills:
                raise RuntimeError("V4.1 worker is closed or a step is already active")
            if step.phase == "prefill" and self._prefill_binding[0] is not None:
                self._activate_prefill()
            elif step.phase == "decode":
                self._activate_decode()
            dispatch_step = step
            if step.phase == "decode":
                dispatch_step, embeddings, padding_partitions = pad_single_decode(
                    step, embeddings, self.cache.plan)
                for partition in padding_partitions:
                    self.cache.reset_padding(partition)
            host = self.prefill_host_slot(prefill_slot) if step.phase == "prefill" else self.decode_host
            if step.phase == "prefill":
                if pre_staged:
                    if self.engram_host is not None:
                        if engram_commits is not None:
                            self.engram_host.commit_staged_ids(engram_commits)
                        else:
                            self.engram_host.stage_ids(
                                host.fields["engram_ids"], dispatch_step, host.topology,
                            )
                    counts = host._last_group_counts
                else:
                    if self.supports_device_prefill_embedding:
                        if embeddings is not None:
                            raise ValueError(
                                "explicit input_embeddings is unsupported when prefill_fwd "
                                "uses device embedding_weight"
                            )
                        counts = host.stage_full(dispatch_step, None, self.engram_host)
                    else:
                        counts = host.stage_full(dispatch_step, embeddings, self.engram_host)
                state = None
                if allow_pipelined_prefill:
                    if self._draft_slot_reset is not None and not skip_draft_slot_clear:
                        try:
                            for request in step.requests:
                                if request.starts_prefill:
                                    self.dspark_cache.clear_slot(
                                        request.partition, request.state_slot, self._draft_slot_reset,
                                    )
                        except Exception as exc:
                            if not isinstance(exc, ExecutorFatalError):
                                raise ExecutorFatalError(f"V4.1 draft slot clear failed: {exc}") from exc
                            raise
                    slot_sampled = host.fields.get("full_sampled_ids")
                    if slot_sampled is not None:
                        slot_sampled.fill_(-1)
                    active_prefills[prefill_slot] = step
                    active_locs = getattr(self, "_active_prefill_output_locations", None)
                    if active_locs is None:
                        active_locs = {}
                        self._active_prefill_output_locations = active_locs
                    active_sampling = getattr(self, "_active_prefill_sampling_inputs", None)
                    if active_sampling is None:
                        active_sampling = {}
                        self._active_prefill_sampling_inputs = active_sampling
                    if step.sampling_params:
                        if self._prefill_fwd is None or not all(
                            name in self._prefill_fwd.arguments for name in _SAMPLING_INPUTS
                        ):
                            raise MissingCompositeInterface(
                                "V4.1 pipelined terminal prefill requires lib sampling inputs"
                            )
                        logit_rows_cap = getattr(
                            host, "_full_logit_rows_cap",
                            slot_sampled.shape[1] if slot_sampled is not None else 16,
                        )
                        per_rank = [0] * host.topology.world
                        locations = []
                        for request in step.requests:
                            rank = request.partition
                            slot_idx = per_rank[rank]
                            if slot_idx >= logit_rows_cap:
                                raise ValueError(
                                    f"full prefill supports at most {logit_rows_cap} output requests per rank"
                                )
                            per_rank[rank] = slot_idx + 1
                            locations.append((rank, slot_idx))
                        active_locs[prefill_slot] = tuple(locations)
                        active_sampling[prefill_slot] = self._stage_slot_output_sampling(
                            host, step, locations,
                        )
                    else:
                        active_locs.pop(prefill_slot, None)
                        active_sampling.pop(prefill_slot, None)
                    return state
                if self._draft_slot_reset is not None:
                    try:
                        for request in step.requests:
                            if request.starts_prefill:
                                self.dspark_cache.clear_slot(
                                    request.partition, request.state_slot, self._draft_slot_reset,
                                )
                    except Exception as exc:
                        if not isinstance(exc, ExecutorFatalError):
                            raise ExecutorFatalError(f"V4.1 draft slot clear failed: {exc}") from exc
                        raise
                ends = [0] * host.topology.dp
                last_rows = []
                for request in step.requests:
                    ends[request.partition] += len(request.token_ids)
                    slab, row = divmod(ends[request.partition] - 1, host.topology.local_capacity)
                    last_rows.append((request.partition * host.topology.tp + slab, row))
            else:
                counts = host.stage(dispatch_step, self.engram_host)
                state, inputs = self.decode_input.stage(embeddings, dispatch_step)
                last_rows = inputs.request_last_rows[:len(step.requests)]
            self._output_rows = prepare_final_output_rows(
                last_rows, self.final.host.logit_row_indices, local_capacity=host.topology.local_capacity,
            )
            self.final.host.sampled_ids.fill_(-1)
            self._step = step
            self._group_counts = counts
            self._active_prefill_slot = prefill_slot if step.phase == "prefill" else 0
            return state

    def run_prefill_fwd(self, step):
        if (self.closed or step is not self._step or step.phase != "prefill"
                or self._prefill_fwd is None):
            raise ValueError("full prefill requires the active prefill step")
        sampling_inputs = None
        logits_buffer = None
        if step.sampling_params:
            if not all(name in self._prefill_fwd.arguments for name in _SAMPLING_INPUTS):
                raise MissingCompositeInterface("V4.1 prefill requires the lib sampling inputs")
            sampling_inputs = self._stage_output_sampling(step)
            logits_buffer = getattr(self.final, "device_logits", None)
        if logits_buffer is None:
            self.final.host.logits.zero_()
        slot = getattr(self, "_active_prefill_slot", 0)
        slot_meta = self.prefill_host_slot(slot)
        state = self._prefill_fwd.run(
            metadata=slot_meta, sampling_inputs=sampling_inputs, logits=logits_buffer,
        )
        self._record_first_dispatch("prefill")
        return state

    def submit_prefill_fwd(self, step, *, buffer_slot: int = 0):
        """Submit one pre-staged full-graph prefill run asynchronously."""
        active_prefills = getattr(self, "_active_prefill_steps", {})
        pipelined = active_prefills.get(buffer_slot) is step
        if (self.closed or (step is not self._step and not pipelined) or step.phase != "prefill"
                or self._prefill_fwd is None):
            raise ValueError("full prefill submit requires an active prefill step")
        slot_meta = self.prefill_host_slot(buffer_slot)
        logits_buffer = getattr(self.final, "device_logits", None)
        if logits_buffer is None:
            self.final.host.logits.zero_()
        sampled_ids = slot_meta.fields.get("full_sampled_ids") if pipelined else None
        active_sampling = getattr(self, "_active_prefill_sampling_inputs", None)
        sampling_inputs = (
            active_sampling.get(buffer_slot)
            if pipelined and active_sampling is not None
            else None
        )
        submit_kwargs = {
            "metadata": slot_meta,
            "sampling_inputs": sampling_inputs,
            "logits": logits_buffer,
        }
        if sampled_ids is not None:
            submit_kwargs["sampled_ids"] = sampled_ids
        handle = self._prefill_fwd.submit(**submit_kwargs)
        try:
            self._record_first_dispatch("prefill")
        except Exception:
            _LOG.debug("Ignoring first-dispatch log error after prefill submit", exc_info=True)
        return handle

    def finish_pipelined_prefill(self, step, *, buffer_slot: int = 0) -> PrefillResult:
        """Read per-slot sampled token IDs for an async prefill after handle completion."""
        if not step.sampling_params:
            return PrefillResult(last_hidden=None, logits=torch.empty((0, 0), dtype=torch.float32))
        active_locs = getattr(self, "_active_prefill_output_locations", None) or {}
        locations = active_locs.get(buffer_slot)
        if locations is None:
            raise ValueError("pipelined terminal prefill is missing output slot locations")
        slot_meta = self.prefill_host_slot(buffer_slot)
        slot_sampled = slot_meta.fields.get("full_sampled_ids")
        if slot_sampled is None:
            raise ValueError("pipelined terminal prefill requires per-slot full_sampled_ids")
        sampled = torch.stack([slot_sampled[rank, row, 0] for rank, row in locations])
        vocab_size = self.final.host.logits.shape[-1]
        active = sampled[torch.tensor(step.terminal_prefill)]
        if bool(((active < 0) | (active >= vocab_size)).any()):
            raise ValueError("V4.1 prefill returned an invalid sampled token")
        return PrefillResult(last_hidden=None, logits=None, sampled_token_ids=sampled)

    def clear_active_step(self, *, prefill_slot: int | None = None):
        active_prefills = getattr(self, "_active_prefill_steps", None)
        active_locs = getattr(self, "_active_prefill_output_locations", None)
        active_sampling = getattr(self, "_active_prefill_sampling_inputs", None)
        if prefill_slot is not None:
            if active_prefills is not None:
                active_prefills.pop(prefill_slot, None)
            if active_locs is not None:
                active_locs.pop(prefill_slot, None)
            if active_sampling is not None:
                active_sampling.pop(prefill_slot, None)
            if self._step is not None and getattr(self, "_active_prefill_slot", 0) == prefill_slot:
                self._step = self._group_counts = self._output_rows = None
            return
        self._step = self._group_counts = self._output_rows = None
        if active_prefills is not None:
            active_prefills.clear()
        if active_locs is not None:
            active_locs.clear()
        if active_sampling is not None:
            active_sampling.clear()

    def _record_first_dispatch(self, phase):
        if phase not in self._first_dispatches:
            _log_host_memory(f"first {phase}")
            self._first_dispatches.add(phase)

    def _stage_output_sampling(self, step):
        """Stage controls at the LM-head output slots in absolute token positions."""
        vocab_size = self.final.host.logits.shape[-1]
        inputs = {name: getattr(self.final.host, name) for name in _SAMPLING_INPUTS}
        inputs["sampling_temperatures"].fill_(SAMPLING_EPS)
        inputs["sampling_top_ks"].fill_(-1)
        inputs["sampling_top_ps"].fill_(1.0)
        inputs["sampling_seeds"].zero_()
        inputs["sampling_positions"].zero_()
        for request, (rank, row) in zip(step.requests, self._output_rows.locations, strict=True):
            params = step.sampling_params.get(request.request_id)
            if params is not None:
                _stage_sampling(inputs, rank, slice(row, row + 1), request.request_id, params,
                                position=request.end, width=1, vocab_size=vocab_size)
        worker = getattr(self, "worker", None)
        if hasattr(worker, "copy_to"):
            staged = {}
            for name, host_tensor in inputs.items():
                device_tensor = getattr(self.final, name, None)
                if hasattr(device_tensor, "shards"):
                    _copy_stacked_host_to_device(worker, host_tensor, device_tensor)
                    staged[name] = device_tensor
                else:
                    staged[name] = host_tensor
            return staged
        return inputs

    def _stage_slot_output_sampling(self, host, step, locations):
        """Stage sampling controls into pre-fork per-slot buffers for async terminal prefill."""
        vocab_size = self.final.host.logits.shape[-1]
        inputs = {name: host.fields["full_" + name] for name in _SAMPLING_INPUTS}
        inputs["sampling_temperatures"].fill_(SAMPLING_EPS)
        inputs["sampling_top_ks"].fill_(-1)
        inputs["sampling_top_ps"].fill_(1.0)
        inputs["sampling_seeds"].zero_()
        inputs["sampling_positions"].zero_()
        for request, (rank, row) in zip(step.requests, locations, strict=True):
            params = step.sampling_params.get(request.request_id)
            if params is not None:
                _stage_sampling(inputs, rank, slice(row, row + 1), request.request_id, params,
                                position=request.end, width=1, vocab_size=vocab_size)
        return inputs

    def bind_decode_fwd(self, program, param_names, run_config, counts_are_tensor):
        if (self.closed or self._decode_binding is not None or self._step is not None
                or self.decode_host is None):
            raise RuntimeError("full decode requires an idle worker and decode metadata")
        self._decode_binding = (program, tuple(param_names), run_config, counts_are_tensor)
        if self._prefill_binding[0] is None:
            self._activate_decode()
        return self._decode_fwd

    def _validate_resident_decode_contract(self):
        """Validate resident scratch names against the current serving ABI."""
        if not self.dspark_programs or self.dspark_host_resources is None:
            return
        from .dspark_runtime import _DECODE_WORKSPACE_KEYS

        layout = self.dspark_host_resources.layout
        missing_layout = _DSPARK_RESIDENT_DECODE_SCRATCH - set(layout.decode_shapes)
        missing_runtime = _DSPARK_RESIDENT_DECODE_SCRATCH - set(_DECODE_WORKSPACE_KEYS)
        if missing_layout or missing_runtime:
            raise MissingCompositeInterface(
                "V4.1 resident decode scratch is outside the current workspace ABI: "
                f"layout={sorted(missing_layout)} runtime={sorted(missing_runtime)}"
            )
        missing_params = (_DSPARK_RESIDENT_DECODE_SCRATCH
                          - set(self.dspark_param_names.get("decode", ())))
        if missing_params:
            raise MissingCompositeInterface(
                "V4.1 decode program does not expose resident scratch parameters: "
                + ", ".join(sorted(missing_params))
            )
        for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
            value = self.dspark_host_resources.decode_workspace.get(name)
            expected = (tuple(layout.decode_shapes[name]), layout.decode_dtypes[name])
            actual = None if value is None else (tuple(value.shape), value.dtype)
            if actual != expected:
                raise MissingCompositeInterface(
                    f"V4.1 resident decode scratch {name!r} has invalid layout: "
                    f"expected={expected}, actual={actual}"
                )

    def run_decode_fwd(self, state, step):
        if (self.closed or step is not self._step or step.phase != "decode"
                or self._decode_fwd is None):
            raise ValueError("full decode requires the active decode step")
        state = self._decode_fwd.run(state, group_counts=self._group_counts)
        self._record_first_dispatch("decode")
        head_arguments = dict(self._decode_head_arguments, x_hc=state.residual, pre_mix=state.pre_mix)
        if step.sampling_params:
            head_arguments.update(self._stage_output_sampling(step), logits=self.final.device_logits)
        if self._decode_head_program is None:
            raise MissingCompositeInterface("V4.1 generation head program was not compiled")
        if head_arguments["logits"] is self.final.host.logits:
            self.final.host.logits.zero_()
        head_arguments = _bind_program_array_args(
            self.worker, self._decode_head_program, self._decode_head_param_names, head_arguments,
        )
        self.worker.run(
            self._decode_head_program.compiled,
            *(head_arguments[name] for name in self._decode_head_param_names),
            config=self.run_config,
        )
        return state

    def dispatch_dspark(self, stage, arguments):
        """Dispatch one compiled DSpark composite with an exact ABI check.

        The request scheduler supplies the resident tensors and state for a
        stage.  Keeping this narrow boundary lets the lib's
        ``decode_fwd_dspark`` orchestrator remain the owner of stage ordering;
        serving does not rebuild the drafter or Markov graph from small ops.
        """
        with profile_span('v41.V41ResidentResources.dispatch_dspark', cat='v41.host', level='verbose'):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            try:
                program = self.dspark_programs[stage]
                param_names = self.dspark_param_names[stage]
            except KeyError as exc:
                raise MissingCompositeInterface(f"DSpark stage is not compiled: {stage}") from exc
            supplied = set(arguments)
            required = set(param_names)
            if supplied != required:
                raise ValueError(
                    f"DSpark stage {stage} ABI mismatch: "
                    f"missing={sorted(required - supplied)} extra={sorted(supplied - required)}"
                )
            bound = arguments
            if stage == "decode" and self.dspark_buffers is not None:
                # Keep state, RoPE tables, and decode scratch resident on device.
                # Only the small acceptance/width outputs return to the host.
                bound = dict(arguments)
                bound["state_tokens"] = self.dspark_buffers.state.tokens
                bound["state_meta"] = self.dspark_buffers.state.meta
                bound["mtp_token_ids_pool"] = self.dspark_buffers.state.mtp_token_ids_pool
                bound["mtp_confidence_pool"] = self.dspark_buffers.state.mtp_confidence_pool
                bound["mtp_logprobs_index_pool"] = self.dspark_buffers.state.mtp_logprobs_index_pool
                bound["mtp_logprobs_pool"] = self.dspark_buffers.state.mtp_logprobs_pool
                bound["draft_rope_table"] = self.dspark_buffers.rope_tables["draft_rope_table"]
                for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                    bound[name] = self.dspark_buffers.decode_workspace[name]
            dispatch_cfg = getattr(self, "_decode_run_config", self.run_config) if stage == "decode" else self.run_config
            if _needs_outer_calendar_hash(dispatch_cfg):
                bound_tuple = tuple(bound[name] for name in param_names)
                param_idx = {name: i for i, name in enumerate(param_names)
                             if name in ("attention_num_tokens", "moe_num_tokens", *_DECODE_DYNAMIC_SHAPE_KEYS)}
                dispatch_cfg = _with_outer_calendar_hash(
                    dispatch_cfg, _compute_dspark_decode_outer_calendar_hash(bound_tuple, param_idx),
                )
            bound = _bind_program_array_args(self.worker, program, param_names, bound)
            with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
                self.worker.run(program.compiled,
                                *(bound[name] for name in param_names), config=dispatch_cfg)

    def _dspark_decode_cache_key(self):
        return (
            id(self.dspark_host_resources),
            id(self.dspark_buffers),
            id(self.dspark_weights),
            id(self.dspark_embedding),
            id(self.dspark_cache),
            id(getattr(self, "rope", None)),
            id(self.dspark_programs.get("decode")),
        )

    def _get_or_build_dspark_decode_args(self, buffer_slot: int) -> tuple[object, ...]:
        """Pre-bind invariant weights, caches, resident state/scratch, and slot buffers."""
        cache_key = self._dspark_decode_cache_key()
        if self._dspark_decode_arg_cache_key != cache_key:
            self._dspark_decode_arg_cache.clear()
            self._dspark_decode_arg_cache_key = cache_key
        cached = self._dspark_decode_arg_cache.get(buffer_slot)
        if cached is not None:
            return cached
        from .dspark_resources import _DRAFT_MODEL_KEYS, _MARKOV_MODEL_KEYS

        if self.dspark_host_resources is None:
            raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
        if self.dspark_weights is None or self.dspark_embedding is None or self.dspark_cache is None:
            raise MissingCompositeInterface("resident DSpark weights/cache are not initialized")
        try:
            param_names = self.dspark_param_names["decode"]
        except KeyError as exc:
            raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
        resources = self.dspark_host_resources
        slot_buffers = resources.decode_slot(buffer_slot)
        target = self._build_dspark_target_model(resources, slot_buffers=slot_buffers)
        draft = {name: self.dspark_weights.full(name) for name in _DRAFT_MODEL_KEYS
                 if name in self.dspark_weights.tensors}
        draft["embedding_weight"] = self.dspark_embedding.tensor
        draft["window_cache"] = self.dspark_cache.window_cache
        markov = {name: self.dspark_weights.full(name) for name in _MARKOV_MODEL_KEYS
                  if name in self.dspark_weights.tensors}
        markov["lm_head_weight"] = self.final.head_weight
        arguments = dict(slot_buffers.workspace)
        arguments.update({name: value for name, value in target.items() if name not in (
            "embedding_weight", "attention_num_tokens", "moe_num_tokens",
        )})
        arguments.update(
            slot_ids=slot_buffers.slot_ids,
            generations=slot_buffers.generations,
            init_slot_mask=slot_buffers.init_slot_mask,
            init_state_tokens=slot_buffers.init_state_tokens,
            init_state_meta=slot_buffers.init_state_meta,
            state_tokens=resources.state.tokens,
            state_meta=resources.state.meta,
            mtp_token_ids_pool=resources.state.mtp_token_ids_pool,
            mtp_confidence_pool=resources.state.mtp_confidence_pool,
            mtp_logprobs_index_pool=resources.state.mtp_logprobs_index_pool,
            mtp_logprobs_pool=resources.state.mtp_logprobs_pool,
            target_embedding_weight=target["embedding_weight"],
            target_window_table=slot_buffers.cache_tables["target_window"],
            target_c2a_table=slot_buffers.cache_tables["target_c2a"],
            target_c1a_table=slot_buffers.cache_tables["target_c1a"],
            c2a_index_block_table=slot_buffers.cache_tables["target_c2a"],
            c1a_index_block_table=slot_buffers.cache_tables["target_c1a"],
            draft_table=slot_buffers.cache_tables["draft"],
            draft_rope_table=resources.rope_tables["draft_rope_table"],
            attention_num_tokens=target["attention_num_tokens"],
            moe_num_tokens=target["moe_num_tokens"],
        )
        arguments.update({"draft_" + name: value for name, value in draft.items()})
        arguments.update({"markov_" + name: value for name, value in markov.items()})
        if self.dspark_buffers is not None:
            arguments["state_tokens"] = self.dspark_buffers.state.tokens
            arguments["state_meta"] = self.dspark_buffers.state.meta
            arguments["mtp_token_ids_pool"] = self.dspark_buffers.state.mtp_token_ids_pool
            arguments["mtp_confidence_pool"] = self.dspark_buffers.state.mtp_confidence_pool
            arguments["mtp_logprobs_index_pool"] = self.dspark_buffers.state.mtp_logprobs_index_pool
            arguments["mtp_logprobs_pool"] = self.dspark_buffers.state.mtp_logprobs_pool
            arguments["draft_rope_table"] = self.dspark_buffers.rope_tables["draft_rope_table"]
            for name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                arguments[name] = self.dspark_buffers.decode_workspace[name]
        missing = [name for name in param_names if name not in arguments]
        if missing:
            raise ValueError(f"DSpark stage decode ABI mismatch: missing={sorted(missing)}")
        arguments = _bind_program_array_args(
            self.worker, self.dspark_programs["decode"], param_names, arguments,
        )
        bound_tuple = tuple(arguments[name] for name in param_names)
        self._dspark_decode_arg_cache[buffer_slot] = bound_tuple
        return bound_tuple

    def prepare_dspark_decode(
        self, *, model, batch, buffer_slot: int = 0, async_mode: bool = True,
        owner_states=None, max_seq_len: int | None = None,
    ):
        """Stage per-step Host metadata into ``buffer_slot`` and return cached L3 args."""
        with profile_span("v41.V41ResidentResources.prepare_dspark_decode", cat="v41.host", level="verbose"):
            if not self.dspark_programs:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            ranks, rows = self._stage_dspark_decode(
                self.dspark_host_resources, batch,
                buffer_slot=buffer_slot, async_mode=async_mode,
                owner_states=owner_states, max_seq_len=max_seq_len,
            )
            bound_args = self._get_or_build_dspark_decode_args(buffer_slot)
            return ranks, rows, bound_args

    @property
    def supports_dspark_staged_slot_init(self) -> bool:
        """Return whether compiled DSpark decode accepts per-step slot header staging."""
        param_names = self.dspark_param_names.get("decode")
        return bool(
            param_names
            and "init_slot_mask" in param_names
            and "init_state_tokens" in param_names
            and "init_state_meta" in param_names
        )

    def _dspark_decode_hash_indices(self) -> dict[str, int]:
        cached = getattr(self, "_dspark_decode_hash_idx_cache", None)
        param_names = self.dspark_param_names.get("decode")
        if cached is not None and cached[0] == param_names:
            return cached[1]
        keys = frozenset(("attention_num_tokens", "moe_num_tokens", *_DECODE_DYNAMIC_SHAPE_KEYS))
        idx_map = {name: i for i, name in enumerate(param_names or ()) if name in keys}
        self._dspark_decode_hash_idx_cache = (param_names, idx_map)
        return idx_map

    def submit_dspark_decode(self, bound_args: tuple[object, ...]):
        """Submit one pre-bound DSpark decode L3 run asynchronously."""
        with profile_span("v41.worker.submit", cat="v41.host", level="verbose"):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            try:
                program = self.dspark_programs["decode"]
            except KeyError as exc:
                raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
            dispatch_cfg = getattr(self, "_decode_run_config", self.run_config)
            if _needs_outer_calendar_hash(dispatch_cfg):
                dispatch_cfg = _with_outer_calendar_hash(
                    dispatch_cfg,
                    _compute_dspark_decode_outer_calendar_hash(bound_args, self._dspark_decode_hash_indices()),
                )
            handle = self.worker.submit(
                program.compiled, *bound_args, config=dispatch_cfg,
            )
            try:
                self._record_first_dispatch("DSpark decode")
            except Exception:
                _LOG.debug("Ignoring first-dispatch log error after DSpark submit", exc_info=True)
            return handle

    def run_dspark_decode_bound(self, bound_args: tuple[object, ...]) -> None:
        """Synchronously execute one pre-bound DSpark decode L3 run."""
        with profile_span("v41.worker.run", cat="v41.host", level="verbose"):
            if self.closed or self.failed:
                raise RuntimeError("cannot dispatch DSpark on a closed or failed worker")
            if self.dspark_buffers is not None and self.dspark_buffers.has_dirty_slots():
                self.dspark_buffers.flush_dirty_slots()
            try:
                program = self.dspark_programs["decode"]
            except KeyError as exc:
                raise MissingCompositeInterface("DSpark stage is not compiled: decode") from exc
            dispatch_cfg = getattr(self, "_decode_run_config", self.run_config)
            if _needs_outer_calendar_hash(dispatch_cfg):
                dispatch_cfg = _with_outer_calendar_hash(
                    dispatch_cfg,
                    _compute_dspark_decode_outer_calendar_hash(bound_args, self._dspark_decode_hash_indices()),
                )
            self.worker.run(
                program.compiled, *bound_args, config=dispatch_cfg,
            )
            self._record_first_dispatch("DSpark decode")

    def consume_dspark_decode_outputs(
        self,
        request_ids,
        ranks,
        rows,
        *,
        buffer_slot: int = 0,
        validate_counts=None,
    ) -> DecodeResult:
        """Read compact Host outputs directly from ``buffer_slot`` and commit DSpark state."""
        with profile_span("v41.V41ResidentResources.consume_dspark_decode_outputs", cat="v41.host", level="verbose"):
            if not self.dspark_programs:
                raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
            if self.dspark_host_resources is None:
                raise MissingCompositeInterface("V4.1 DSpark host resources are not initialized")
            workspace = self.dspark_host_resources.decode_slot(buffer_slot).workspace
            counts_tensor = workspace["accepted_counts"]
            accepted_tensor = workspace["accepted_ids"]
            sampled_tensor = workspace["last_sampled"]
            widths_tensor = workspace["active_widths"]
            owners = self.ledger.owners
            max_seq_len = self.ledger.max_seq_len
            rows_per_request = self.dspark_host_resources.layout.draft_tokens + 1
            vocab_size = self.dspark_host_resources.layout.vocab_size
            fast_outputs = self._dspark_fast_host_lists(
                counts_tensor, widths_tensor, sampled_tensor, accepted_tensor, rows_per_request
            )
            accepted, counts, sampled, proposed_counts, raw_updates = [], [], [], [], []
            for request_id, rank, row in zip(request_ids, ranks, rows, strict=True):
                if fast_outputs is not None:
                    counts_fast, widths_fast, sampled_fast, accepted_fast = fast_outputs
                    count = int(self._dspark_fast_row(
                        counts_fast, rank=rank, row=row, kind="accepted_counts"))
                else:
                    count = int(self._dspark_output_row(
                        counts_tensor, rank=rank, row=row, kind="accepted_counts"))
                if not 1 <= count <= rows_per_request:
                    raise ValueError(
                        f"DSpark accepted count for {request_id!r} is outside [1, {rows_per_request}]"
                    )
                if fast_outputs is not None:
                    width = int(self._dspark_fast_row(
                        widths_fast, rank=rank, row=row, kind="active_widths"))
                else:
                    width = int(self._dspark_output_row(
                        widths_tensor, rank=rank, row=row, kind="active_widths"))
                if not 1 <= width <= rows_per_request:
                    raise ValueError(
                        f"DSpark active width for {request_id!r} is outside [1, {rows_per_request}]"
                    )
                if count > width:
                    raise ValueError(
                        f"DSpark accepted count {count} exceeds active width {width} for {request_id!r}"
                    )
                if fast_outputs is not None:
                    token_row = self._dspark_fast_row(
                        accepted_fast, rank=rank, row=row, kind="accepted_ids")
                    token_ids = [int(token) for token in token_row[:count]]
                else:
                    ids = self._dspark_output_row(
                        accepted_tensor, rank=rank, row=row, kind="accepted_ids")
                    self._validate_dspark_token_row(
                        ids, kind="accepted_ids", minimum=rows_per_request)
                    token_ids = [int(token) for token in ids[:count].tolist()]
                if any(token < 0 or token >= vocab_size for token in token_ids):
                    raise ValueError(
                        f"DSpark accepted token for {request_id!r} is outside [0, {vocab_size})"
                    )
                if fast_outputs is not None:
                    sampled_token = int(self._dspark_fast_row(
                        sampled_fast, rank=rank, row=row, kind="last_sampled"))
                else:
                    sampled_token = int(self._dspark_output_row(
                        sampled_tensor, rank=rank, row=row, kind="last_sampled"))
                state = owners[request_id]
                if state.length + count < max_seq_len and not 0 <= sampled_token < vocab_size:
                    raise ValueError(
                        f"DSpark sampled token {sampled_token} for {request_id!r} is outside [0, {vocab_size})"
                    )
                proposed_counts.append(width - 1)
                if state.anchor_token is not None:
                    raw_updates.append((request_id, state.length, (state.anchor_token, *token_ids[:-1])))
                accepted.append(token_ids)
                counts.append(count)
                sampled.append(sampled_token)
            if validate_counts is not None:
                validate_counts(counts)
            for request_id, token in zip(request_ids, sampled, strict=True):
                self.ledger.owners[request_id].anchor_token = token
            if self.engram_host is not None:
                for request_id, start_pos, raw_tokens in raw_updates:
                    self.engram_host.host.append_raw_tokens(request_id, start_pos, raw_tokens)
            return DecodeResult(
                hidden_states=None, logits=None,
                accepted_token_ids=accepted,
                num_draft_tokens=proposed_counts,
            )

    def _run_dspark_orchestrator(self, arguments, *, phase: str = "decode") -> None:
        """Run the proposal-first DSpark decode entry against resident stages."""
        with profile_span('v41.V41ResidentResources._run_dspark_orchestrator', cat='v41.host', level='verbose'):
            runner = _DSparkOrchestratorRunner(self, phase)
            try:
                runner(None, arguments)
                runner.finish()
            except MissingCompositeInterface:
                raise
            except BaseException as exc:
                self.failed = True
                raise ExecutorFatalError(f"V4.1 DSpark {phase} orchestration failed: {exc}") from exc

    def _dspark_decode_arguments(self, lowered):
        """Bind the Lib proposal-first decode composite without rebuilding its device graph."""
        target = lowered.target_model
        rope = lowered.rope_tables
        # The provider's immutable RoPE table was uploaded at worker startup.
        if (self.dspark_buffers is not None
                and rope["draft_rope_table"] is self.dspark_buffers.host.rope_tables["draft_rope_table"]):
            rope = self.dspark_buffers.rope_tables
        arguments = dict(lowered.workspace)
        arguments.update({name: value for name, value in target.items() if name not in (
            "embedding_weight", "attention_num_tokens", "moe_num_tokens",
        )})
        arguments.update(
            slot_ids=lowered.state.slot_ids, generations=lowered.state.generations,
            state_tokens=lowered.state.tokens, state_meta=lowered.state.meta,
            mtp_token_ids_pool=lowered.state.mtp_token_ids_pool,
            mtp_confidence_pool=lowered.state.mtp_confidence_pool,
            mtp_logprobs_index_pool=lowered.state.mtp_logprobs_index_pool,
            mtp_logprobs_pool=lowered.state.mtp_logprobs_pool,
            target_embedding_weight=target["embedding_weight"],
            target_window_table=lowered.cache_tables["target_window"],
            target_c2a_table=lowered.cache_tables["target_c2a"],
            target_c1a_table=lowered.cache_tables["target_c1a"],
            c2a_index_block_table=lowered.cache_tables["target_c2a"],
            c1a_index_block_table=lowered.cache_tables["target_c1a"],
            draft_table=lowered.cache_tables["draft"],
            draft_rope_table=rope["draft_rope_table"],
            attention_num_tokens=target["attention_num_tokens"], moe_num_tokens=target["moe_num_tokens"],
        )
        if self.dspark_host_resources is not None:
            slot0 = self.dspark_host_resources.decode_slot(0)
            arguments.setdefault("init_slot_mask", slot0.init_slot_mask)
            arguments.setdefault("init_state_tokens", slot0.init_state_tokens)
            arguments.setdefault("init_state_meta", slot0.init_state_meta)
        arguments.update({"draft_" + name: value for name, value in lowered.draft_model.items()})
        arguments.update({"markov_" + name: value for name, value in lowered.markov_model.items()})
        return {name: arguments[name] for name in self.dspark_param_names["decode"]}

    def _read_dspark_output(self, lowered, name):
        """Return an owned CPU copy of one device-produced DSpark output."""
        with profile_span('v41.V41ResidentResources._read_dspark_output', cat='v41.host', level='verbose'):
            if name in _DSPARK_RESIDENT_DECODE_SCRATCH:
                if (self.dspark_buffers is None
                        or lowered.workspace.get(name) is not self.dspark_host_resources.decode_workspace.get(name)):
                    raise MissingCompositeInterface(
                        f"V4.1 resident decode output {name!r} has an invalid workspace binding"
                    )
                value = self.dspark_buffers.decode_workspace[name]
            else:
                value = lowered.outputs.get(name, lowered.workspace.get(name))
            if value is None:
                raise MissingCompositeInterface(
                    f"V4.1 DSpark output lowering is missing {name!r}"
                )
            if callable(value):
                value = value()
            if isinstance(value, torch.Tensor):
                if value.device.type != "cpu":
                    raise MissingCompositeInterface(
                        f"V4.1 DSpark output {name!r} needs a serving readback buffer"
                    )
                return value.detach().clone()
            from pypto.runtime import StackedDeviceTensor

            shards = getattr(value, "shards", None)
            if shards is None or not isinstance(value, StackedDeviceTensor):
                raise TypeError(f"V4.1 DSpark output {name!r} is not a tensor")
            result = torch.empty(tuple(value.shape), dtype=value.dtype).share_memory_()
            for rank, shard in enumerate(shards):
                destination = result[rank]
                self.worker.copy_from(
                    destination.data_ptr(), shard.data_ptr,
                    destination.numel() * destination.element_size(),
                    src_offset=0, worker_id=value.worker_ids[rank],
                )
            return result

    @staticmethod
    def _dspark_fast_host_lists(
        counts_tensor,
        widths_tensor,
        sampled_tensor,
        accepted_tensor,
        rows_per_request,
    ):
        """Materialize standard CPU DSpark output tensors to nested lists in one shot."""
        tensors = (counts_tensor, widths_tensor, sampled_tensor, accepted_tensor)
        if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in tensors):
            return None
        if (
            counts_tensor.ndim != 2
            or widths_tensor.ndim != 2
            or sampled_tensor.ndim != 2
            or accepted_tensor.ndim != 3
            or accepted_tensor.shape[2] < rows_per_request
        ):
            return None
        return (
            (counts_tensor.shape, counts_tensor.tolist()),
            (widths_tensor.shape, widths_tensor.tolist()),
            (sampled_tensor.shape, sampled_tensor.tolist()),
            (accepted_tensor.shape, accepted_tensor.tolist()),
        )

    @staticmethod
    def _dspark_fast_row(shape_and_list, *, rank: int, row: int, kind: str):
        shape, values = shape_and_list
        if rank >= shape[0] or row >= shape[1]:
            raise ValueError(f"DSpark {kind} rank/row is outside the output")
        return values[rank][row]

    @staticmethod
    def _dspark_output_row(value, *, rank, row, kind):
        vector_output = kind in ("accepted_ids",)
        if value.ndim == 1:
            # Single-request lowering may expose a token vector directly.
            if vector_output:
                if row != 0:
                    raise ValueError(f"DSpark {kind} row is outside the output")
                return value
            if row >= value.shape[0]:
                raise ValueError(f"DSpark {kind} row is outside the output")
            return value[row]
        if vector_output and value.ndim == 2:
            if row >= value.shape[0]:
                raise ValueError(f"DSpark {kind} row is outside the output")
            return value[row]
        if value.ndim >= 2:
            if rank >= value.shape[0] or row >= value.shape[1]:
                raise ValueError(f"DSpark {kind} rank/row is outside the output")
            return value[rank, row]
        raise ValueError("DSpark output tensor must have at least one dimension")

    @staticmethod
    def _validate_dspark_token_row(value, *, kind, minimum):
        if getattr(value, "ndim", None) != 1 or value.shape[0] < minimum:
            raise ValueError(
                f"DSpark {kind} output must be a token vector with at least "
                f"{minimum} entries"
            )

    def _dspark_request_rows(self, lowered, count):
        ranks = lowered.request_ranks
        if ranks is None:
            ranks = tuple(range(count))
        if len(ranks) != count or any(type(rank) is not int or rank < 0 for rank in ranks):
            raise ValueError("DSpark request_ranks must match request order")
        explicit = lowered.outputs.get("request_rows")
        if explicit is None:
            explicit = lowered.workspace.get("request_rows")
        if explicit is not None:
            if len(explicit) != count:
                raise ValueError("DSpark request_rows must match request order")
            if any(type(row) is not int or row < 0 for row in explicit):
                raise ValueError("DSpark request_rows must be nonnegative integers")
            rows = tuple(explicit)
        else:
            next_row = {}
            rows = []
            for rank in ranks:
                rows.append(next_row.get(rank, 0))
                next_row[rank] = rows[-1] + 1
            rows = tuple(rows)
        return tuple(ranks), rows

    def run_dspark_decode(self, request_ids, lowered):
        rows_per_request = (
            self.dspark_host_resources.layout.draft_tokens + 1
            if self.dspark_host_resources is not None else self._topology.capacity // DSPARK_MAX_BATCH_PER_DP
        )
        if not self.dspark_programs:
            raise MissingCompositeInterface("V4.1 DSpark programs were not registered")
        if lowered is None:
            raise MissingCompositeInterface(
                "V4.1 DSpark decode output lowering is not implemented: "
                "serving must bind target decode, acceptance, draft/Markov outputs "
                "and return DecodeResult"
            )
        if (
            self.supports_dspark_staged_slot_init
            and self.dspark_buffers is not None
            and self.dspark_host_resources is not None
        ):
            self.dspark_buffers.stage_dirty_slots_into(self.dspark_host_resources.decode_slot(0))
        elif self.dspark_buffers is not None and self.dspark_buffers.has_dirty_slots():
            self.dspark_buffers.flush_dirty_slots()
        arguments = self._dspark_decode_arguments(lowered)
        try:
            self._run_dspark_orchestrator(arguments, phase="decode")
            self._record_first_dispatch("DSpark decode")
            counts_tensor = self._read_dspark_output(lowered, "accepted_counts")
            accepted_tensor = self._read_dspark_output(lowered, "accepted_ids")
            sampled_tensor = self._read_dspark_output(lowered, "last_sampled")
            widths_tensor = self._read_dspark_output(lowered, "active_widths")
            ranks, rows = self._dspark_request_rows(lowered, len(request_ids))
            accepted, sampled, proposed_counts, raw_updates = [], [], [], []
            for request_id, rank, row in zip(request_ids, ranks, rows, strict=True):
                count = int(self._dspark_output_row(
                    counts_tensor, rank=rank, row=row, kind="accepted_counts"))
                if not 1 <= count <= rows_per_request:
                    raise ValueError(
                        f"DSpark accepted count for {request_id!r} is outside [1, {rows_per_request}]"
                    )
                width = int(self._dspark_output_row(
                    widths_tensor, rank=rank, row=row, kind="active_widths"))
                if not 1 <= width <= rows_per_request:
                    raise ValueError(
                        f"DSpark active width for {request_id!r} is outside [1, {rows_per_request}]"
                    )
                if count > width:
                    raise ValueError(
                        f"DSpark accepted count {count} exceeds active width {width} for {request_id!r}"
                    )
                ids = self._dspark_output_row(
                    accepted_tensor, rank=rank, row=row, kind="accepted_ids")
                self._validate_dspark_token_row(
                    ids, kind="accepted_ids", minimum=rows_per_request)
                token_ids = [int(token) for token in ids[:count].tolist()]
                vocab_size = (
                    self.dspark_host_resources.layout.vocab_size
                    if self.dspark_host_resources is not None else None
                )
                if any(
                    token < 0 or (vocab_size is not None and token >= vocab_size)
                    for token in token_ids
                ):
                    raise ValueError(
                        f"DSpark accepted token for {request_id!r} is outside [0, {vocab_size})"
                        if vocab_size is not None
                        else f"DSpark accepted token for {request_id!r} must be nonnegative"
                    )
                sampled_token = int(self._dspark_output_row(
                    sampled_tensor, rank=rank, row=row, kind="last_sampled"))
                owner = self.ledger.owners[request_id]
                if owner.length + count < self.ledger.max_seq_len and (
                    sampled_token < 0 or (vocab_size is not None and sampled_token >= vocab_size)
                ):
                    raise ValueError(
                        f"DSpark sampled token {sampled_token} for {request_id!r} is outside [0, {vocab_size})"
                        if vocab_size is not None
                        else "DSpark returned a negative anchor token"
                    )
                proposed_counts.append(width - 1)
                if owner.anchor_token is not None:
                    raw_updates.append((request_id, owner.length, (owner.anchor_token, *token_ids[:-1])))
                accepted.append(token_ids)
                sampled.append(sampled_token)
            for request_id, token in zip(request_ids, sampled, strict=True):
                self.ledger.owners[request_id].anchor_token = token
            if self.engram_host is not None:
                for request_id, start_pos, raw_tokens in raw_updates:
                    self.engram_host.host.append_raw_tokens(request_id, start_pos, raw_tokens)
            return DecodeResult(
                hidden_states=None, logits=None,
                accepted_token_ids=accepted,
                num_draft_tokens=proposed_counts,
            )
        except BaseException:
            self.failed = True
            raise

    def finish_step(self, state, step):
        with profile_span('v41.V41ResidentResources.finish_step', cat='v41.host', level='verbose'):
            if self.closed or step is not self._step:
                raise ValueError("final output must use the active request step")
            try:
                if step.sampling_params:
                    sampled = torch.stack([
                        self.final.host.sampled_ids[rank, row, 0]
                        for rank, row in self._output_rows.locations
                    ])
                    active = sampled if step.phase == "decode" else sampled[torch.tensor(step.terminal_prefill)]
                    if bool(((active < 0) | (active >= self.final.host.logits.shape[-1])).any()):
                        raise ValueError(f"V4.1 {step.phase} returned an invalid sampled token")
                    if step.phase == "decode":
                        return DecodeResult(hidden_states=None, logits=None, sampled_token_ids=sampled)
                    if getattr(self.final, "device_logits", None) is not None:
                        return PrefillResult(last_hidden=None, logits=None, sampled_token_ids=sampled)
                    logits = collect_final_logits(self.final.host.logits, self._output_rows)
                    return PrefillResult(last_hidden=None, logits=logits, sampled_token_ids=sampled)
                return collect_final_logits(self.final.host.logits, self._output_rows)
            finally:
                self._step = self._group_counts = self._output_rows = None

    def reset_request(self, key, owner):
        self._step = self._group_counts = self._output_rows = None
        self.cache.reset_request(owner)
        if self.dspark_programs:
            if getattr(self, "dspark_host_resources", None) is not None:
                rank, slot = owner.partition, owner.slot
                generation = owner.generation
                if self.dspark_buffers is not None:
                    self.dspark_buffers.reset_slot(rank, slot, generation)
                else:
                    self.dspark_host_resources.state.reset_slot(rank, slot, generation=generation)
                # Slot-owned pages can be reused after this synchronous reset:
                # prefill overwrites the visible draft window before decode
                # activates the new generation, so stale KV rows stay unreachable.

    def reset_request_host_only(self, key, owner, *, mark_dirty: bool = False):
        """Reset host-side DSpark slot metadata without issuing device control copies."""
        if getattr(self, "dspark_programs", None) and getattr(self, "dspark_host_resources", None) is not None:
            rank, slot = owner.partition, owner.slot
            generation = owner.generation
            if getattr(self, "dspark_buffers", None) is not None:
                self.dspark_buffers.reset_slot_host_only(
                    rank, slot, generation, mark_dirty=mark_dirty,
                )
            else:
                self.dspark_host_resources.state.reset_slot(rank, slot, generation=generation)
        self.release_request(key)

    def release_request(self, request_id):
        engram_host = getattr(self, "engram_host", None)
        if engram_host is not None:
            engram_host.release_request(request_id)

    def close(self):
        if self.closed:
            return
        self._step = self._group_counts = self._output_rows = None
        cache = getattr(self, "_dspark_table_stage_cache", None)
        if cache is not None:
            cache.clear()
        self.dspark_engram_tables = None
        try:
            if self._prefill_fwd is not None:
                self._prefill_fwd.close()
                self._prefill_fwd = None
            if self.weights is not None:
                self.weights.close()
                self.weights = None
            for resource in reversed(self._owned):
                resource.close()
        finally:
            try:
                self.worker.close()
            finally:
                self._window_sources.close()
                self.closed = True
                self._owned.clear()


def _log_host_memory(phase):
    def read_kib(path, field):
        with open(path, encoding="utf-8") as info:
            for line in info:
                name, _, value = line.partition(":")
                if name == field:
                    return int(value.split()[0])
        raise ValueError(f"{field} missing from {path}")

    try:
        rss = read_kib("/proc/self/status", "VmRSS")
        available = read_kib("/proc/meminfo", "MemAvailable")
        shm = os.statvfs("/dev/shm")
    except (OSError, ValueError) as exc:
        _LOG.debug("V4.1 host memory snapshot unavailable: %s", exc)
        return
    _LOG.info("V4.1 host memory after %s: RSS %.1f GiB, MemAvailable %.1f GiB, /dev/shm free %.1f GiB",
              phase, rss / (1 << 20), available / (1 << 20), shm.f_bavail * shm.f_frsize / (1 << 30))
