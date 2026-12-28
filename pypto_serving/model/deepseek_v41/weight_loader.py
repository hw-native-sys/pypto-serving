# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 weight loader."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Condition, Lock

import numpy as np
import torch

from pypto_serving.model.common.weights.store import LazySafetensorsStore
from pypto_serving.model.common.weights.nz import pack_nz
from pypto_serving.model.common.weights.sidecar import (
    _map_shared_prepacked_tensors,
    _sample_file_page_cache_residency,
)

from .encoding import V41TextConfig
from .weight_spec import (
    backbone_weight_specs,
    fp8_input_major,
    pack_grouped_wo_a,
    pack_fp4_tiles,
    pack_mx_scale,
    pack_qkv_proj_weights,
    pack_wo_b,
)

# weight_loader
_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
_EXPERT = re.compile(r"^layers\.\d+\.ffn\.experts\.(\d+)\.")
_NZ_PROJECTION_SUFFIXES = (
    ".attn.wq_a.weight", ".attn.wq_b.weight", ".attn.wkv.weight",
    ".indexer.wq_b.weight",
    ".compressor.wkv.weight", ".compressor.wgate.weight",
    ".indexer.wk.weight", ".indexer.weights_proj.weight",
)
_TORCH_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
    "I8": torch.int8,
    "U8": torch.uint8,
}
_CHECKPOINT_METADATA_CACHE: dict[
    tuple[str, int, int, int, int], tuple[V41TextConfig, dict, dict, dict]
] = {}
_CHECKPOINT_METADATA_LOCK = Lock()
_SAFETENSORS_HEADER_CACHE: dict[str, tuple[tuple[int, int, int, int, int], dict, int]] = {}
_SAFETENSORS_HEADER_LOCK = Lock()


def _load_libc_pread():
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        pread = libc.pread
        pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        pread.restype = ctypes.c_ssize_t
        return pread
    except (OSError, AttributeError):
        return None


_LIBC_PREAD = _load_libc_pread()


def _pread_into_array(fd: int, buf: np.ndarray, offset: int, nbytes: int, name: str) -> None:
    """Read *nbytes* from *fd* at *offset* directly into *buf* without allocating."""
    if nbytes < 0:
        raise ValueError(f"negative safetensors read size: {name}")
    if not (buf.flags.c_contiguous and buf.flags.writeable and nbytes <= buf.nbytes):
        raise ValueError(f"invalid pread destination buffer: {name}")
    if _LIBC_PREAD is not None:
        base_ptr = buf.ctypes.data
        done = 0
        while done < nbytes:
            got = _LIBC_PREAD(fd, base_ptr + done, nbytes - done, offset + done)
            if got < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if got == 0:
                raise EOFError(f"short safetensors tensor read: {name}")
            done += got
        return
    view = memoryview(buf).cast("B")
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise EOFError(f"short safetensors tensor read: {name}")
        view[done:done + len(chunk)] = chunk
        done += len(chunk)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_F_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)


def _is_staged_memfd_symlink(candidate: Path, model_dir: Path | None = None) -> bool:
    """Allow task-submit device-stage symlinks pointing to write-sealed memfd buffers."""
    if os.environ.get("TASK_STAGE_ROLE") != "device" or not candidate.is_symlink():
        return False
    try:
        if model_dir is not None and not candidate.parent.resolve().is_relative_to(model_dir):
            return False
        link_target = os.readlink(candidate)
        if not link_target.startswith("/proc/"):
            return False
        if not os.readlink(link_target).startswith("/memfd:"):
            return False
        fd = os.open(candidate, os.O_RDONLY)
        try:
            if not os.readlink(f"/proc/self/fd/{fd}").startswith("/memfd:"):
                return False
            seals = fcntl.fcntl(fd, _F_GET_SEALS)
            return bool(seals & _F_SEAL_WRITE)
        finally:
            os.close(fd)
    except OSError:
        return False


def _validate_shard_paths(model_dir, weight_map):
    filenames = {}
    shared_root = os.environ.get("PYPTO_V41_SHARED_SHARD_DIR")
    shared_root = Path(shared_root).resolve() if shared_root else None
    if shared_root is not None and not shared_root.is_dir():
        raise ValueError("PYPTO_V41_SHARED_SHARD_DIR must be an existing directory")
    for name, filename in weight_map.items():
        if not isinstance(name, str) or not isinstance(filename, str):
            raise ValueError("weight_map must map names to shard filenames")
        filenames[filename] = None
    for filename in filenames:
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("checkpoint shard path must stay inside model directory")
        candidate = model_dir / relative
        if _is_staged_memfd_symlink(candidate, model_dir):
            continue
        path = candidate.resolve()
        if not path.is_relative_to(model_dir) and (shared_root is None or not path.is_relative_to(shared_root)):
            raise ValueError("checkpoint shard path must stay inside model or shared shard directory")


class _DirectSliceSession(ExitStack):
    """Read selected checkpoint bytes without mmap faults during layer staging."""

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.files = {}

    def tensor_span(self, name, path, *, shape=None, dtype=None):
        if path not in self.files:
            handle = self.enter_context(path.open("rb", buffering=0))
            st = os.fstat(handle.fileno())
            size = st.st_size
            path_key = str(path)
            stat_sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, size)
            with _SAFETENSORS_HEADER_LOCK:
                cached = _SAFETENSORS_HEADER_CACHE.get(path_key)
            if cached is not None and cached[0] == stat_sig:
                _, header, data_start = cached
            else:
                prefix = handle.read(8)
                if len(prefix) != 8:
                    raise ValueError(f"short safetensors header prefix: {path}")
                length = int.from_bytes(prefix, "little")
                if not 0 < length <= min(100_000_000, size - 8):
                    raise ValueError(f"invalid safetensors header size: {path}")
                header = json.loads(handle.read(length), object_pairs_hook=_unique)
                data_start = 8 + length
                with _SAFETENSORS_HEADER_LOCK:
                    _SAFETENSORS_HEADER_CACHE[path_key] = (stat_sig, header, data_start)
            self.files[path] = handle, header, data_start, size
        handle, header, data_start, size = self.files[path]
        entry = header[name]
        actual_shape = tuple(entry["shape"])
        if shape is not None and (actual_shape != shape or entry["dtype"] != dtype):
            raise ValueError(f"checkpoint shape/dtype mismatch: {name}")
        start, end = entry["data_offsets"]
        torch_dtype = _TORCH_DTYPES[entry["dtype"]]
        if (not 0 <= start <= end <= size - data_start
                or end - start != math.prod(actual_shape) * torch_dtype.itemsize):
            raise ValueError(f"invalid safetensors tensor byte range: {name}")
        return path, data_start + start, actual_shape, torch_dtype

    def _read_exact(self, handle, offset, nbytes, name):
        data = bytearray(nbytes)
        view = memoryview(data)
        handle.seek(offset)
        filled = 0
        while filled < nbytes:
            count = handle.readinto(view[filled:])
            if not count:
                raise EOFError(f"short safetensors tensor read: {name}")
            filled += count
        return data

    def load_tensor(self, name):
        path = self.store.path_for(name)
        if not path.exists():
            raise FileNotFoundError(self.store.missing_shard_error.format(path=path))
        _, offset, actual_shape, torch_dtype = self.tensor_span(name, path)
        handle = self.files[path][0]
        nbytes = math.prod(actual_shape) * torch_dtype.itemsize
        data = self._read_exact(handle, offset, nbytes, name)
        return torch.frombuffer(data, dtype=torch_dtype).reshape(actual_shape)

    def load_many(self, names):
        unique_names = tuple(dict.fromkeys(names))
        self.store.require(unique_names)
        return {name: self.load_tensor(name) for name in unique_names}

    def load_slice(self, name, ranges, *, shape, dtype):
        path = self.store._slice_path(name, ranges, shape)
        if len(ranges) > 1 and any(
            part.start != 0 or part.stop != dim for part, dim in zip(ranges[1:], shape[1:])
        ):
            with self.store._safe_open_fn(path, self.store.device) as reader:
                return self.store._checked_slice(reader, name, ranges, shape, dtype)
        _, offset, _, torch_dtype = self.tensor_span(name, path, shape=shape, dtype=dtype)
        handle = self.files[path][0]
        row_elems = math.prod(shape[1:]) if len(shape) > 1 else 1
        row_bytes = row_elems * torch_dtype.itemsize
        start_row = ranges[0].start if ranges else 0
        num_rows = (ranges[0].stop - start_row) if ranges else 1
        out_shape = (num_rows, *shape[1:]) if ranges else ()
        byte_offset = offset + start_row * row_bytes
        nbytes = num_rows * row_bytes
        data = self._read_exact(handle, byte_offset, nbytes, name)
        return torch.frombuffer(data, dtype=torch_dtype).reshape(out_shape)


class _V41SafetensorsStore(LazySafetensorsStore):
    def __init__(self, *, safe_open_fn=None, **kwargs):
        super().__init__(safe_open_fn=safe_open_fn, **kwargs)
        self._direct_reads = safe_open_fn is None

    def slice_session(self):
        return _DirectSliceSession(self) if self._direct_reads else super().slice_session()

    def tensor_span(self, name):
        with _DirectSliceSession(self) as session:
            return session.tensor_span(name, self.path_for(name))


@dataclass(frozen=True)
class WeightBundle:
    """Owned CPU tensors, with explicit layout and checkpoint provenance."""

    weight: torch.Tensor
    scale: torch.Tensor | None
    layout: str
    source_names: tuple[str, ...]
    tp_rank: int
    ep_rank: int
    estimated_peak_bytes: int


class V41WeightLoader:
    """Read only selected text weights; reject budget overflow before payload I/O.

    max_load_bytes bounds conservative tensor buffers for one operation, not mmap
    address space, the complete process or accumulated caller-owned results.
    """

    @staticmethod
    def _load_checkpoint_metadata(model_dir: Path):
        config_path = model_dir / "config.json"
        index_path = model_dir / "model.safetensors.index.json"
        config_stat = config_path.stat()
        index_stat = index_path.stat()
        cache_key = (
            str(model_dir),
            config_stat.st_mtime_ns, config_stat.st_size,
            index_stat.st_mtime_ns, index_stat.st_size,
        )
        with _CHECKPOINT_METADATA_LOCK:
            cached = _CHECKPOINT_METADATA_CACHE.get(cache_key)
        if cached is not None:
            _validate_shard_paths(model_dir, cached[3])
            return cached
        raw = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        config = V41TextConfig.from_dict(raw)
        specs = backbone_weight_specs(raw)
        text = raw["text_config"]
        index = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("checkpoint index requires a nonempty weight_map")
        _validate_shard_paths(model_dir, weight_map)
        missing = [name for name in specs if name not in weight_map]
        if missing:
            preview = ", ".join(missing[:8])
            suffix = "" if len(missing) <= 8 else f", ... ({len(missing)} total)"
            raise KeyError(
                LazySafetensorsStore.missing_names_error.format(names=f"{preview}{suffix}")
            )
        entry = (config, specs, text, weight_map)
        with _CHECKPOINT_METADATA_LOCK:
            _CHECKPOINT_METADATA_CACHE[cache_key] = entry
        return entry

    def __init__(self, model_dir, *, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
                 max_load_bytes=256 << 20, safe_open_fn=None, native_moe=False):
        self.model_dir = Path(model_dir).resolve()
        self.tp_size = _positive(tp_size, "tp_size")
        self.ep_size = _positive(ep_size, "ep_size")
        for rank, size, name in ((tp_rank, tp_size, "tp_rank"), (ep_rank, ep_size, "ep_rank")):
            if type(rank) is not int or not 0 <= rank < size:
                raise ValueError(f"invalid {name}")
        self.tp_rank, self.ep_rank = tp_rank, ep_rank
        self.native_moe = native_moe
        self.max_load_bytes = _positive(max_load_bytes, "max_load_bytes")
        self.config, self.specs, self.text, weight_map = self._load_checkpoint_metadata(self.model_dir)
        if self.text["n_routed_experts"] % ep_size:
            raise ValueError("routed expert count must divide EP size")
        for name in ("num_attention_heads", "o_groups", "vocab_size"):
            if self.text[name] % tp_size:
                raise ValueError(f"{name} must divide TP size")
        # Deferred-module entries are not required, validated or opened. Only
        # declared text weights are reachable through this loader.
        self.store = _V41SafetensorsStore(model_dir=self.model_dir, weight_map=weight_map,
                                          safe_open_fn=safe_open_fn)
        # Safetensors tensors retain their mmap storage after the reader closes.
        # Cache mapped host-offloaded table views for this loader's lifetime.
        self._row_tensors: dict[str, torch.Tensor] = {}
        self._row_tensors_lock = Lock()

    def names(self, layer_id=None):
        """Selected rank's names; None lists global weights, excluding deferred modules."""
        if layer_id is not None and (type(layer_id) is not int or not 0 <= layer_id < self.config.num_hidden_layers):
            raise ValueError("invalid backbone layer_id")
        prefix = None if layer_id is None else f"layers.{layer_id}."
        return tuple(name for name in self.specs
                     if (not name.startswith("layers.") if prefix is None else name.startswith(prefix))
                     and self._owns(name))

    def _owns(self, name):
        match = _EXPERT.match(name)
        if not match:
            return True
        count = self.text["n_routed_experts"] // self.ep_size
        return self.ep_rank * count <= int(match[1]) < (self.ep_rank + 1) * count

    def _ranges(self, name):
        if name not in self.specs:
            raise KeyError(f"not a supported text-backbone weight: {name}")
        if not self._owns(name):
            raise ValueError(f"expert is not owned by this EP rank: {name}")
        spec = self.specs[name]
        ranges = [slice(0, size) for size in spec.shape]
        for axis in (0, 1):
            if f"tp_shard_axis{axis}" in spec.conversion:
                if spec.shape[axis] % self.tp_size:
                    raise ValueError(f"unaligned TP shard: {name}")
                size = spec.shape[axis] // self.tp_size
                ranges[axis] = slice(self.tp_rank * size, (self.tp_rank + 1) * size)
        return tuple(ranges)

    def _estimate(self, requests):
        # Include selected source copies, output/reordering, per-block conversion
        # and byte scratch. No full-model or full FP4 float expansion is performed.
        total = sum(math.prod(p.stop-p.start for p in ranges) * _BYTES[self.specs[name].dtype]
                    for name, ranges in requests)
        estimate = total * 12 + (1 << 20)
        if estimate > self.max_load_bytes:
            raise ValueError(f"weight load requires estimated {estimate} bytes; budget={self.max_load_bytes}")
        return estimate

    def _read(self, name, ranges, session=None):
        spec = self.specs[name]
        store = self.store if session is None else session
        value = store.load_slice(name, ranges, shape=spec.shape, dtype=spec.dtype)
        if spec.dtype == "F8_E8M0" and bool((value.view(torch.uint8) == 255).any()):
            raise ValueError(f"non-finite E8M0 scale: {name}")
        return value

    def load_rows(self, name, start, stop, *, session=None):
        """Read local TP vocabulary rows without loading the complete table.

        start/stop are relative to this rank's embedding/head shard. Selection
        of arbitrary token IDs and device lookup belong to the input stage.
        """
        if name not in ("embed.weight", "head.weight"):
            raise ValueError("load_rows supports embedding and LM-head weights only")
        ranges = self._ranges(name)
        shard = ranges[0]
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= shard.stop-shard.start:
            raise ValueError("invalid local vocabulary row range")
        ranges = (slice(shard.start+start, shard.start+stop), ranges[1])
        estimate = self._estimate([(name, ranges)])
        return WeightBundle(self._read(name, ranges, session=session), None, "vocabulary_rows_bf16", (name,),
                            self.tp_rank, self.ep_rank, estimate)

    def tensor_rows(self, name, rows):
        """Read arbitrary rows from an auxiliary host-offloaded tensor.

        V4.1 Engram tables are intentionally outside the resident backbone
        spec.  This bounded reader keeps that data on the host and only
        materializes the hash-selected rows needed by the current request.
        Cached mmap views live with the loader. Returned rows own their storage.
        """
        rows = torch.as_tensor(rows, dtype=torch.int64, device="cpu")
        if rows.ndim == 0 or bool((rows < 0).any()):
            raise ValueError("tensor row indices must be non-negative")
        if name not in self.store:
            raise KeyError(f"Missing weight tensor in index: {name}")
        with self._row_tensors_lock:
            source = self._row_tensors.get(name)
            if source is None:
                path = self.store.path_for(name)
                with self.store._safe_open_fn(path, self.store.device) as reader:
                    source = reader.get_tensor(name)
                if source.ndim != 2:
                    raise ValueError(
                        f"Engram tensor {name} must be 2-D, got shape {tuple(source.shape)}"
                    )
                self._row_tensors[name] = source
        shape = tuple(source.shape)
        if rows.numel() and int(rows.max()) >= shape[0]:
            raise ValueError(f"row indices exceed tensor {name} shape {shape}")
        # CPU index_select is not implemented for every float8 format. Gather
        # raw bytes once, preserving duplicate order and the original FP8 bits.
        values = source.view(torch.uint8).index_select(0, rows.reshape(-1)).view(source.dtype)
        return values.reshape(*rows.shape, shape[1])

    def load(self, name, *, session=None):
        """Load one dense weight or one projection with its required scales.

        Pass the checkpoint .weight name for projections; scales cannot be
        loaded independently because TP slicing and packing must stay aligned.
        """
        ranges = self._ranges(name)
        spec = self.specs[name]
        if spec.dtype == "F8_E8M0":
            raise ValueError("load the projection weight to obtain aligned scales")
        quantized = spec.dtype in ("F8_E4M3", "I8")
        requests = [(name, ranges)]
        scale_name = name.removesuffix(".weight") + ".scale"
        if quantized:
            n_part, k_part = ranges
            n, k = n_part.stop-n_part.start, k_part.stop-k_part.start
            if spec.dtype == "I8" and (n % 256 or (2*k) % 256):
                raise ValueError("routed FP4 weights require complete 256x256 tiles")
            if spec.dtype == "F8_E4M3" and "dequantize_fp8" not in spec.conversion and k % 64:
                raise ValueError("FP8 native projection requires K divisible by 64")
            divisor = 16 if spec.dtype == "I8" else 32
            if any(v % 32 for v in (n_part.start, n_part.stop)) and spec.dtype == "F8_E4M3":
                raise ValueError("FP8 TP shard must align to output block32")
            if k_part.start % divisor or k_part.stop % divisor:
                raise ValueError("quantized TP shard must align to input block32")
            scale_ranges = (n_part if spec.dtype == "I8" else slice(n_part.start//32, n_part.stop//32),
                            slice(k_part.start//divisor, k_part.stop//divisor))
            requests.append((scale_name, scale_ranges))
        estimate = self._estimate(requests)
        weight = self._read(name, ranges, session)
        scale = self._read(*requests[1], session=session) if quantized else None
        if spec.dtype == "I8" and self.native_moe:
            weight, scale = pack_native_expert(
                weight, scale, is_w2=name.endswith(".w2.weight"),
            )
            layout = "routed_fp4_zn_panels;scale_dn"
        elif spec.dtype == "I8":
            weight = pack_fp4_tiles(weight)
            scale = pack_mx_scale(scale.view(torch.uint8).T.contiguous()).view(torch.float8_e8m0fnu)
            layout = "routed_fp4_tiles_256;scale_mx_b_nn"
        elif name.endswith(".attn.wo_a.weight"):
            weight, scale = pack_grouped_wo_a(
                weight, scale, self.text["o_groups"] // self.tp_size)
            layout = "grouped_output_major_fp8;scale_int16_pair"
        elif name.endswith(".attn.wo_b.weight"):
            weight, scale = pack_wo_b(weight, scale)
            layout = "output_major_fp8;scale_int16_pair"
        elif spec.dtype == "F8_E4M3":
            weight, scale = fp8_input_major(weight, scale)
            layout = "input_major_fp8;scale_mx_b_nn"
        else:
            if "cast_" in spec.conversion:
                weight = weight.float()
            if name.endswith((".compressor.wkv.weight", ".compressor.wgate.weight",
                              ".indexer.wk.weight", ".indexer.weights_proj.weight")):
                weight = weight.T.contiguous()
                layout = "input_major_dense"
            else:
                layout = "checkpoint_dense"
        if name.endswith(_NZ_PROJECTION_SUFFIXES) or (
                self.native_moe and ".ffn.shared_experts." in name):
            weight = pack_nz(weight)
            layout += ";nz"
            if self.native_moe and ".ffn.shared_experts." in name:
                weight = pack_megamoe_shared_panels(
                    weight, is_w2=name.endswith(".w2.weight"),
                )
                layout += ";panels"
        return WeightBundle(weight, scale, layout, tuple(item[0] for item in requests),
                            self.tp_rank, self.ep_rank, estimate)


# execution_plan
@dataclass(frozen=True)
class RankPlacement:
    """Contiguous TP groups inside an EP world; rank is not a physical device ID."""

    rank: int
    tp_size: int = 1
    dp_size: int = 8
    ep_size: int = 8

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.tp_size, self.dp_size, self.ep_size)):
            raise ValueError("parallel sizes must be positive integers")
        if self.tp_size * self.dp_size != self.ep_size:
            raise ValueError("Attention TP * DP must equal the MoE EP world size")
        if type(self.rank) is not int or not 0 <= self.rank < self.ep_size:
            raise ValueError("logical rank must belong to the EP world")

    @property
    def tp_rank(self):
        return self.rank % self.tp_size

    @property
    def dp_rank(self):
        return self.rank // self.tp_size

    @property
    def tp_group_start(self):
        return self.dp_rank * self.tp_size


@dataclass(frozen=True)
class LayerPlan:
    """Each layer owns its SWA window; compressed pools use explicit producers.

    REINDEX consumes its KV producer's index-key cache and publishes a new
    Top-K selection. REUSE consumes the index producer's Top-K selection.
    Producers are layer IDs within one request/DP partition, never page IDs.
    """

    layer_id: int
    mode: str
    kv_source: int | None
    index_source: int | None
    candidate_source: int | None


def plan_layers(raw):
    """Follow lib config.layer_config source resolution without importing JIT modules."""
    config = V41TextConfig.from_dict(raw)
    text = raw["text_config"]
    ratios = config.compress_ratios

    def sources(name):
        values = text.get(name)
        if not isinstance(values, list) or any(
            type(i) is not int or not 0 <= i < len(ratios) or ratios[i] == 0 for i in values
        ):
            raise ValueError(f"invalid {name}")
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {name}")
        return set(values)

    kv, index = sources("kv_source_layer_ids"), sources("index_source_layer_ids")
    if not kv <= index:
        raise ValueError("KV producers must also produce index keys/selections")
    candidate = text.get("candidate_source_layer_id")
    if 1 in ratios and (type(candidate) is not int or candidate not in kv or ratios[candidate] != 1):
        raise ValueError("C1A candidate source must be a C1A Full layer")

    def active(layer, ratio, owners):
        matches = [i for i in owners if i <= layer and ratios[i] == ratio]
        if not matches:
            raise ValueError(f"layer {layer} has no preceding source with compression ratio {ratio}")
        return max(matches)

    result = []
    for layer, ratio in enumerate(ratios):
        if ratio == 0:
            result.append(LayerPlan(layer, "swa", None, None, None))
            continue
        kv_owner, index_owner = active(layer, ratio, kv), active(layer, ratio, index)
        mode = "full" if layer in kv else "reindex" if layer in index else "reuse"
        if ratio == 2 and mode == "reindex":
            raise ValueError("C2A Reindex has no supported model contract")
        if ratio == 1 and (candidate > layer or kv_owner != candidate):
            raise ValueError("C1A candidates must refer to the same preceding compressed KV producer")
        result.append(LayerPlan(layer, f"c{ratio}a_{mode}", kv_owner, index_owner,
                                candidate if ratio == 1 else None))
    return tuple(result)


class V41ExecutionPlan:
    """Metadata and lazy weight preparation to be consumed by the future Executor.

    This deliberately does not register a ModelRunner or allocate generic K/V
    pools: V4.1 needs request/DP-owned window, compressed, index and pending
    state pools whose runtime contracts have not yet been integrated.
    """

    def __init__(self, model_dir, placement: RankPlacement, *, max_load_bytes=256 << 20):
        self.placement = placement
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.layers = plan_layers(raw)
        self.weights = V41WeightLoader(
            model_dir, tp_size=placement.tp_size, tp_rank=placement.tp_rank,
            ep_size=placement.ep_size, ep_rank=placement.rank, max_load_bytes=max_load_bytes,
        )

    def layer(self, layer_id):
        if type(layer_id) is not int or not 0 <= layer_id < len(self.layers):
            raise ValueError("invalid backbone layer_id")
        return self.layers[layer_id]



    def for_rank(self, rank):
        """Create metadata-only owned weight access for one collective participant."""
        placement = RankPlacement(rank, self.placement.tp_size, self.placement.dp_size, self.placement.ep_size)
        if placement == self.placement:
            return self
        return V41ExecutionPlan(self.weights.model_dir, placement, max_load_bytes=self.weights.max_load_bytes)


# swa_weights
@dataclass(frozen=True)
class _RankTensorGroup:
    """Per-rank contiguous CPU tensors streamed directly to device without cross-rank stacking."""

    shards: tuple[torch.Tensor, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self.shards), *self.shards[0].shape)

    @property
    def dtype(self) -> torch.dtype:
        return self.shards[0].dtype

    @property
    def device(self) -> torch.device:
        return self.shards[0].device

    @property
    def ndim(self) -> int:
        return len(self.shards[0].shape) + 1

    def __getitem__(self, rank: int) -> torch.Tensor:
        return self.shards[rank]


def _is_replicated_view(tensor: torch.Tensor) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim >= 2
        and tensor.stride(0) == 0
        and tensor[0].is_contiguous()
    )


def stack_bytes(values):
    """Stack even float8 tensors on CPU, preserving every payload bit."""
    dtype = values[0].dtype
    if any(v.dtype != dtype or v.shape != values[0].shape for v in values):
        raise ValueError("rank weights must have matching shape and dtype")
    if len(values) > 1 and all(v is values[0] for v in values[1:]):
        return values[0].contiguous().unsqueeze(0).expand(len(values), *values[0].shape)
    return torch.stack([v.contiguous().view(torch.uint8) for v in values]).view(dtype)


def _pack_rank_values(values, *, stack_ranks: bool = True):
    dtype = values[0].dtype
    if any(v.dtype != dtype or v.shape != values[0].shape for v in values):
        raise ValueError("rank weights must have matching shape and dtype")
    if len(values) > 1 and all(v is values[0] for v in values[1:]):
        return values[0].contiguous().unsqueeze(0).expand(len(values), *values[0].shape)
    if not stack_ranks and len(values) > 1:
        return _RankTensorGroup(tuple(v.contiguous() for v in values))
    return torch.stack([v.contiguous().view(torch.uint8) for v in values]).view(dtype)


def pack_megamoe_shared_panels(weight: torch.Tensor, *, is_w2: bool) -> torch.Tensor:
    """Reorder NZ FP8 shared expert weights into contiguous (N_block, K_block) panels."""
    k, n = weight.shape[-2], weight.shape[-1]
    panel_cols = 256 if is_w2 else 128
    if k % 256 or n % panel_cols:
        raise ValueError(f"shared MegaMoE panel shape ({k}, {n}) must align to (256, {panel_cols})")
    nz = weight.contiguous().view(torch.uint8).reshape(
        -1, n // panel_cols, panel_cols // 32, k // 256, 16, 16, 32,
    )
    return nz.permute(0, 1, 3, 2, 4, 5, 6).contiguous().reshape(weight.shape).view(weight.dtype)


def pack_megamoe_routed_panels(
    weight: torch.Tensor, *, k: int, n: int, is_w2: bool,
) -> torch.Tensor:
    """Reorder ZN FP4 routed expert weights into contiguous 128-column sub-panels."""
    panel_cols = 256 if is_w2 else 128
    sub_panels = panel_cols // 128
    if k % 256 or n % panel_cols:
        raise ValueError(f"routed MegaMoE panel shape ({k}, {n}) must align to (256, {panel_cols})")
    zn = weight.contiguous().view(torch.uint8).reshape(
        -1, k // 256, 8, n // panel_cols, sub_panels, 128, 16,
    )
    return zn.permute(0, 3, 1, 4, 2, 5, 6).contiguous().reshape(weight.shape)


def pack_megamoe_routed_scales(
    scaled_kn: torch.Tensor, *, k: int, n: int, is_w2: bool,
) -> torch.Tensor:
    """Pack E8M0 routed expert scales ([..., K/32, N]) into 32-pair L1 chunks."""
    panel_cols = 256 if is_w2 else 128
    if k % 64 or n % panel_cols:
        raise ValueError(f"routed MegaMoE scale shape ({k}, {n}) must align to (64, {panel_cols})")
    blocks = (
        scaled_kn.contiguous().view(torch.uint8)
        .reshape(-1, k // 64, 2, n // panel_cols, panel_cols // 16, 16)
        .permute(0, 3, 1, 4, 5, 2)
    )
    chunks = [
        chunk.permute(0, 1, 3, 2, 4, 5).reshape(blocks.shape[0], n // panel_cols, -1)
        for chunk in torch.split(blocks, 32, dim=2)
    ]
    return torch.cat(chunks, dim=-1).contiguous().reshape(scaled_kn.shape).view(scaled_kn.dtype)


def _pack_native_expert_weight_into(
    weight_u8: np.ndarray, dst_u8: np.ndarray, *, n: int, half_k: int, is_w2: bool,
) -> None:
    """Pack raw FP4 weight bytes [n, half_k] directly into ZN sub-panels in *dst_u8*."""
    k = 2 * half_k
    panel_cols = 256 if is_w2 else 128
    sub_panels = panel_cols // 128
    if k % 256 or n % panel_cols:
        raise ValueError(f"routed MegaMoE panel shape ({k}, {n}) must align to (256, {panel_cols})")
    src = weight_u8.view(np.complex128).reshape(n // panel_cols, sub_panels, 128, k // 256, 8)
    dst = dst_u8.view(np.complex128).reshape(n // panel_cols, k // 256, sub_panels, 8, 128)
    np.copyto(dst, src.transpose(0, 3, 1, 4, 2))


def _pack_native_expert_scale_into(
    codes_u8: np.ndarray, dst_u8: np.ndarray, *, k: int, n: int, is_w2: bool,
    forbid_nonfinite: bool = False, scale_name: str = "",
) -> None:
    """Validate, shift (+6), and pack E8M0 routed scales [n, k//32] directly into *dst_u8*."""
    panel_cols = 256 if is_w2 else 128
    if k % 64 or n % panel_cols:
        raise ValueError(f"routed MegaMoE scale shape ({k}, {n}) must align to (64, {panel_cols})")
    max_code = int(codes_u8.max()) if codes_u8.size else 0
    if max_code <= 248:
        shifted = codes_u8 + np.uint8(6)
    else:
        if forbid_nonfinite and bool(np.any(codes_u8 == 255)):
            raise ValueError(f"non-finite E8M0 scale: {scale_name}")
        if bool(np.any((codes_u8 > 248) & (codes_u8 < 255))):
            raise ValueError("MegaMoE routed weight scale exponent must be 0..248 or 255")
        shifted = np.where(codes_u8 == 255, codes_u8, codes_u8 + np.uint8(6))
    k_pairs = k // 64
    n_panels = n // panel_cols
    p16 = panel_cols // 16
    view = shifted.reshape(n_panels, p16, 16, k_pairs, 2)
    dst_panels = dst_u8.reshape(n_panels, -1)
    col_off = 0
    for k0 in range(0, k_pairs, 32):
        k1 = min(k0 + 32, k_pairs)
        ck = k1 - k0
        chunk_bytes = p16 * ck * 32
        dst_view = dst_panels[:, col_off:col_off + chunk_bytes].reshape(n_panels, p16, ck, 16, 2)
        np.copyto(dst_view, view[:, :, :, k0:k1, :].transpose(0, 1, 3, 2, 4))
        col_off += chunk_bytes


def pack_native_expert(weight, scale, *, is_w2: bool = False):
    """Pack checkpoint FP4 as sub-paneled ZN bytes and E8M0 scales into 32-pair L1 chunks."""
    n, half_k = weight.shape
    k = 2 * half_k
    panel_cols = 256 if is_w2 else 128
    if k % 256 or n % panel_cols:
        raise ValueError(f"routed MegaMoE panel shape ({k}, {n}) must align to (256, {panel_cols})")
    packed = torch.empty((n * half_k // 128, 128), dtype=torch.uint8)
    _pack_native_expert_weight_into(
        weight.contiguous().view(torch.uint8).numpy(), packed.numpy(), n=n, half_k=half_k, is_w2=is_w2,
    )
    packed_scale = torch.empty((k // 32, n), dtype=scale.dtype)
    _pack_native_expert_scale_into(
        scale.contiguous().view(torch.uint8).numpy(),
        packed_scale.view(torch.uint8).numpy(),
        k=k, n=n, is_w2=is_w2,
    )
    return packed, packed_scale


def stack_expert_scales(scales, *, native_moe):
    if native_moe:
        return stack_bytes(scales).flatten(0, 1)
    return merge_expert_scales(scales)


def merge_expert_scales(scales):
    """Repack per-expert MX_B_NN into the lib's flattened expert/K-group ABI.

    Concatenating the already packed buffers would put expert before output
    block, whereas the kernel expects output block before expert/K-group.
    Only scale bytes are reordered; routed weight payloads stay packed FP4.
    """
    groups, width = scales[0].shape
    if groups % 2 or width % 16 or any(s.shape != scales[0].shape for s in scales):
        raise ValueError("expert scales must share a valid MX_B_NN shape")
    logical = [s.contiguous().view(torch.uint8).reshape(width // 16, groups // 2, 16, 2)
               .permute(1, 3, 0, 2).reshape(groups, width) for s in scales]
    return pack_mx_scale(torch.cat(logical)).view(scales[0].dtype)


def load_prefill_layer_weights(model_dir, layer_id, topology, *, max_bundle_bytes=32 << 30,
                               loaders=None, parallel_experts=False, executor=None,
                               stack_ranks=True):
    """Load this layer's real Attention/MoE weights for the prefill SP entries.

    Full modes own compressor and index-key weights; Reindex owns only index
    query/gating weights; Reuse owns neither. Producer-owned caches and unused
    C1A ABI buffers must be supplied by the resource adapter, not fabricated by
    the loader. Index heads are replicated, matching lib's global INDEX_H.
    """
    return _load_layer_weights(model_dir, layer_id, topology, max_bundle_bytes,
                               swa_only=False, loaders=loaders, parallel_experts=parallel_experts,
                               executor=executor, stack_ranks=stack_ranks)


def _load_routed_projection(loader, layer_id, rank, ep_size, name):
    count = loader.text["n_routed_experts"] // ep_size
    first_expert = rank * count
    out_weight = None
    out_scale = None
    scales = None if loader.native_moe else []
    held_bytes = 0
    with loader.store.slice_session() as session:
        for idx in range(count):
            bundle = loader.load(
                f"layers.{layer_id}.ffn.experts.{first_expert + idx}.{name}.weight",
                session=session,
            )
            w = bundle.weight
            s = bundle.scale
            if out_weight is None:
                out_weight = torch.empty((count, *w.shape), dtype=w.dtype)
                if loader.native_moe:
                    out_scale = torch.empty((count, *s.shape), dtype=s.dtype)
            out_weight[idx].view(torch.uint8).copy_(w.contiguous().view(torch.uint8))
            if loader.native_moe:
                out_scale[idx].view(torch.uint8).copy_(s.contiguous().view(torch.uint8))
            else:
                scales.append(s)
            held_bytes += w.numel() * w.element_size() + s.numel() * s.element_size()
            del bundle, w, s
    merged_scale = (
        out_scale.flatten(0, 1)
        if loader.native_moe
        else merge_expert_scales(scales)
    )
    return rank, name, out_weight, merged_scale, held_bytes


class _ByteBudget:
    """Bound temporary bytes held by concurrently loading projections."""

    def __init__(self, capacity):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("byte budget must be positive")
        self.capacity = capacity
        self._used = 0
        self._condition = Condition()

    def acquire(self, amount):
        if type(amount) is not int or amount <= 0:
            raise ValueError("reserved bytes must be positive")
        if amount > self.capacity:
            raise ValueError(
                f"routed projection requires {amount} bytes; budget={self.capacity}")
        with self._condition:
            while self._used + amount > self.capacity:
                self._condition.wait()
            self._used += amount

    def release(self, amount):
        if type(amount) is not int or amount <= 0:
            raise ValueError("released bytes must be positive")
        with self._condition:
            if amount > self._used:
                raise ValueError("released bytes exceed reserved budget")
            self._used -= amount
            self._condition.notify_all()


def peak_rss_bytes():
    """Return the process high-water RSS where procfs exposes it."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _routed_projection_reservation(loader, layer_id, rank, ep_size, name):
    """Estimate the raw, packed and scale buffers held by one projection task."""
    count = loader.text["n_routed_experts"] // ep_size
    source_bytes = 0
    for expert in range(rank * count, (rank + 1) * count):
        weight_name = f"layers.{layer_id}.ffn.experts.{expert}.{name}.weight"
        ranges = loader._ranges(weight_name)
        spec = loader.specs[weight_name]
        source_bytes += math.prod(part.stop - part.start for part in ranges) * _BYTES[spec.dtype]
        if spec.dtype in ("F8_E4M3", "I8"):
            n_part, k_part = ranges
            divisor = 16 if spec.dtype == "I8" else 32
            scale_name = weight_name.removesuffix(".weight") + ".scale"
            scale_ranges = (
                n_part if spec.dtype == "I8" else slice(n_part.start // 32, n_part.stop // 32),
                slice(k_part.start // divisor, k_part.stop // divisor),
            )
            scale_spec = loader.specs[scale_name]
            source_bytes += math.prod(part.stop - part.start for part in scale_ranges) * _BYTES[scale_spec.dtype]
    # Match the existing conservative layer check: source bundles plus packed
    # weight and merged scale can be live at the same time in one task.
    return max(1, 3 * source_bytes)


def _supports_direct_routed(ranked_loaders, layer_id, ep_size) -> bool:
    """Return True when all selected ranks can use the direct I8 native MoE pread path."""
    for rank, loader in ranked_loaders:
        if not (
            loader.tp_size == 1
            and loader.native_moe
            and getattr(loader.store, "_direct_reads", False)
        ):
            return False
        count = loader.text["n_routed_experts"] // ep_size
        first_expert = rank * count
        for name in ("w1", "w2", "w3"):
            for expert in range(first_expert, first_expert + count):
                w_name = f"layers.{layer_id}.ffn.experts.{expert}.{name}.weight"
                spec = loader.specs.get(w_name)
                if spec is None or spec.dtype != "I8":
                    return False
    return True


def _prepare_direct_routed_jobs(ranked_loaders, layer_id, ep_size, max_bundle_bytes, *, target_workers):
    """Pre-resolve safetensors spans and preallocate per-rank routed expert outputs."""
    out_weights = {}
    out_scales = {}
    tasks = []
    open_fds: dict[Path, int] = {}
    routed_retained_bytes = 0
    for rank, loader in ranked_loaders:
        if loader.tp_size != 1:
            raise ValueError("direct native MoE loader requires tp_size == 1")
        for name in ("w1", "w2", "w3"):
            reservation = _routed_projection_reservation(loader, layer_id, rank, ep_size, name)
            if reservation > max_bundle_bytes:
                raise ValueError(
                    f"routed projection requires {reservation} bytes; budget={max_bundle_bytes}"
                )
            routed_retained_bytes += reservation // 3
    if routed_retained_bytes > max_bundle_bytes:
        raise ValueError("stacked layer weight budget exceeded")
    # Use a single session to resolve headers from cache (or parse once).
    first_loader = ranked_loaders[0][1]
    try:
        with first_loader.store.slice_session() as session:
            num_projs = len(ranked_loaders) * 3
            per_proj_splits = max(1, target_workers // max(1, num_projs))
            for rank, loader in ranked_loaders:
                count = loader.text["n_routed_experts"] // ep_size
                first_expert = rank * count
                for name in ("w1", "w2", "w3"):
                    is_w2 = name == "w2"
                    w0 = f"layers.{layer_id}.ffn.experts.{first_expert}.{name}.weight"
                    spec0 = loader.specs[w0]
                    if spec0.dtype != "I8":
                        raise ValueError("direct native MoE loader requires I8 FP4 routed weights")
                    n, half_k = spec0.shape
                    k = 2 * half_k
                    if n % 256 or k % 256:
                        raise ValueError("routed FP4 weights require complete 256x256 tiles")
                    out_w = torch.empty((count, n * half_k // 128, 128), dtype=torch.uint8)
                    out_s = torch.empty((count, k // 32, n), dtype=torch.float8_e8m0fnu)
                    out_weights[(rank, name)] = out_w
                    out_scales[(rank, name)] = out_s
                    out_w_np = out_w.numpy()
                    out_s_np = out_s.view(torch.uint8).numpy()
                    step = (count + per_proj_splits - 1) // per_proj_splits
                    for i0 in range(0, count, step):
                        i1 = min(i0 + step, count)
                        items = []
                        for idx in range(i0, i1):
                            expert = first_expert + idx
                            w_name = f"layers.{layer_id}.ffn.experts.{expert}.{name}.weight"
                            s_name = f"layers.{layer_id}.ffn.experts.{expert}.{name}.scale"
                            w_ranges = loader._ranges(w_name)
                            w_spec = loader.specs[w_name]
                            s_spec = loader.specs[s_name]
                            if w_spec.dtype != "I8" or w_spec.shape != (n, half_k):
                                raise ValueError(f"checkpoint shape/dtype mismatch: {w_name}")
                            if s_spec.dtype != "F8_E8M0" or s_spec.shape != (n, k // 32):
                                raise ValueError(f"checkpoint shape/dtype mismatch: {s_name}")
                            if w_ranges != (slice(0, n), slice(0, half_k)):
                                raise ValueError(
                                    f"direct native MoE loader requires unsharded weight slice: {w_name}"
                                )
                            s_ranges = (w_ranges[0], slice(w_ranges[1].start // 16, w_ranges[1].stop // 16))
                            loader._estimate([(w_name, w_ranges), (s_name, s_ranges)])
                            w_path = loader.store._slice_path(w_name, w_ranges, w_spec.shape)
                            s_path = loader.store._slice_path(s_name, s_ranges, s_spec.shape)
                            _, w_off, _, _ = session.tensor_span(
                                w_name, w_path, shape=w_spec.shape, dtype=w_spec.dtype,
                            )
                            _, s_off, _, _ = session.tensor_span(
                                s_name, s_path, shape=s_spec.shape, dtype=s_spec.dtype,
                            )
                            w_fd = open_fds.get(w_path)
                            if w_fd is None:
                                w_fd = os.open(w_path, os.O_RDONLY)
                                open_fds[w_path] = w_fd
                            s_fd = open_fds.get(s_path)
                            if s_fd is None:
                                s_fd = os.open(s_path, os.O_RDONLY)
                                open_fds[s_path] = s_fd
                            items.append((
                                idx, w_fd, w_off, n * half_k, w_name,
                                s_fd, s_off, n * (k // 32), s_name,
                            ))
                        tasks.append((items, n, half_k, is_w2, out_w_np, out_s_np))
    except BaseException:
        for fd in open_fds.values():
            os.close(fd)
        raise
    return out_weights, out_scales, tasks, open_fds, routed_retained_bytes


def _run_direct_routed_task(task):
    items, n, half_k, is_w2, out_w_np, out_s_np = task
    k = 2 * half_k
    w_buf = np.empty(n * half_k, dtype=np.uint8)
    s_buf = np.empty(n * (k // 32), dtype=np.uint8)
    s_2d = s_buf.reshape(n, k // 32)
    for idx, w_fd, w_off, w_len, w_name, s_fd, s_off, s_len, s_name in items:
        _pread_into_array(w_fd, w_buf, w_off, w_len, w_name)
        _pread_into_array(s_fd, s_buf, s_off, s_len, s_name)
        _pack_native_expert_weight_into(w_buf, out_w_np[idx], n=n, half_k=half_k, is_w2=is_w2)
        _pack_native_expert_scale_into(
            s_2d, out_s_np[idx], k=k, n=n, is_w2=is_w2, forbid_nonfinite=True, scale_name=s_name,
        )


def _load_layer_weights(model_dir, layer_id, topology, max_bundle_bytes, *, swa_only,
                        include_moe=True, loaders=None, parallel_experts=False, executor=None,
                        stack_ranks=True, ranks=None):
    if type(max_bundle_bytes) is not int or max_bundle_bytes <= 0:
        raise ValueError("max_bundle_bytes must be positive")
    attention, moe = [], []
    shared_bundles = {}
    held_bytes = 0
    routed_retained_bytes = 0
    if ranks is None:
        ranks = range(topology.world)
    if loaders is None:
        loaders = tuple(V41WeightLoader(
            model_dir, tp_size=topology.tp, tp_rank=rank % topology.tp,
            ep_size=topology.world, ep_rank=rank, max_load_bytes=512 << 20,
        ) for rank in ranks)
    if len(loaders) != len(ranks):
        raise ValueError("one V4.1 weight loader is required per selected EP rank")
    # A worker's only loader can own a nonzero physical EP rank.
    ranked_loaders = tuple(zip(ranks, loaders))
    model_path = Path(model_dir).resolve()
    for rank, loader in ranked_loaders:
        if (loader.model_dir != model_path or loader.tp_size != topology.tp
                or loader.tp_rank != rank % topology.tp or loader.ep_size != topology.world
                or loader.ep_rank != rank):
            raise ValueError("V4.1 weight loader placement does not match the layer topology")
        if type(layer_id) is not int or not 0 <= layer_id < loader.config.num_hidden_layers:
            raise ValueError("selected layer must be a backbone layer")
        ratio = loader.text["compress_ratios"][layer_id]
        if swa_only and ratio != 0:
            raise ValueError("selected layer must be a SWA backbone layer")
    if parallel_experts and (not include_moe or topology.world not in (4, 8)):
        raise ValueError("parallel expert packing requires a four- or eight-rank MoE layer")
    routed = None
    routed_futures = None
    local_pool = None
    direct_routed_fds: dict[Path, int] = {}
    direct_out_weights = None
    direct_out_scales = None
    try:
        if parallel_experts:
            routed = {rank: ({}, 0) for rank in ranks}
            use_direct_routed = (
                topology.tp == 1
                and _supports_direct_routed(ranked_loaders, layer_id, topology.world)
            )
            routed_futures = []
            if use_direct_routed:
                target_workers = min(24, len(ranked_loaders) * 6)
                (
                    direct_out_weights, direct_out_scales,
                    direct_tasks, direct_routed_fds, routed_retained_bytes,
                ) = _prepare_direct_routed_jobs(
                    ranked_loaders, layer_id, topology.world, max_bundle_bytes,
                    target_workers=target_workers,
                )
                active_pool = executor
                if active_pool is None:
                    local_pool = ThreadPoolExecutor(max_workers=target_workers)
                    active_pool = local_pool
                for task in direct_tasks:
                    routed_futures.append(active_pool.submit(_run_direct_routed_task, task))
            else:
                jobs = tuple((loader, layer_id, rank, topology.world, name,
                              _routed_projection_reservation(
                                  loader, layer_id, rank, topology.world, name))
                             for rank, loader in ranked_loaders for name in ("w1", "w2", "w3"))
                budget = _ByteBudget(max_bundle_bytes)
                routed_retained_bytes = sum(job[-1] // 3 for job in jobs)

                def load_routed(job):
                    loader, selected_layer, rank, ep_size, name, reservation = job
                    budget.acquire(reservation)
                    try:
                        return _load_routed_projection(loader, selected_layer, rank, ep_size, name)
                    finally:
                        budget.release(reservation)

                active_pool = executor
                if active_pool is None:
                    local_pool = ThreadPoolExecutor(max_workers=min(12, len(jobs)))
                    active_pool = local_pool
                for job in jobs:
                    routed_futures.append(active_pool.submit(load_routed, job))
        for rank, loader in ranked_loaders:
            prefix = f"layers.{layer_id}."
            a, m = {}, {}
            with loader.store.slice_session() as session:
                def load(name):
                    nonlocal held_bytes
                    key = (loader.tp_rank, name) if not name.startswith("ffn.experts.") else None
                    bundle = shared_bundles.get(key) if key is not None else None
                    if bundle is None:
                        bundle = loader.load(prefix + name, session=session)
                        if key is not None:
                            shared_bundles[key] = bundle
                    held_bytes += sum(t.numel() * t.element_size() for t in (bundle.weight, bundle.scale)
                                      if t is not None)
                    if 3 * held_bytes > max_bundle_bytes:
                        raise ValueError("stacked layer weight budget exceeded")
                    if routed_retained_bytes + 3 * held_bytes > max_bundle_bytes:
                        raise ValueError("stacked layer weight budget exceeded")
                    return bundle

                for target, source in {
                    "hc_attn_fn": "hc_attn_fn", "hc_attn_scale": "hc_attn_scale",
                    "hc_attn_base": "hc_attn_base", "attn_norm_weight": "attn_norm.weight",
                    "q_norm_weight": "attn.q_norm.weight", "kv_norm_weight": "attn.kv_norm.weight",
                    "attn_sink": "attn.attn_sink",
                }.items():
                    a[target] = load(source).weight
                for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                    bundle = load(f"attn.{name}.weight")
                    a[name] = bundle.weight
                    if bundle.scale is not None:
                        a[name + "_scale"] = bundle.scale
                if layer_id in loader.text["kv_source_layer_ids"]:
                    for target, source in {
                        "compressor_wkv": "attn.compressor.wkv.weight",
                        "compressor_norm_weight": "attn.compressor.norm.weight",
                        "index_wk": "attn.indexer.wk.weight",
                        "index_norm_weight": "attn.indexer.k_norm.weight",
                    }.items():
                        a[target] = load(source).weight
                    if ratio == 2:
                        a["compressor_wgate"] = load("attn.compressor.wgate.weight").weight
                if layer_id in loader.text["index_source_layer_ids"]:
                    bundle = load("attn.indexer.wq_b.weight")
                    a["index_wq_b"], a["index_wq_b_scale"] = bundle.weight, bundle.scale
                    a["index_weights_proj"] = load("attn.indexer.weights_proj.weight").weight
                attention.append(a)
                if not include_moe:
                    continue
                for target, source in {
                    "hc_ffn_fn": "hc_ffn_fn", "hc_ffn_scale": "hc_ffn_scale", "hc_ffn_base": "hc_ffn_base",
                    "norm_weight": "ffn_norm.weight", "gate_weight": "ffn.gate.weight",
                    "correction_bias": "ffn.gate.bias",
                }.items():
                    m[target] = load(source).weight
                for name in ("w1", "w2", "w3"):
                    bundle = load(f"ffn.shared_experts.{name}.weight")
                    m["shared_" + name], m["shared_" + name + "_scale"] = bundle.weight, bundle.scale
                    if routed is None:
                        count = loader.text["n_routed_experts"] // topology.world
                        bundles = [load(f"ffn.experts.{expert}.{name}.weight")
                                   for expert in range(rank * count, (rank + 1) * count)]
                        m["routed_" + name] = stack_bytes([b.weight for b in bundles])
                        m["routed_" + name + "_scale"] = stack_expert_scales(
                            [b.scale for b in bundles], native_moe=loader.native_moe,
                        )
                        del bundles
                moe.append(m)
        if routed_futures is not None:
            if direct_out_weights is not None:
                for future in routed_futures:
                    future.result()
                for rank, m in zip(ranks, moe, strict=True):
                    for name in ("w1", "w2", "w3"):
                        m["routed_" + name] = direct_out_weights[(rank, name)]
                        m["routed_" + name + "_scale"] = direct_out_scales[(rank, name)].flatten(0, 1)
            else:
                for future in routed_futures:
                    rank, name, weight, scale, held = future.result()
                    fields, prior = routed[rank]
                    fields["routed_" + name] = weight
                    fields["routed_" + name + "_scale"] = scale
                    routed[rank] = fields, prior + held
                for rank, m in zip(ranks, moe, strict=True):
                    packed, _retained = routed[rank]
                    for name in ("w1", "w2", "w3"):
                        m["routed_" + name] = packed["routed_" + name]
                        m["routed_" + name + "_scale"] = packed["routed_" + name + "_scale"]
    finally:
        if routed_futures is not None:
            for future in routed_futures:
                future.cancel()
            for future in routed_futures:
                try:
                    future.result()
                except BaseException:
                    pass
        for fd in direct_routed_fds.values():
            os.close(fd)
        if local_pool is not None:
            local_pool.shutdown(wait=True)
    if len(ranks) == 1 and topology.world > 1:
        # A single physical rank needs the rank axis but no second copy of its weights.
        def local_row(row):
            return {name: value.contiguous().unsqueeze(0) for name, value in row.items()}

        return local_row(attention[0]), local_row(moe[0]) if moe else {}
    return ({name: _pack_rank_values([r[name] for r in attention], stack_ranks=stack_ranks) for name in attention[0]},
            {name: _pack_rank_values([r[name] for r in moe], stack_ranks=stack_ranks) for name in moe[0]} if moe else {})


# decode_weights
_ATTENTION = {
    "hc_attn_fn": "hc_attn_fn", "hc_attn_scale": "hc_attn_scale",
    "hc_attn_base": "hc_attn_base", "attn_norm_weight": "attn_norm_weight",
    "wq_a": "wq_a", "wq_a_scale": "wq_a_scale", "q_norm_weight": "q_norm_weight",
    "wq_b": "wq_b", "wq_b_scale": "wq_b_scale", "wkv": "wkv",
    "wkv_scale": "wkv_scale", "kv_norm_weight": "kv_norm_weight",
    "attn_sink": "attn_sink", "wo_a": "wo_a", "wo_a_scale": "wo_a_scale", "wo_b": "wo_b",
    "wo_b_scale": "wo_b_scale",
}
_MOE = {
    "hc_ffn_fn": "hc_ffn_fn", "hc_ffn_scale": "hc_ffn_scale",
    "hc_ffn_base": "hc_ffn_base", "ffn_norm_weight": "norm_weight",
    "gate_weight": "gate_weight", "correction_bias": "correction_bias",
    "routed_w1": "routed_w1", "routed_w1_scale": "routed_w1_scale",
    "routed_w2": "routed_w2", "routed_w2_scale": "routed_w2_scale",
    "routed_w3": "routed_w3", "routed_w3_scale": "routed_w3_scale",
    "shared_w1": "shared_w1", "shared_w1_scale": "shared_w1_scale",
    "shared_w2": "shared_w2", "shared_w2_scale": "shared_w2_scale",
    "shared_w3": "shared_w3", "shared_w3_scale": "shared_w3_scale",
}


@dataclass(frozen=True)
class DecodeWeightSlice:
    """One EP-stacked payload and its destination slot in the decode ABI."""

    name: str
    slot: int
    value: torch.Tensor | _RankTensorGroup


def _qkv_replicated_across_ranks(tensors: tuple[torch.Tensor | _RankTensorGroup, ...]) -> bool:
    """Return whether every EP-stacked QKV tensor is identical across ranks (TP1)."""
    world = int(tensors[0].shape[0])
    if world <= 1:
        return True
    if all(isinstance(t, torch.Tensor) and t.stride(0) == 0 for t in tensors):
        return True
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.stride(0) == 0:
            continue
        first = tensor[0].view(torch.uint8)
        for rank in range(1, world):
            if not torch.equal(first, tensor[rank].view(torch.uint8)):
                return False
    return True


def _pack_stacked_qkv_layer(attention, *, indexed: bool = False) -> torch.Tensor:
    """Pack one EP-stacked layer of decode QKV weights into [world, bytes] uint8."""
    world = int(attention["wq_a"].shape[0])
    keys = ("wq_a", "wq_a_scale", "wq_b", "wq_b_scale", "wkv", "wkv_scale", "q_norm_weight")
    if indexed:
        keys = (*keys, "index_wq_b", "index_wq_b_scale")
    stacked = tuple(attention[k] for k in keys)
    if world > 1 and _qkv_replicated_across_ranks(stacked):
        packed0 = pack_qkv_proj_weights(*(t[0] for t in stacked))
        return packed0.unsqueeze(0).expand(world, -1)
    rows = [pack_qkv_proj_weights(*(t[rank] for t in stacked)) for rank in range(world)]
    return torch.stack(rows, dim=0).contiguous()


def bind_decode_layer_weights(layer, attention, moe, *, kv_sources, index_sources, c2a_sources):
    """Map one loaded layer to the lib's layer/source axes without copying data."""
    if not attention or not moe:
        raise ValueError("decode requires complete Attention and packed-FP4 MoE weights")
    result = [DecodeWeightSlice(target, layer.layer_id, attention[source])
              for target, source in _ATTENTION.items()]
    result += [DecodeWeightSlice(target, layer.layer_id, moe[source])
               for target, source in _MOE.items()]
    if layer.layer_id in kv_sources:
        kv_slot = kv_sources.index(layer.layer_id)
        result.append(DecodeWeightSlice("compressor_norm_weight", kv_slot,
                                        attention["compressor_norm_weight"]))
        if layer.mode == "c2a_full":
            slot = c2a_sources.index(layer.layer_id)
            result.extend((
                DecodeWeightSlice("c2a_compressor_wkv", slot, attention["compressor_wkv"]),
                DecodeWeightSlice("c2a_compressor_wgate", slot, attention["compressor_wgate"]),
            ))
        elif layer.mode == "c1a_full":
            result.append(DecodeWeightSlice("c1a_compressor_wkv", 0, attention["compressor_wkv"]))
        else:
            raise ValueError("decode KV source must be a C1A/C2A Full layer")
        # The decode ABI reserves eight slots, but only the four KV producers
        # have index-key and key-norm checkpoint weights.
        index_slot = index_sources.index(layer.layer_id)
        result.extend((
            DecodeWeightSlice("index_wk", index_slot, attention["index_wk"]),
            DecodeWeightSlice("index_norm_weight", index_slot, attention["index_norm_weight"]),
        ))
    if layer.layer_id in index_sources:
        slot = index_sources.index(layer.layer_id)
        result.extend((
            DecodeWeightSlice("index_wq_b", slot, attention["index_wq_b"]),
            DecodeWeightSlice("index_wq_b_scale", slot, attention["index_wq_b_scale"]),
            DecodeWeightSlice("index_weights_proj", slot, attention["index_weights_proj"]),
            DecodeWeightSlice("wqkv_indexed", slot, _pack_stacked_qkv_layer(attention, indexed=True)),
        ))
    else:
        qkv_slot = layer.layer_id - sum(1 for src in index_sources if src < layer.layer_id)
        result.append(DecodeWeightSlice("wqkv", qkv_slot, _pack_stacked_qkv_layer(attention, indexed=False)))
    return tuple(result)


def iter_decode_weight_slices(model_dir, topology, *, max_bundle_bytes=32 << 30,
                              parallel_experts=False, native_moe=False, stack_ranks=True, ep_rank=None):
    """Yield one layer at a time in checkpoint order for bounded staging.

    By default each slice contains every EP rank. With ep_rank, load only
    that physical rank's experts and keep a size-one leading rank axis.
    The checkpoint index must still list the experts for every rank.
    """
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    layers = plan_layers(raw)
    if (len(layers) != 40 or topology.tp != 1
            or topology.dp not in (4, 8) or topology.world != topology.dp):
        raise ValueError("V4.1 requires the 40-layer TP1/DP4/EP4 or TP1/DP8/EP8 schedule")
    if ep_rank is not None and (type(ep_rank) is not int or not 0 <= ep_rank < topology.world):
        raise ValueError(f"EP rank must be in [0, {topology.world})")
    ranks = range(topology.world) if ep_rank is None else (ep_rank,)
    text = raw["text_config"]
    kv_sources = tuple(text["kv_source_layer_ids"])
    index_sources = tuple(text["index_source_layer_ids"])
    c2a_sources = tuple(layer.layer_id for layer in layers if layer.mode == "c2a_full")
    if len(kv_sources) != 4 or len(index_sources) != 8 or len(c2a_sources) != 3:
        raise ValueError("lib decode_fwd source axes disagree with the checkpoint schedule")
    loaders = tuple(V41WeightLoader(
        model_dir, tp_size=topology.tp, tp_rank=rank % topology.tp,
        ep_size=topology.world, ep_rank=rank, max_load_bytes=512 << 20,
        native_moe=native_moe,
    ) for rank in ranks)
    pool = ThreadPoolExecutor(max_workers=min(24, len(ranks) * 6)) if parallel_experts else None
    try:
        for layer in layers:
            attention, moe = _load_layer_weights(
                model_dir, layer.layer_id, topology, max_bundle_bytes, swa_only=False,
                loaders=loaders, parallel_experts=parallel_experts, executor=pool, ranks=ranks,
                stack_ranks=stack_ranks,
            )
            slices = bind_decode_layer_weights(
                layer, attention, moe, kv_sources=kv_sources, index_sources=index_sources,
                c2a_sources=c2a_sources,
            )
            yield from slices
            del attention, moe, slices
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    # decode_fwd reserves one key/norm slot per index source, although only KV
    # producers have these checkpoint tensors. The trailing four slots are not
    # read by the current graph; initialize them deterministically nonetheless.
    head_dim = text["head_dim"]
    index_dim = text["index_head_dim"]
    for slot in range(len(kv_sources), len(index_sources)):
        yield DecodeWeightSlice("index_wk", slot,
                                torch.zeros((len(ranks), head_dim, index_dim), dtype=torch.bfloat16))
        yield DecodeWeightSlice("index_norm_weight", slot,
                                torch.zeros((len(ranks), index_dim), dtype=torch.bfloat16))


# decode_weight_resources
_FLAT_LAYER = frozenset({
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight", "wq_a_scale",
    "q_norm_weight", "wq_b_scale", "wkv_scale", "kv_norm_weight", "attn_sink",
    "wo_a", "wo_a_scale", "wo_b_scale", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
    "ffn_norm_weight", "gate_weight", "correction_bias", "routed_w1",
    "routed_w1_scale", "routed_w2", "routed_w2_scale", "routed_w3",
    "routed_w3_scale", "shared_w1_scale", "shared_w2_scale", "shared_w3_scale",
})
_AXIS_LAYER = frozenset({
    "wq_a", "wq_b", "wkv", "wo_b", "shared_w1", "shared_w2", "shared_w3",
})
_FLAT_KV = frozenset({"compressor_norm_weight"})
_FLAT_INDEX = frozenset({"index_norm_weight", "index_wq_b_scale"})
_AXIS_INDEX = frozenset({"index_wk", "index_wq_b", "index_weights_proj"})
_AXIS_C2A = frozenset({"c2a_compressor_wkv", "c2a_compressor_wgate"})
_AXIS_QKV = frozenset({"wqkv"})
_AXIS_INDEX_QKV = frozenset({"wqkv_indexed"})
_PACKED_QKV_FIELDS = _AXIS_QKV | _AXIS_INDEX_QKV
_UNPACKED_QKV_FIELDS = frozenset({
    "wq_a", "wq_a_scale", "q_norm_weight", "wq_b", "wq_b_scale",
    "wkv", "wkv_scale", "index_wq_b", "index_wq_b_scale",
})
_SINGLE = frozenset({"c1a_compressor_wkv"})
_ALL = (_FLAT_LAYER | _AXIS_LAYER | _FLAT_KV | _FLAT_INDEX |
        _AXIS_INDEX | _AXIS_C2A | _SINGLE | _PACKED_QKV_FIELDS)
_DECODE_WEIGHT_FIELDS = _ALL - _UNPACKED_QKV_FIELDS
_PREFILL_WEIGHT_FIELDS = _ALL - _PACKED_QKV_FIELDS
_LAYER_ABI_ALIASES = {
    "c2a_compressor_wkv": "compressor_wkv",
    "c2a_compressor_wgate": "compressor_wgate",
}


def _destination_shape(layout, name, source_shape):
    if len(source_shape) < 2 or source_shape[0] != layout.world or any(dim <= 0 for dim in source_shape):
        raise ValueError("decode weight geometry requires nonempty EP-stacked slices")
    slots = layout.slots(name)
    if name in _SINGLE:
        return tuple(source_shape)
    # The executable layer ABI borrows one slot at a time. Slot-major storage
    # keeps each [world, ...] view contiguous for the resident upload.
    return (slots, *source_shape)




@dataclass(frozen=True)
class DecodeWeightLayout:
    layers: int
    kv_sources: int
    index_sources: int
    c2a_sources: int
    world: int = 8
    tp_size: int = 1
    native_moe: bool = False

    @classmethod
    def from_lib(cls, abi, *, tp_size=None):
        # V4.1 decode_fwd is TP1 by contract and intentionally does not
        # export TP_SIZE. Keep the loader compatible with that ABI while
        # honoring an explicit value from future lib revisions.
        if tp_size is None:
            tp_size = int(getattr(abi, "TP_SIZE", 1))
        return cls(abi.N_LAYERS, abi.KV_SOURCE_COUNT, abi.INDEX_SOURCE_COUNT,
                   abi.C2A_SOURCE_COUNT, abi.EP_SIZE, tp_size, hasattr(abi, "WEIGHT_PANEL_BYTES"))

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (
            self.layers, self.kv_sources, self.index_sources, self.c2a_sources,
            self.world, self.tp_size,
        )):
            raise ValueError("decode weight dimensions must be positive integers")
        if self.world % self.tp_size:
            raise ValueError("decode weight world size must be divisible by TP size")

    def slots(self, name):
        if name in _FLAT_LAYER | _AXIS_LAYER:
            return self.layers
        if name in _AXIS_QKV:
            return max(1, self.layers - self.index_sources)
        if name in _AXIS_INDEX_QKV:
            return self.index_sources
        if name in _FLAT_KV:
            return self.kv_sources
        if name in _FLAT_INDEX | _AXIS_INDEX:
            return self.index_sources
        if name in _AXIS_C2A:
            return self.c2a_sources
        if name in _SINGLE:
            return 1
        raise ValueError(f"unknown decode weight ABI field: {name}")


class DecodeWeightBank:
    """Shared host tensors created before the persistent worker forks.

    One slot is written exactly once. Float8 and packed FP4 tensors are copied
    through byte views so no arithmetic conversion can change payload bits.
    """

    def __init__(self, layout: DecodeWeightLayout, *, max_host_bytes=350 << 30):
        if type(max_host_bytes) is not int or max_host_bytes <= 0:
            raise ValueError("decode host weight budget must be positive")
        self.layout = layout
        self.max_host_bytes = max_host_bytes
        self.allocated_bytes = 0
        self.tensors = {}
        self._seen = set()
        self.prepacked = False
        self.rank_major_uploads = {}

    def iter_slices(self):
        for name, host in self.tensors.items():
            for slot in range(self.layout.slots(name)):
                yield DecodeWeightSlice(name, slot, host if name in _SINGLE else host[slot])

    def preallocate(self, first_layer):
        """Allocate the first layer's shared fields concurrently after validating their geometry."""
        if self.tensors or self._seen:
            raise ValueError("decode weight bank has already started staging")
        fields = {}
        total = 0
        for item in first_layer:
            if not isinstance(item, DecodeWeightSlice) or item.name not in _ALL:
                raise ValueError("unknown decode weight slice")
            value = item.value
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or not (value.is_contiguous() or _is_replicated_view(value))):
                raise ValueError("decode weight slice must be contiguous CPU EP-stacked data")
            if item.name in fields:
                raise ValueError("duplicate decode weight field in first layer")
            if type(item.slot) is not int or not 0 <= item.slot < self.layout.slots(item.name):
                raise ValueError("decode weight slot is outside its source axis")
            shape = _destination_shape(self.layout, item.name, value.shape)
            size = value.element_size() * torch.Size(shape).numel()
            total += size
            if total > self.max_host_bytes:
                raise MemoryError("decode weight bank exceeds the shared host budget")
            fields[item.name] = (shape, value.dtype)

        def allocate(field):
            shape, dtype = field
            return torch.empty(shape, dtype=dtype).share_memory_()

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            tensors = list(executor.map(allocate, fields.values()))
        elapsed = time.perf_counter() - started
        self.tensors = dict(zip(fields, tensors))
        self.allocated_bytes = total
        _LOG.info("V4.1 shared weight bank preallocation %.2fs", elapsed)


    def append(self, item: DecodeWeightSlice):
        if not isinstance(item, DecodeWeightSlice) or item.name not in _ALL:
            raise ValueError("unknown decode weight slice")
        value = item.value
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or not (value.is_contiguous() or _is_replicated_view(value))):
            raise ValueError("decode weight slice must be contiguous CPU EP-stacked data")
        slots = self.layout.slots(item.name)
        if type(item.slot) is not int or not 0 <= item.slot < slots:
            raise ValueError("decode weight slot is outside its source axis")
        key = (item.name, item.slot)
        if key in self._seen:
            raise ValueError("duplicate decode weight slot")
        shape = _destination_shape(self.layout, item.name, value.shape)
        destination = self.tensors.get(item.name)
        if destination is None:
            size = value.element_size() * torch.Size(shape).numel()
            if size > self.max_host_bytes - self.allocated_bytes:
                raise MemoryError("decode weight bank exceeds the shared host budget")
            destination = torch.empty(shape, dtype=value.dtype).share_memory_()
            self.tensors[item.name] = destination
            self.allocated_bytes += size
        if destination.dtype != value.dtype or tuple(destination.shape) != shape:
            raise ValueError("decode weight slices disagree on shape or dtype")
        target = destination if item.name in _SINGLE else destination[item.slot]
        if _is_replicated_view(value):
            src = value[0].view(torch.uint8).unsqueeze(0).expand_as(target.view(torch.uint8))
            target.view(torch.uint8).copy_(src)
        else:
            target.view(torch.uint8).copy_(value.view(torch.uint8))
        self._seen.add(key)

    def finish(self, parameter_names):
        expected = {(name, slot) for name in _ALL for slot in range(self.layout.slots(name))}
        missing = expected - self._seen
        if missing:
            name, slot = sorted(missing)[0]
            raise ValueError(f"decode weight bank is missing {name}[{slot}]")
        self.validate_abi(parameter_names)
        return self.tensors

    @staticmethod
    def validate_abi(parameter_names):
        names = set(parameter_names)
        required = _DECODE_WEIGHT_FIELDS if "wqkv" in names else _PREFILL_WEIGHT_FIELDS
        absent = {name for name in required
                  if name not in names and _LAYER_ABI_ALIASES.get(name) not in names}
        if absent:
            raise ValueError("lib decode ABI omits checkpoint weight fields: " + ", ".join(sorted(absent)))




class ResidentFullDecodeWeights:
    """Upload contiguous per-rank banks and alias their layer slices for prefill."""

    _PARALLEL_COPY_MIN_BYTES = 64 << 10

    def __init__(self, worker, layout, parameter_names, slices):
        from pypto.runtime import StackedDeviceTensor

        DecodeWeightBank.validate_abi(parameter_names)
        self.worker = worker
        self.layout = layout
        self.tensors = {}
        self._full = {}
        self._slot_shapes = {}
        self._stacked_tensor = StackedDeviceTensor
        pending = {name: set(range(layout.slots(name))) for name in _ALL}
        copy_pool = ThreadPoolExecutor(max_workers=layout.world) if layout.world > 1 else None
        try:
            for item in slices:
                self._upload_slice(item, pending, copy_pool=copy_pool)
            missing = {name: sorted(slots) for name, slots in pending.items() if slots}
            if missing:
                raise ValueError(f"decode weight upload is missing slots: {missing}")
            self.layout_names = tuple(self._full)
        except BaseException:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)
            self.close()
            raise
        finally:
            if copy_pool is not None:
                copy_pool.shutdown(wait=True)

    def _upload_slice(self, item, pending, *, copy_pool=None):
        name, slot, host = item.name, item.slot, item.value
        if slot not in pending.get(name, ()):
            raise ValueError(f"unexpected or duplicate decode weight slice {name}[{slot}]")
        is_rank_group = isinstance(host, _RankTensorGroup)
        if is_rank_group:
            if any(shard.device.type != "cpu" or not shard.is_contiguous() for shard in host.shards):
                raise ValueError(f"{name} weight slice must be contiguous CPU data")
        elif host.device.type != "cpu" or not (host.is_contiguous() or _is_replicated_view(host)):
            raise ValueError(f"{name} weight slice must be contiguous CPU data")
        if host.ndim < 2 or host.shape[0] != self.layout.world:
            raise ValueError(f"{name} weight slice has the wrong rank axis")
        if name in _SINGLE:
            if not is_rank_group and host.is_contiguous():
                self._full[name] = self.worker.alloc_stacked_tensor(host)
            else:
                slot_shape = tuple(host.shape[1:])
                ranks = range(self.layout.world)
                shards = []
                try:
                    for rank in ranks:
                        shards.append(self.worker.alloc_tensor(slot_shape, host.dtype, worker_id=rank))
                    target = self._stacked_tensor(shards, (self.layout.world, *slot_shape), ranks)
                    self._full[name] = target
                except BaseException:
                    for rank, shard in enumerate(shards):
                        self.worker.free_tensor(shard, worker_id=rank)
                    raise
                slot_bytes = host[0].nbytes
                for rank, shard in enumerate(target.shards):
                    self.worker.copy_to(
                        shard.data_ptr, host[rank].data_ptr(), slot_bytes,
                        dst_offset=0, worker_id=rank,
                    )
        else:
            slot_shape = tuple(host.shape[1:])
            if name not in self._full:
                slots = self.layout.slots(name)
                full_shape = ((slots * slot_shape[0], *slot_shape[1:]) if name in
                              (_FLAT_LAYER | _FLAT_KV | _FLAT_INDEX) else (slots, *slot_shape))
                ranks = range(self.layout.world)
                shards = []
                try:
                    for rank in ranks:
                        shards.append(self.worker.alloc_tensor(full_shape, host.dtype, worker_id=rank))
                    self._full[name] = self._stacked_tensor(shards, (self.layout.world, *full_shape), ranks)
                except BaseException:
                    for rank, shard in enumerate(shards):
                        self.worker.free_tensor(shard, worker_id=rank)
                    raise
                self._slot_shapes[name] = slot_shape
            target = self._full[name]
            if self._slot_shapes[name] != slot_shape or target.shards[0].dtype != host.dtype:
                raise ValueError(f"{name} weight slices disagree on shape or dtype")
            slot_bytes = host[0].nbytes
            dst_offset = slot * slot_bytes
            if copy_pool is not None and slot_bytes >= self._PARALLEL_COPY_MIN_BYTES:
                def _copy_rank(rank_and_shard):
                    rank, shard = rank_and_shard
                    self.worker.copy_to(
                        shard.data_ptr, host[rank].data_ptr(), slot_bytes,
                        dst_offset=dst_offset, worker_id=rank,
                    )

                for _ in copy_pool.map(_copy_rank, enumerate(target.shards)):
                    pass
            else:
                for rank, shard in enumerate(target.shards):
                    self.worker.copy_to(
                        shard.data_ptr, host[rank].data_ptr(), slot_bytes,
                        dst_offset=dst_offset, worker_id=rank,
                    )
        pending[name].remove(slot)

    def full(self, name):
        return self._full[name]

    def view(self, name, slot):
        if name in _SINGLE:
            if slot != 0:
                raise ValueError("single weight has only slot zero")
            return self._full[name]
        slots = self.layout.slots(name)
        if type(slot) is not int or not 0 <= slot < slots:
            raise ValueError("decode weight view slot is outside its source axis")
        base = self._full[name]
        shape = self._slot_shapes[name]
        slot_bytes = math.prod(shape) * torch.empty((), dtype=base.dtype).element_size()
        shards = tuple(self.worker.view_tensor(shard, shape, byte_offset=slot * slot_bytes,
                                               worker_id=rank)
                       for rank, shard in enumerate(base.shards))
        return self._stacked_tensor(shards, (self.layout.world, *shape), base.worker_ids)

    def close(self):
        for tensor in reversed(tuple(getattr(self, "_full", {}).values())):
            self.worker.free_stacked_tensor(tensor)
        self._full.clear()
        self.tensors.clear()


# weight_sidecar
_LOG = logging.getLogger(__name__)
_FORMAT = "pypto-deepseek-v41-decode-slot-major-v3"
_FLOAT8 = {"float8_e4m3fn": torch.float8_e4m3fn,
           "float8_e8m0fnu": torch.float8_e8m0fnu}


def sidecar_path(model_dir):
    override = os.environ.get("PYPTO_V41_PREPACKED_WEIGHTS")
    return Path(override) if override else Path(model_dir) / "pypto-deepseek-v41-decode-r8.safetensors"


def source_fingerprint(model_dir, layout):
    model_dir = Path(model_dir)
    config = (model_dir / "config.json").read_bytes()
    index = (model_dir / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index)["weight_map"]
    source_files = []
    for filename in sorted(set(weight_map.values())):
        source = (model_dir / filename).stat()
        source_files.append((filename, source.st_size, source.st_mtime_ns))
    layout_fields = asdict(layout)
    if not layout.native_moe:
        layout_fields.pop("native_moe")
    payload = json.dumps({
        "format": _FORMAT,
        "layout": layout_fields,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "index_sha256": hashlib.sha256(index).hexdigest(),
        "source_files": source_files,
    }, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def load_prepacked_bank(model_dir, layout, parameter_names, *, path=None):
    path = sidecar_path(model_dir) if path is None else Path(path)
    if not path.is_file():
        return None
    from safetensors import safe_open

    fd = os.open(path, os.O_RDONLY)
    try:
        residency = _sample_file_page_cache_residency(fd, path)
        _LOG.info("V4.1 weight sidecar page-cache residency: %s",
                  "unknown" if residency is None else f"{100 * residency:.1f}%")
        with safe_open(f"/proc/self/fd/{fd}", framework="pt", device="cpu") as reader:
            metadata = reader.metadata() or {}
            if metadata.get("format") != _FORMAT or metadata.get("source_fingerprint") != source_fingerprint(
                    model_dir, layout):
                _LOG.warning("Ignoring stale/legacy V4.1 weight sidecar %s (expected format %s)",
                             path, _FORMAT)
                return None
            names = frozenset(reader.keys())
            if names != _ALL:
                _LOG.warning("Ignoring V4.1 weight sidecar with incompatible fields: %s", path)
                return None
            float8_fields = json.loads(metadata.get("float8_fields", "{}"))
            if any(name not in _ALL or dtype not in _FLOAT8 for name, dtype in float8_fields.items()):
                raise ValueError("V4.1 weight sidecar has invalid float8 metadata")
            for name in _ALL:
                source = reader.get_slice(name)
                shape = tuple(source.get_shape())
                if (shape[0] != (layout.world if name in _SINGLE else layout.slots(name))
                        or (name not in _SINGLE and (len(shape) < 3 or shape[1] != layout.world))):
                    raise ValueError(f"V4.1 sidecar weight has invalid rank/slot shape: {name}")
                if name in float8_fields and source.get_dtype() != "U8":
                    raise ValueError(f"V4.1 sidecar float8 weight is not byte-backed: {name}")
        tensors = _map_shared_prepacked_tensors(fd, _ALL)
        for name, dtype in float8_fields.items():
            tensors[name] = tensors[name].view(_FLOAT8[dtype])
        if tensors["gate_weight"].dtype != torch.bfloat16:
            raise ValueError("V4.1 sidecar router weights must be BF16")
        if tensors["wo_a_scale"].dtype != torch.int16 or tensors["wo_b_scale"].dtype != torch.int16:
            raise ValueError("V4.1 sidecar o_proj scales must be INT16")
        bank = DecodeWeightBank(layout)
        bank.tensors = tensors
        bank.allocated_bytes = sum(value.numel() * value.element_size() for value in tensors.values())
        bank._seen = {(name, slot) for name in _ALL for slot in range(layout.slots(name))}
        bank.prepacked = True
        bank.finish(parameter_names)
        _LOG.info("Mapped prepacked V4.1 weight bank: %.1f GiB from %s",
                  bank.allocated_bytes / (1 << 30), path)
        return bank
    finally:
        os.close(fd)
