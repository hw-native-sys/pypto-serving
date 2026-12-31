# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""W8A8 checkpoint reader and resident weight sharding for DeepSeek V4.1 A3."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import torch


@dataclass(frozen=True)
class V41A3ModelDims:
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    sliding_window: int = 128
    n_routed_experts: int = 384
    moe_intermediate_size: int = 2304
    hc_mult: int = 4
    hc_dim: int = 20480
    mix_hc: int = 24
    vocab_size: int = 129280
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    compress_ratios: tuple[int, ...] = (
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    )
    index_n_heads: int = 32
    index_head_dim: int = 128
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_compressed_vocab_size: int = 99092
    engram_vocab_size: int = 16000000
    engram_pad_token_id: int = 2
    swa_layer_count: int = 2
    shared_nz_panel: int = 64


V41_A3_DEFAULTS = V41A3ModelDims()
ENGRAM_K = (
    (V41_A3_DEFAULTS.engram_max_ngram_size - 1)
    * V41_A3_DEFAULTS.engram_n_heads
    * V41_A3_DEFAULTS.engram_head_dim
)
KV_OUT = (V41_A3_DEFAULTS.hc_mult + 1) * V41_A3_DEFAULTS.hidden_size
A3_EP_SIZE = 16  # DeepSeek-V4.1 A3 W8A8 currently supports EP=16 topologies (TP1/2/4).
ENGRAM_SHARD_ROWS = (max(V41_A3_DEFAULTS.engram_num_embeddings) + A3_EP_SIZE - 1) // A3_EP_SIZE
_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "I8": torch.int8, "F8_E8M0": torch.uint8}


_SUPPORTED_QUANT_TYPES = frozenset({"W8A8_DYNAMIC", "W4A8_DYNAMIC"})


@dataclass(frozen=True)
class AttentionFormat:
    """Attention and routed expert precision recorded by Ascend W8A8/W4A8 exporters."""

    input_dtype: str = "I8"
    rms_norm_eps: float = 1e-6
    routed_weight_dtype: str = "I8"

    @classmethod
    def from_metadata(cls, config: dict, description: dict) -> AttentionFormat:
        quant = config.get("quantization_config", {})
        declarations = {
            v
            for v in (quant.get("model_quant_type"), description.get("model_quant_type"))
            if v is not None
        }
        if (
            quant.get("quant_method") != "ascend"
            or len(declarations) != 1
            or not declarations.issubset(_SUPPORTED_QUANT_TYPES)
        ):
            raise ValueError("checkpoint must use Ascend W8A8_DYNAMIC or W4A8_DYNAMIC quantization")
        text = config["text_config"]
        num_layers = int(text["num_hidden_layers"])
        routed_entries = {
            k: v
            for k, v in description.items()
            if k.startswith("layers.") and ".ffn.experts." in k and k.endswith(".weight")
        }
        routed_formats = set(routed_entries.values())
        if not routed_entries:
            if declarations == {"W4A8_DYNAMIC"}:
                raise ValueError(
                    "W4A8_DYNAMIC checkpoint requires per-expert quantization entries in "
                    "quant_model_description.json"
                )
            routed_weight_dtype = "I8"
        else:
            if routed_formats == {"W4A8_DYNAMIC"}:
                routed_weight_dtype = "I4"
            elif routed_formats == {"W8A8_DYNAMIC"}:
                if declarations == {"W4A8_DYNAMIC"}:
                    raise ValueError(
                        "W4A8_DYNAMIC checkpoint cannot declare all routed experts as W8A8_DYNAMIC"
                    )
                routed_weight_dtype = "I8"
            else:
                raise ValueError(
                    "inconsistent routed expert quantization in checkpoint description: "
                    f"{sorted(str(x) for x in routed_formats)}"
                )
            by_layer: dict[int, set[tuple[int, str]]] = {layer: set() for layer in range(num_layers)}
            for key in routed_entries:
                parts = key.split(".")
                if (
                    len(parts) != 7
                    or not parts[1].isdigit()
                    or parts[2] != "ffn"
                    or parts[3] != "experts"
                    or not parts[4].isdigit()
                    or parts[5] not in ("w1", "w2", "w3")
                ):
                    raise ValueError(f"invalid routed expert quantization key: {key}")
                layer_idx = int(parts[1])
                if layer_idx not in by_layer:
                    raise ValueError(f"routed expert layer out of range [0, {num_layers}): {key}")
                by_layer[layer_idx].add((int(parts[4]), parts[5]))
            if "n_routed_experts" in text:
                expected_slots = {
                    (expert, proj)
                    for expert in range(int(text["n_routed_experts"]))
                    for proj in ("w1", "w2", "w3")
                }
            else:
                experts_seen = {expert for slots in by_layer.values() for expert, _proj in slots}
                expected_slots = {(expert, proj) for expert in experts_seen for proj in ("w1", "w2", "w3")}
            if not expected_slots or any(by_layer[layer] != expected_slots for layer in range(num_layers)):
                raise ValueError(
                    "incomplete per-layer routed expert quantization entries in checkpoint description"
                )
        formats = {
            description.get(f"layers.{layer}.attn.{name}.weight")
            for layer in range(text["num_hidden_layers"])
            for name in ("wq_a", "wkv")
        }
        if formats in ({"W8A8_DYNAMIC"}, {None}):
            return cls(routed_weight_dtype=routed_weight_dtype)
        if formats != {"FLOAT"}:
            raise ValueError("inconsistent Q-A/KV quantization in checkpoint description")
        eps = text["rms_norm_eps"]
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("invalid checkpoint RMSNorm epsilon")
        return cls("BF16", float(eps), routed_weight_dtype=routed_weight_dtype)

    @classmethod
    def read(cls, root: str | Path) -> AttentionFormat:
        path = Path(root).expanduser()
        return cls.from_metadata(
            json.loads((path / "config.json").read_text(encoding="utf-8")),
            json.loads((path / "quant_model_description.json").read_text(encoding="utf-8")),
        )


def _decode_storage(value: torch.Tensor, storage_dtype: str) -> torch.Tensor:
    if storage_dtype == "F8_E8M0":
        return torch.exp2(value.float() - 127).masked_fill_(value == 255, float("nan"))
    return value


def bf16_nz_shape(matrix_count: int, rows: int, columns: int) -> tuple[int, int, int, int, int]:
    """Return the physical shape of BF16 Cube NZ weights."""
    return matrix_count, columns // 16, rows // 16, 16, 16


def engram_wkv_nz_shape(matrix_count: int) -> tuple[int, int, int, int, int]:
    """Return the physical shape of packed BF16 Engram projection weights."""
    return matrix_count, KV_OUT // 16, ENGRAM_K // 16, 16, 16


def pack_bf16_nz(weight: torch.Tensor) -> torch.Tensor:
    """Pack the final BF16 matrix dimensions into 16x16 Cube fractals."""
    rows, columns = weight.shape[-2:]
    blocks = weight.reshape(-1, rows // 16, 16, columns // 16, 16)
    return blocks.permute(0, 3, 1, 2, 4).contiguous().reshape(weight.shape)


def projection_int8_nz_shape(matrix_count: int, rows: int, columns: int) -> tuple[int, int, int, int, int]:
    """Return the physical shape of INT8 Cube NZ weights with C0=32."""
    return matrix_count, columns // 32, rows // 16, 16, 32


def pack_projection_int8_nz(weight: torch.Tensor) -> torch.Tensor:
    """Reorder a [rows, columns] INT8 matrix into Cube NZ layout."""
    rows, columns = weight.shape
    return weight.reshape(rows // 16, 16, columns // 32, 32).permute(2, 0, 1, 3).contiguous()


def unpack_int4_rows(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [N // 2, K] packed signed INT4 rows (low=even, high=odd) into [N, K] INT8."""
    if packed.dtype != torch.int8 or packed.ndim != 2:
        raise ValueError(
            f"expected a 2D INT8 packed INT4 matrix, got shape={tuple(packed.shape)} dtype={packed.dtype}"
        )
    # Arithmetic right shift on signed int8 sign-extends both 4-bit nibbles into [-8, 7].
    low = (packed << 4) >> 4
    high = packed >> 4
    return torch.stack((low, high), dim=1).reshape(packed.shape[0] * 2, packed.shape[1])


def projection_int4_zn_shape(
    matrix_count: int,
    input_width: int,
    output_width: int,
) -> tuple[int, int, int]:
    """Return physical shape of L0B Zn INT4 fractals + trailing FP32 bias [M, rows, 256]."""
    if input_width <= 0 or output_width <= 0 or input_width % 64 != 0 or output_width % 64 != 0:
        raise ValueError(
            f"INT4 Zn layout requires positive multiples of 64, got K={input_width}, N={output_width}"
        )
    fractal_rows = (output_width // 16) * (input_width // 64) * 2
    bias_rows = output_width // 64
    return matrix_count, fractal_rows + bias_rows, 256


def pack_projection_int4_zn(weight_nk: torch.Tensor) -> torch.Tensor:
    """Pack output-major [N, K] signed INT4 values into L0B Zn fractals + trailing 8*sum_k(W) bias."""
    if weight_nk.ndim != 2:
        raise ValueError(
            f"expected a 2D [N, K] matrix for INT4 Zn packing, got shape={tuple(weight_nk.shape)}"
        )
    n_dim, k_dim = weight_nk.shape
    if n_dim <= 0 or k_dim <= 0 or n_dim % 64 != 0 or k_dim % 64 != 0:
        raise ValueError(
            f"INT4 Zn packing requires positive [N, K] multiples of 64, got shape={(n_dim, k_dim)}"
        )
    w_i8 = weight_nk.to(torch.int8)
    if int(w_i8.min().item()) < -8 or int(w_i8.max().item()) > 7:
        raise ValueError("INT4 Zn packing input values out of signed INT4 range [-8, 7]")
    blocks = w_i8.reshape(n_dim // 16, 16, k_dim // 64, 32, 2).permute(0, 2, 1, 3, 4).contiguous()
    pairs = blocks.view(torch.uint8)
    packed = ((pairs[..., 0] & 0xF) | ((pairs[..., 1] & 0xF) << 4)).view(torch.int8)
    fractal_rows = packed.reshape((n_dim // 16) * (k_dim // 64) * 2, 256)
    w_bias = (w_i8.sum(dim=1, dtype=torch.int32) * 8).to(torch.float32).contiguous()
    bias_rows = w_bias.view(torch.int8).reshape(n_dim // 64, 256)
    return torch.cat((fractal_rows, bias_rows), dim=0).contiguous()


def pack_shared_gate_up(gate: torch.Tensor, up: torch.Tensor, dims: V41A3ModelDims = V41_A3_DEFAULTS):
    """Interleave output-major gate and up panels in resident NZ layout."""
    gate_panels = gate.reshape(-1, dims.shared_nz_panel, dims.hidden_size)
    up_panels = up.reshape_as(gate_panels)
    paired = torch.stack((gate_panels, up_panels), dim=1).reshape(-1, dims.hidden_size).t()
    return pack_projection_int8_nz(paired)


class Checkpoint:
    """Read requested W8A8 checkpoint tensors and selected embedding/Engram rows."""

    def __init__(self, root: str | Path, *, dims: V41A3ModelDims = V41_A3_DEFAULTS):
        self.root = Path(root).expanduser().resolve()
        self.dims = dims
        config = json.loads(self._path("config.json").read_text(encoding="utf-8"))
        text = config["text_config"]
        required = {
            "hidden_size": dims.hidden_size,
            "num_hidden_layers": dims.num_hidden_layers,
            "n_routed_experts": dims.n_routed_experts,
            "num_attention_heads": dims.num_attention_heads,
            "head_dim": dims.head_dim,
            "sliding_window": dims.sliding_window,
            "kv_source_layer_ids": list(dims.kv_source_layer_ids),
            "index_source_layer_ids": list(dims.index_source_layer_ids),
            "engram_layer_ids": list(dims.engram_layer_ids),
            "engram_num_embeddings": list(dims.engram_num_embeddings),
            "engram_max_ngram_size": dims.engram_max_ngram_size,
            "engram_n_heads": dims.engram_n_heads,
            "engram_head_dim": dims.engram_head_dim,
            "engram_compressed_vocab_size": dims.engram_compressed_vocab_size,
            "engram_vocab_size": dims.engram_vocab_size,
            "engram_pad_token_id": dims.engram_pad_token_id,
        }
        for name, expected in required.items():
            if text.get(name) != expected:
                raise ValueError(f"checkpoint {name}={text.get(name)!r}, expected {expected!r}")
        index = json.loads(self._path("quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = index["weight_map"].copy()
        expected_rotation = {
            "value_projection_rotated": True,
            "value_basis": "quarot_global",
            "key_and_gate_basis": "original",
            "runtime_delta_rotation": False,
        }
        if config.get("engram_rotation_config") != expected_rotation:
            raise ValueError("unsupported Engram key/value basis contract")
        description = json.loads(self._path("quant_model_description.json").read_text(encoding="utf-8"))
        for gs_source, group_size in (
            ("quantization_config", config.get("quantization_config", {}).get("group_size", 0)),
            ("quant_model_description", description.get("group_size", 0)),
        ):
            if isinstance(group_size, bool) or group_size not in (0, None):
                raise ValueError(
                    f"only per-channel quantization (group_size=0) is supported, "
                    f"got {gs_source}.group_size={group_size!r}"
                )
        self.quant_description: dict[str, object] = description
        self.attention_format = AttentionFormat.from_metadata(config, description)
        rotation = description["optional"]["quarot"]["rotation_map"]["global_rotation"]
        if rotation != "optional/quarot.safetensors":
            raise ValueError("unsupported global rotation payload location")
        self.weight_map["global_rotation"] = rotation
        self._headers: dict[str, dict] = {}
        self._row_tables: dict[str, tuple[torch.Tensor, str, int]] = {}
        for layer in range(dims.num_hidden_layers):
            for name in ("wq_a", "wkv"):
                stem = f"layers.{layer}.attn.{name}"
                if self.descriptor(stem + ".weight")["dtype"] != self.attention_format.input_dtype:
                    raise ValueError(f"checkpoint description disagrees with tensor dtype: {stem}")
                for suffix in (".weight_scale", ".weight_offset"):
                    if ((stem + suffix) in self.weight_map) != (self.attention_format.input_dtype == "I8"):
                        raise ValueError(f"invalid quantization metadata for {stem}{suffix}")

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if self.root not in path.parents:
            raise ValueError(f"checkpoint file leaves its root: {name}")
        return path

    def descriptor(self, name: str) -> dict:
        """Read tensor metadata without loading its payload."""
        shard = self.weight_map[name]
        if shard not in self._headers:
            with self._path(shard).open("rb") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                if size > 64 * 1024**2:
                    raise ValueError("safetensors header exceeds 64 MiB")
                self._headers[shard] = json.loads(file.read(size))
        return self._headers[shard][name]

    def tensor(self, name: str) -> torch.Tensor:
        """Read one tensor from its safetensors shard."""
        shard = self.weight_map[name]
        path = self._path(shard)
        with path.open("rb") as file:
            header_size = struct.unpack("<Q", file.read(8))[0]
            if header_size > 64 * 1024 * 1024:
                raise ValueError(f"safetensors header is too large: {shard}")
            if shard not in self._headers:
                self._headers[shard] = json.loads(file.read(header_size))
            entry = self._headers[shard][name]
            dtype = _DTYPES[entry["dtype"]]
            shape = entry["shape"]
            start, end = entry["data_offsets"]
            expected_bytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            if start < 0 or end - start != expected_bytes or 8 + header_size + end > path.stat().st_size:
                raise ValueError(f"invalid safetensors range for {name}")
            file.seek(8 + header_size + start)
            payload = bytearray(file.read(expected_bytes))
        if len(payload) != expected_bytes:
            raise ValueError(f"truncated safetensors payload for {name}")
        return _decode_storage(torch.frombuffer(payload, dtype=dtype).reshape(shape), entry["dtype"])

    def tensor_span(self, name: str) -> tuple[Path, int, tuple[int, ...], torch.dtype]:
        """Return a validated payload span without mapping or copying its bytes.

        Device-side Engram lookup exposes the checkpoint as a persistent host
        communication window.  The window stream needs the file path and the
        absolute payload offset, while ``tensor()`` would eagerly allocate the
        full 384M-row table.
        """
        shard = self.weight_map[name]
        path = self._path(shard)
        descriptor = self.descriptor(name)
        dtype = _DTYPES[descriptor["dtype"]]
        shape = tuple(int(value) for value in descriptor["shape"])
        start, end = descriptor["data_offsets"]
        item_bytes = torch.empty((), dtype=dtype).element_size()
        expected_bytes = math.prod(shape) * item_bytes
        with path.open("rb") as file:
            header_size = struct.unpack("<Q", file.read(8))[0]
        file_size = path.stat().st_size
        if (
            start < 0
            or end - start != expected_bytes
            or 8 + header_size + end > file_size
        ):
            raise ValueError(f"invalid safetensors range for {name}")
        return path, 8 + header_size + start, shape, dtype

    def stream_upload_table(
        self,
        runtime,
        name: str,
        shards: list,
        *,
        chunk_rows: int = 2048,
        expected_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Stream a 2D embedding table from safetensors to all ranks in bounded-RSS chunks."""
        from concurrent.futures import ThreadPoolExecutor

        path, base_offset, shape, dtype = self.tensor_span(name)
        if len(shape) != 2 or dtype != expected_dtype:
            raise ValueError(f"unsupported embedding tensor layout for {name}: shape={shape} dtype={dtype}")
        total_rows, cols = shape
        row_bytes = cols * torch.empty((), dtype=dtype).element_size()
        total_bytes = total_rows * row_bytes
        for rank, shard in enumerate(shards):
            if getattr(shard, "nbytes", total_bytes) != total_bytes:
                raise ValueError(
                    f"embedding shard {name}[{rank}] byte mismatch: dev={shard.nbytes} file={total_bytes}"
                )
        chunk_bytes = chunk_rows * row_bytes
        buf = bytearray(min(chunk_bytes, total_bytes))
        with path.open("rb") as file, ThreadPoolExecutor(
            max_workers=min(len(shards), 16), thread_name_prefix="a3-embed-upload"
        ) as pool:
            file.seek(base_offset)
            written = 0
            while written < total_bytes:
                to_read = min(len(buf), total_bytes - written)
                view = memoryview(buf)[:to_read]
                got = file.readinto(view)
                if not got:
                    raise ValueError(f"truncated safetensors payload for {name}")
                chunk_tensor = torch.frombuffer(buf, dtype=torch.uint8, count=got)
                dst_offset = written
                futs = [
                    pool.submit(
                        runtime.copy_to,
                        shard.data_ptr,
                        chunk_tensor.data_ptr(),
                        got,
                        worker_id=rank,
                        dst_offset=dst_offset,
                    )
                    for rank, shard in enumerate(shards)
                ]
                for fut in futs:
                    fut.result()
                written += got

    def tensor_rows(self, name: str, rows: torch.Tensor) -> torch.Tensor:
        """Read selected table rows via mmap without loading the full table."""
        if rows.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("table row ids must have an integer dtype")
        ids = rows.to(dtype=torch.int64, device="cpu").flatten()
        if name not in self._row_tables:
            shard = self.weight_map[name]
            path = self._path(shard)
            with path.open("rb") as file:
                header_size = struct.unpack("<Q", file.read(8))[0]
                if header_size > 64 * 1024 * 1024:
                    raise ValueError(f"safetensors header is too large: {shard}")
                if shard not in self._headers:
                    self._headers[shard] = json.loads(file.read(header_size))
            entry = self._headers[shard][name]
            dtype, shape = _DTYPES[entry["dtype"]], entry["shape"]
            if len(shape) != 2:
                raise ValueError(f"invalid table rows for {name}")
            row_bytes = shape[1] * torch.empty((), dtype=dtype).element_size()
            start, end = entry["data_offsets"]
            file_bytes = path.stat().st_size
            if start < 0 or end - start != shape[0] * row_bytes or 8 + header_size + end > file_bytes:
                raise ValueError(f"invalid safetensors range for {name}")
            data = torch.from_file(str(path), shared=False, size=file_bytes, dtype=torch.uint8)
            table = data.narrow(0, 8 + header_size + start, end - start).reshape(shape[0], row_bytes)
            self._row_tables[name] = (table, entry["dtype"], shape[1])
        table, storage_dtype, width = self._row_tables[name]
        if bool(((ids < 0) | (ids >= table.shape[0])).any()):
            raise ValueError(f"invalid table rows for {name}")
        selected = table.index_select(0, ids)
        return _decode_storage(selected.view(_DTYPES[storage_dtype]).reshape(*rows.shape, width), storage_dtype)

    def rotation_blocks(self) -> torch.Tensor:
        """Read and validate block-diagonal 32-dim orthogonal global rotation."""
        relative = self.weight_map["global_rotation"]
        path = self._path(relative)
        manifest_path = self._path("aurora_export_manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest["files"][relative]["sha256"]:
                raise ValueError("global rotation payload does not match the checkpoint manifest")
        rotation = self.tensor("global_rotation")
        d = self.dims.hidden_size
        if rotation.dtype != torch.float32 or rotation.shape != (d, d):
            raise ValueError("global rotation must be a hidden-size FP32 square matrix")
        count = d // 32
        view = rotation.reshape(count, 32, count, 32).permute(0, 2, 1, 3)
        indices = torch.arange(count)
        blocks = view[indices, indices].contiguous()
        if int(torch.count_nonzero(rotation)) != int(torch.count_nonzero(blocks)):
            raise ValueError("A3 requires the checkpoint's block-diagonal 32-dimensional global rotation")
        gram = blocks @ blocks.transpose(-1, -2)
        tolerance = 3e-4 if self.attention_format.input_dtype == "BF16" else 1e-6
        if not torch.allclose(gram, torch.eye(32), atol=tolerance, rtol=0):
            raise ValueError("checkpoint global rotation blocks are not orthogonal")
        return blocks


def forward_weight_layouts(
    *,
    tp_size: int = 4,
    local_experts: int = 24,
    attention_format: AttentionFormat = AttentionFormat(),
    packed_routed_weights: bool = False,
    dims: V41A3ModelDims = V41_A3_DEFAULTS,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return the shared prefill/decode resident weight layouts for one A3 rank."""
    if tp_size not in (1, 2, 4):
        raise ValueError(f"A3 supports tp_size in (1, 2, 4), got {tp_size}")
    if local_experts != 24:
        raise ValueError("EP16 requires 24 complete experts per rank")
    layers, d, inter = dims.num_hidden_layers, dims.hidden_size, dims.moe_intermediate_size
    heads, groups = dims.num_attention_heads // tp_size, dims.o_groups // tp_size
    kv_sources = len(dims.kv_source_layer_ids)
    index_sources = len(dims.index_source_layer_ids)
    c2a_sources = sum(dims.compress_ratios[source] == 2 for source in dims.kv_source_layer_ids)
    result: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "engram_wkv": (engram_wkv_nz_shape(len(dims.engram_layer_ids)), torch.bfloat16),
        "engram_weight": ((2, dims.hc_mult, d), torch.float32),
        "engram_rotation": ((d // 32, 32, 32), torch.float32),
        "hc_attn_fn": ((layers * dims.mix_hc, dims.hc_dim), torch.float32),
        "hc_attn_scale": ((layers * 3,), torch.float32),
        "hc_attn_base": ((layers * dims.mix_hc,), torch.float32),
        "attn_norm_weight": ((layers * d,), torch.bfloat16),
        "q_norm_weight": ((layers * dims.q_lora_rank,), torch.bfloat16),
        "kv_norm_weight": ((layers * dims.head_dim,), torch.bfloat16),
        "attn_sink": ((layers * heads,), torch.float32),
        "wo_a": (
            bf16_nz_shape(
                layers * groups,
                dims.num_attention_heads * dims.head_dim // dims.o_groups,
                dims.o_lora_rank,
            ),
            torch.bfloat16,
        ),
        "wo_b": (bf16_nz_shape(layers, groups * dims.o_lora_rank, d), torch.bfloat16),
        "swa_wo_a": (
            (
                dims.swa_layer_count * groups,
                dims.num_attention_heads * dims.head_dim // dims.o_groups,
                dims.o_lora_rank,
            ),
            torch.bfloat16,
        ),
        "swa_wo_b": ((dims.swa_layer_count, groups * dims.o_lora_rank, d), torch.bfloat16),
        "c2a_compressor_wkv": ((c2a_sources, d, dims.head_dim), torch.bfloat16),
        "c2a_compressor_wgate": ((c2a_sources, d, dims.head_dim), torch.bfloat16),
        "c1a_compressor_wkv": ((d, dims.head_dim), torch.bfloat16),
        "compressor_norm_weight": ((kv_sources * dims.head_dim,), torch.bfloat16),
        "index_wk": ((index_sources, dims.head_dim, dims.index_head_dim), torch.bfloat16),
        "index_norm_weight": ((index_sources * dims.index_head_dim,), torch.bfloat16),
        "index_weights_proj": ((index_sources, d, dims.index_n_heads), torch.bfloat16),
        "hc_ffn_fn": ((layers * dims.mix_hc, dims.hc_dim), torch.float32),
        "hc_ffn_scale": ((layers * 3,), torch.float32),
        "hc_ffn_base": ((layers * dims.mix_hc,), torch.float32),
        "ffn_norm_weight": ((layers * d,), torch.bfloat16),
        "gate_weight": ((layers * dims.n_routed_experts, d), torch.float32),
        "correction_bias": ((layers * dims.n_routed_experts,), torch.float32),
        "final_norm_weight": ((d,), torch.bfloat16),
        "lm_head_weight": ((dims.vocab_size // tp_size, d), torch.bfloat16),
    }
    projections = {
        "wq_a": (layers, d, dims.q_lora_rank),
        "wq_b": (layers, dims.q_lora_rank, heads * dims.head_dim),
        "wkv": (layers, d, dims.head_dim),
        "index_wq_b": (index_sources, dims.q_lora_rank, dims.index_n_heads * dims.index_head_dim),
        "shared_w2": (layers, inter, d),
        "routed_w1": (layers * local_experts, d, inter),
        "routed_w2": (layers * local_experts, inter, d),
        "routed_w3": (layers * local_experts, d, inter),
    }
    for name, shape in projections.items():
        matrices, input_width, output_width = shape
        dtype = torch.int8
        if name in ("wq_a", "wkv") and attention_format.input_dtype == "BF16":
            bank_shape: tuple[int, ...] = bf16_nz_shape(matrices, input_width, output_width)
            dtype = torch.bfloat16
        elif name in ("wq_a", "wq_b", "wkv", "shared_w2"):
            bank_shape = projection_int8_nz_shape(matrices, input_width, output_width)
        elif name.startswith("routed_"):
            if attention_format.routed_weight_dtype == "I4":
                if not packed_routed_weights:
                    raise ValueError("routed_weight_dtype='I4' requires packed_routed_weights=True")
                bank_shape = projection_int4_zn_shape(matrices, input_width, output_width)
            elif packed_routed_weights:
                bank_shape = projection_int8_nz_shape(matrices, input_width, output_width)
            else:
                bank_shape = (matrices, output_width, input_width)
        else:
            bank_shape = shape
        result[name] = (bank_shape, dtype)
        result[name + "_scale"] = ((matrices, output_width), torch.float32)

    result["shared_w13"] = (projection_int8_nz_shape(layers, d, 2 * inter), torch.int8)
    result["shared_w1_scale"] = ((layers, inter), torch.float32)
    result["shared_w3_scale"] = ((layers, inter), torch.float32)
    return result


class ResidentWeights:
    """Stream each checkpoint projection into persistent rank-local allocations."""

    layer_projections = (
        ("hc_attn_fn", "hc_attn_fn"),
        ("hc_attn_scale", "hc_attn_scale"),
        ("hc_attn_base", "hc_attn_base"),
        ("attn_norm_weight", "attn_norm.weight"),
        ("q_norm_weight", "attn.q_norm.weight"),
        ("kv_norm_weight", "attn.kv_norm.weight"),
        ("attn_sink", "attn.attn_sink"),
        ("hc_ffn_fn", "hc_ffn_fn"),
        ("hc_ffn_scale", "hc_ffn_scale"),
        ("hc_ffn_base", "hc_ffn_base"),
        ("ffn_norm_weight", "ffn_norm.weight"),
        ("gate_weight", "ffn.gate.weight"),
        ("correction_bias", "ffn.gate.bias"),
    )
    input_projections = (
        ("wq_a", "attn.wq_a"),
        ("wq_b", "attn.wq_b"),
        ("wkv", "attn.wkv"),
        ("shared_w2", "ffn.shared_experts.w2"),
    )

    def __init__(
        self,
        checkpoint: Checkpoint,
        *,
        tp_size: int = 4,
        ep_size: int = 16,
        packed_routed_weights: bool = False,
    ):
        if ep_size != 16 or tp_size not in (1, 2, 4):
            raise ValueError("resident weights require EP16 and TP in (1, 2, 4)")
        self.checkpoint = checkpoint
        self.dims = checkpoint.dims
        self.ranks = ep_size
        self.tp_size = tp_size
        self.local_experts = self.dims.n_routed_experts // ep_size
        self.packed_routed_weights = packed_routed_weights
        self.tensor_layouts = forward_weight_layouts(
            tp_size=tp_size,
            local_experts=self.local_experts,
            attention_format=checkpoint.attention_format,
            packed_routed_weights=packed_routed_weights,
            dims=self.dims,
        )

    def projection(
        self,
        stem: str,
        *,
        output_slice: slice | None = None,
        input_slice: slice | None = None,
        output_major: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Read a projection in checkpoint dtype; BF16 attention inputs have no scales."""
        weight = self.checkpoint.tensor(stem + ".weight")
        if self.checkpoint.attention_format.input_dtype == "BF16" and stem.endswith(
            (".attn.wq_a", ".attn.wkv")
        ):
            if weight.dtype != torch.bfloat16 or weight.ndim != 2:
                raise ValueError(f"expected a BF16 attention input projection: {stem}")
            if output_slice is not None:
                weight = weight[output_slice]
            if input_slice is not None:
                weight = weight[:, input_slice]
            return (weight if output_major else weight.t()).contiguous(), None
        scale = self.checkpoint.tensor(stem + ".weight_scale")
        offset = self.checkpoint.tensor(stem + ".weight_offset")
        if weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError(f"expected an INT8 matrix: {stem}")
        quant_desc = getattr(self.checkpoint, "quant_description", {})
        quant_type = quant_desc.get(stem + ".weight")
        if quant_type == "W4A8_DYNAMIC" and scale.shape == (weight.shape[0] * 2, 1):
            weight = unpack_int4_rows(weight)
        elif quant_type == "W4A8_DYNAMIC" and scale.shape == (weight.shape[0], 1):
            if int(weight.min().item()) < -8 or int(weight.max().item()) > 7:
                raise ValueError(f"unpacked W4A8 matrix values out of [-8, 7]: {stem}")
        if scale.dtype != torch.float32 or scale.shape != (weight.shape[0], 1):
            raise ValueError(f"expected per-output-channel FP32 scales: {stem}")
        if offset.shape != scale.shape or bool(torch.count_nonzero(offset)):
            raise ValueError(f"only symmetric zero-offset W8A8/W4A8 is supported: {stem}")
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError(f"invalid quantization scales: {stem}")
        if output_slice is not None:
            weight, scale = weight[output_slice], scale[output_slice]
        if input_slice is not None:
            weight = weight[:, input_slice]
        weight = weight.contiguous() if output_major else weight.t().contiguous()
        return weight, scale.reshape(1, -1).contiguous()

    def upload(self, runtime, rank: int, handles: dict, *, layers=None) -> None:
        """Upload each sharded weight and scale once to the target rank."""
        if rank not in range(self.ranks):
            raise ValueError("rank must be in [0, 16)")
        lane = rank % self.tp_size
        checkpoint = self.checkpoint
        dims = self.dims

        def copy(target: str, data: torch.Tensor, slot: int = 0, slots: int = 1) -> None:
            if target not in handles:
                return
            shape, dtype = self.tensor_layouts[target]
            elements = math.prod(shape) // slots
            if data.dtype != dtype:
                raise ValueError(f"checkpoint dtype mismatch for {target}: {data.dtype}, expected {dtype}")
            data = data.contiguous()
            if data.numel() != elements:
                raise ValueError(
                    f"checkpoint shape mismatch for {target}: {data.shape}, expected {elements} elements"
                )
            runtime.copy_to(
                handles[target].data_ptr,
                data.data_ptr(),
                data.numel() * data.element_size(),
                dst_offset=slot * elements * data.element_size(),
                worker_id=rank,
            )

        copy("engram_rotation", checkpoint.rotation_blocks())
        total_layers = dims.num_hidden_layers
        selected_layers = range(total_layers) if layers is None else sorted(set(layers))
        if any(layer not in range(total_layers) for layer in selected_layers):
            raise ValueError("resident weight layers must be in [0, 40)")
        heads = dims.num_attention_heads // self.tp_size
        groups = dims.o_groups // self.tp_size

        for layer in selected_layers:
            for target, suffix in self.input_projections:
                output_slice = (
                    slice(lane * heads * dims.head_dim, (lane + 1) * heads * dims.head_dim)
                    if target == "wq_b"
                    else None
                )
                weight, scale = self.projection(f"layers.{layer}.{suffix}", output_slice=output_slice)
                if scale is None:
                    copy(target, pack_bf16_nz(weight), layer, total_layers)
                else:
                    copy(target, pack_projection_int8_nz(weight), layer, total_layers)
                    copy(target + "_scale", scale, layer, total_layers)
            shared = f"layers.{layer}.ffn.shared_experts"
            gate, gate_scale = self.projection(shared + ".w1", output_major=True)
            up, up_scale = self.projection(shared + ".w3", output_major=True)
            copy("shared_w13", pack_shared_gate_up(gate, up, dims), layer, total_layers)
            copy("shared_w1_scale", gate_scale, layer, total_layers)
            copy("shared_w3_scale", up_scale, layer, total_layers)
            for target, suffix in self.layer_projections:
                value = checkpoint.tensor(f"layers.{layer}.{suffix}")
                if target == "attn_sink":
                    value = value[lane * heads : (lane + 1) * heads]
                if target in ("attn_sink", "correction_bias", "gate_weight") and value.dtype in (
                    torch.bfloat16,
                    torch.float32,
                ):
                    value = value.float()
                copy(target, value, layer, total_layers)
            wo_a = checkpoint.tensor(f"layers.{layer}.attn.wo_a.weight")
            wo_a = wo_a.reshape(dims.o_groups, dims.o_lora_rank, -1)[lane * groups : (lane + 1) * groups]
            wo_a = wo_a.transpose(-1, -2)
            copy("wo_a", pack_bf16_nz(wo_a), layer, total_layers)
            wo_b = checkpoint.tensor(f"layers.{layer}.attn.wo_b.weight")
            width = groups * dims.o_lora_rank
            wo_b = wo_b[:, lane * width : (lane + 1) * width].t()
            copy("wo_b", pack_bf16_nz(wo_b), layer, total_layers)
            if layer < dims.swa_layer_count and "swa_wo_a" in handles:
                copy("swa_wo_a", wo_a, layer, dims.swa_layer_count)
                copy("swa_wo_b", wo_b, layer, dims.swa_layer_count)
            for local in range(self.local_experts):
                expert = rank * self.local_experts + local
                slot = layer * self.local_experts + local
                is_i4 = self.checkpoint.attention_format.routed_weight_dtype == "I4"
                for projection in ("w1", "w2", "w3"):
                    stem = f"layers.{layer}.ffn.experts.{expert}.{projection}"
                    if is_i4 and getattr(checkpoint, "quant_description", {}).get(f"{stem}.weight") != "W4A8_DYNAMIC":
                        raise ValueError(f"missing W4A8_DYNAMIC quantization entry for {stem}.weight")
                    weight, scale = self.projection(
                        stem,
                        output_major=is_i4 or not self.packed_routed_weights,
                    )
                    if is_i4:
                        weight = pack_projection_int4_zn(weight)
                    elif self.packed_routed_weights:
                        weight = pack_projection_int8_nz(weight)
                    copy("routed_" + projection, weight, slot, total_layers * self.local_experts)
                    copy("routed_" + projection + "_scale", scale, slot, total_layers * self.local_experts)

        for slot, layer in enumerate(dims.kv_source_layer_ids):
            copy(
                "compressor_norm_weight",
                checkpoint.tensor(f"layers.{layer}.attn.compressor.norm.weight"),
                slot,
                len(dims.kv_source_layer_ids),
            )
        c2a = [source for source in dims.kv_source_layer_ids if dims.compress_ratios[source] == 2]
        for slot, layer in enumerate(c2a):
            for name in ("wkv", "wgate"):
                copy(
                    "c2a_compressor_" + name,
                    checkpoint.tensor(f"layers.{layer}.attn.compressor.{name}.weight").t(),
                    slot,
                    len(c2a),
                )
        c1a_source = next(source for source in dims.kv_source_layer_ids if dims.compress_ratios[source] == 1)
        copy("c1a_compressor_wkv", checkpoint.tensor(f"layers.{c1a_source}.attn.compressor.wkv.weight").t())
        for slot, layer in enumerate(dims.index_source_layer_ids):
            prefix = f"layers.{layer}.attn.indexer."
            weight, scale = self.projection(prefix + "wq_b")
            copy("index_wq_b", weight, slot, len(dims.index_source_layer_ids))
            copy("index_wq_b_scale", scale, slot, len(dims.index_source_layer_ids))
            for target, suffix in (
                ("index_wk", "wk.weight"),
                ("index_norm_weight", "k_norm.weight"),
                ("index_weights_proj", "weights_proj.weight"),
            ):
                name = prefix + suffix
                shape, dtype = self.tensor_layouts[target]
                if name not in checkpoint.weight_map and layer not in dims.kv_source_layer_ids:
                    value = torch.zeros(math.prod(shape) // len(dims.index_source_layer_ids), dtype=dtype)
                else:
                    value = checkpoint.tensor(name)
                    if target in ("index_wk", "index_weights_proj"):
                        value = value.t().contiguous()
                copy(target, value, slot, len(dims.index_source_layer_ids))
        for slot, layer in enumerate(dims.engram_layer_ids):
            prefix = f"layers.{layer}.engram."
            engram_wkv = checkpoint.tensor(prefix + "wkv.weight").t()
            copy("engram_wkv", pack_bf16_nz(engram_wkv), slot, 2)
            gate = (
                checkpoint.tensor(prefix + "q_weight").float()
                * checkpoint.tensor(prefix + "k_weight").float()
            )
            copy("engram_weight", gate, slot, 2)
        copy("final_norm_weight", checkpoint.tensor("norm.weight"))
        vocab = dims.vocab_size // self.tp_size
        rows = torch.arange(lane * vocab, (lane + 1) * vocab)
        copy("lm_head_weight", checkpoint.tensor_rows("head.weight", rows))

    def upload_all(
        self,
        runtime,
        per_rank_handles: list[dict],
        *,
        layers=None,
        max_workers: int = 16,
    ) -> None:
        """Upload all ranks reading and NZ-packing shared/TP-lane weights only once per lane."""
        from concurrent.futures import ThreadPoolExecutor

        if len(per_rank_handles) != self.ranks:
            raise ValueError(f"expected {self.ranks} rank handle dicts, got {len(per_rank_handles)}")
        checkpoint = self.checkpoint
        dims = self.dims
        total_layers = dims.num_hidden_layers
        selected_layers = range(total_layers) if layers is None else sorted(set(layers))
        if any(layer not in range(total_layers) for layer in selected_layers):
            raise ValueError("resident weight layers must be in [0, 40)")
        heads = dims.num_attention_heads // self.tp_size
        groups = dims.o_groups // self.tp_size
        all_ranks = list(range(self.ranks))
        lane_ranks = {
            lane: [rank for rank in all_ranks if rank % self.tp_size == lane]
            for lane in range(self.tp_size)
        }

        with ThreadPoolExecutor(
            max_workers=min(self.ranks, 16), thread_name_prefix="a3-weight-bcast"
        ) as copy_pool:

            def broadcast(
                target: str,
                data: torch.Tensor,
                ranks: list[int],
                slot: int = 0,
                slots: int = 1,
            ) -> None:
                active = [rank for rank in ranks if target in per_rank_handles[rank]]
                if not active:
                    return
                shape, dtype = self.tensor_layouts[target]
                elements = math.prod(shape) // slots
                if data.dtype != dtype:
                    raise ValueError(
                        f"checkpoint dtype mismatch for {target}: {data.dtype}, expected {dtype}"
                    )
                contiguous = data.contiguous()
                if contiguous.numel() != elements:
                    raise ValueError(
                        f"checkpoint shape mismatch for {target}: {contiguous.shape}, expected {elements} elements"
                    )
                nbytes = contiguous.numel() * contiguous.element_size()
                dst_offset = slot * elements * contiguous.element_size()
                src_ptr = contiguous.data_ptr()
                if len(active) == 1:
                    rank = active[0]
                    runtime.copy_to(
                        per_rank_handles[rank][target].data_ptr,
                        src_ptr,
                        nbytes,
                        dst_offset=dst_offset,
                        worker_id=rank,
                    )
                    return
                futures = [
                    copy_pool.submit(
                        runtime.copy_to,
                        per_rank_handles[rank][target].data_ptr,
                        src_ptr,
                        nbytes,
                        dst_offset=dst_offset,
                        worker_id=rank,
                    )
                    for rank in active
                ]
                for fut in futures:
                    fut.result()

            def copy_one(rank: int, target: str, data: torch.Tensor, slot: int = 0, slots: int = 1) -> None:
                if target not in per_rank_handles[rank]:
                    return
                shape, dtype = self.tensor_layouts[target]
                elements = math.prod(shape) // slots
                if data.dtype != dtype:
                    raise ValueError(
                        f"checkpoint dtype mismatch for {target}: {data.dtype}, expected {dtype}"
                    )
                contiguous = data.contiguous()
                if contiguous.numel() != elements:
                    raise ValueError(
                        f"checkpoint shape mismatch for {target}: {contiguous.shape}, expected {elements} elements"
                    )
                runtime.copy_to(
                    per_rank_handles[rank][target].data_ptr,
                    contiguous.data_ptr(),
                    contiguous.numel() * contiguous.element_size(),
                    dst_offset=slot * elements * contiguous.element_size(),
                    worker_id=rank,
                )

            # 1. Replicated global and per-TP-lane weights (read & pack once per lane).
            broadcast("engram_rotation", checkpoint.rotation_blocks(), all_ranks)

            def _upload_shared_layer(layer: int) -> None:
                for target, suffix in self.input_projections:
                    if target == "wq_b":
                        for lane, ranks in lane_ranks.items():
                            output_slice = slice(lane * heads * dims.head_dim, (lane + 1) * heads * dims.head_dim)
                            weight, scale = self.projection(
                                f"layers.{layer}.{suffix}", output_slice=output_slice
                            )
                            if scale is None:
                                broadcast(target, pack_bf16_nz(weight), ranks, layer, total_layers)
                            else:
                                broadcast(target, pack_projection_int8_nz(weight), ranks, layer, total_layers)
                                broadcast(target + "_scale", scale, ranks, layer, total_layers)
                    else:
                        weight, scale = self.projection(f"layers.{layer}.{suffix}")
                        if scale is None:
                            broadcast(target, pack_bf16_nz(weight), all_ranks, layer, total_layers)
                        else:
                            broadcast(target, pack_projection_int8_nz(weight), all_ranks, layer, total_layers)
                            broadcast(target + "_scale", scale, all_ranks, layer, total_layers)
                shared = f"layers.{layer}.ffn.shared_experts"
                gate, gate_scale = self.projection(shared + ".w1", output_major=True)
                up, up_scale = self.projection(shared + ".w3", output_major=True)
                broadcast("shared_w13", pack_shared_gate_up(gate, up, dims), all_ranks, layer, total_layers)
                broadcast("shared_w1_scale", gate_scale, all_ranks, layer, total_layers)
                broadcast("shared_w3_scale", up_scale, all_ranks, layer, total_layers)
                for target, suffix in self.layer_projections:
                    value = checkpoint.tensor(f"layers.{layer}.{suffix}")
                    if target in ("attn_sink", "correction_bias", "gate_weight") and value.dtype in (
                        torch.bfloat16,
                        torch.float32,
                    ):
                        value = value.float()
                    if target == "attn_sink":
                        for lane, ranks in lane_ranks.items():
                            broadcast(
                                target, value[lane * heads : (lane + 1) * heads], ranks, layer, total_layers
                            )
                    else:
                        broadcast(target, value, all_ranks, layer, total_layers)
                wo_a_full = checkpoint.tensor(f"layers.{layer}.attn.wo_a.weight").reshape(
                    dims.o_groups, dims.o_lora_rank, -1
                )
                wo_b_full = checkpoint.tensor(f"layers.{layer}.attn.wo_b.weight")
                width = groups * dims.o_lora_rank
                for lane, ranks in lane_ranks.items():
                    wo_a = wo_a_full[lane * groups : (lane + 1) * groups].transpose(-1, -2)
                    broadcast("wo_a", pack_bf16_nz(wo_a), ranks, layer, total_layers)
                    wo_b = wo_b_full[:, lane * width : (lane + 1) * width].t()
                    broadcast("wo_b", pack_bf16_nz(wo_b), ranks, layer, total_layers)
                    if layer < dims.swa_layer_count:
                        broadcast("swa_wo_a", wo_a, ranks, layer, dims.swa_layer_count)
                        broadcast("swa_wo_b", wo_b, ranks, layer, dims.swa_layer_count)

            with ThreadPoolExecutor(
                max_workers=min(4, max(1, len(selected_layers))), thread_name_prefix="a3-shared-layer"
            ) as layer_pool:
                for fut in [layer_pool.submit(_upload_shared_layer, layer) for layer in selected_layers]:
                    fut.result()

            for slot, layer in enumerate(dims.kv_source_layer_ids):
                broadcast(
                    "compressor_norm_weight",
                    checkpoint.tensor(f"layers.{layer}.attn.compressor.norm.weight"),
                    all_ranks,
                    slot,
                    len(dims.kv_source_layer_ids),
                )
            c2a = [source for source in dims.kv_source_layer_ids if dims.compress_ratios[source] == 2]
            for slot, layer in enumerate(c2a):
                for name in ("wkv", "wgate"):
                    broadcast(
                        "c2a_compressor_" + name,
                        checkpoint.tensor(f"layers.{layer}.attn.compressor.{name}.weight").t(),
                        all_ranks,
                        slot,
                        len(c2a),
                    )
            c1a_source = next(source for source in dims.kv_source_layer_ids if dims.compress_ratios[source] == 1)
            broadcast(
                "c1a_compressor_wkv",
                checkpoint.tensor(f"layers.{c1a_source}.attn.compressor.wkv.weight").t(),
                all_ranks,
            )
            for slot, layer in enumerate(dims.index_source_layer_ids):
                prefix = f"layers.{layer}.attn.indexer."
                weight, scale = self.projection(prefix + "wq_b")
                broadcast("index_wq_b", weight, all_ranks, slot, len(dims.index_source_layer_ids))
                broadcast("index_wq_b_scale", scale, all_ranks, slot, len(dims.index_source_layer_ids))
                for target, suffix in (
                    ("index_wk", "wk.weight"),
                    ("index_norm_weight", "k_norm.weight"),
                    ("index_weights_proj", "weights_proj.weight"),
                ):
                    name = prefix + suffix
                    shape, dtype = self.tensor_layouts[target]
                    if name not in checkpoint.weight_map and layer not in dims.kv_source_layer_ids:
                        value = torch.zeros(math.prod(shape) // len(dims.index_source_layer_ids), dtype=dtype)
                    else:
                        value = checkpoint.tensor(name)
                        if target in ("index_wk", "index_weights_proj"):
                            value = value.t().contiguous()
                    broadcast(target, value, all_ranks, slot, len(dims.index_source_layer_ids))
            for slot, layer in enumerate(dims.engram_layer_ids):
                prefix = f"layers.{layer}.engram."
                engram_wkv = checkpoint.tensor(prefix + "wkv.weight").t()
                broadcast("engram_wkv", pack_bf16_nz(engram_wkv), all_ranks, slot, 2)
                gate = (
                    checkpoint.tensor(prefix + "q_weight").float()
                    * checkpoint.tensor(prefix + "k_weight").float()
                )
                broadcast("engram_weight", gate, all_ranks, slot, 2)
            broadcast("final_norm_weight", checkpoint.tensor("norm.weight"), all_ranks)
            vocab = dims.vocab_size // self.tp_size
            for lane, ranks in lane_ranks.items():
                rows = torch.arange(lane * vocab, (lane + 1) * vocab)
                broadcast("lm_head_weight", checkpoint.tensor_rows("head.weight", rows), ranks)

            # 2. EP-sharded routed experts (distinct per rank, uploaded concurrently).
            def _upload_routed_rank(rank: int) -> None:
                is_i4 = checkpoint.attention_format.routed_weight_dtype == "I4"
                for layer in selected_layers:
                    for local in range(self.local_experts):
                        expert = rank * self.local_experts + local
                        slot = layer * self.local_experts + local
                        for projection in ("w1", "w2", "w3"):
                            stem = f"layers.{layer}.ffn.experts.{expert}.{projection}"
                            if (
                                is_i4
                                and getattr(checkpoint, "quant_description", {}).get(f"{stem}.weight")
                                != "W4A8_DYNAMIC"
                            ):
                                raise ValueError(
                                    f"missing W4A8_DYNAMIC quantization entry for {stem}.weight"
                                )
                            weight, scale = self.projection(
                                stem,
                                output_major=is_i4 or not self.packed_routed_weights,
                            )
                            if is_i4:
                                weight = pack_projection_int4_zn(weight)
                            elif self.packed_routed_weights:
                                weight = pack_projection_int8_nz(weight)
                            copy_one(
                                rank,
                                "routed_" + projection,
                                weight,
                                slot,
                                total_layers * self.local_experts,
                            )
                            copy_one(
                                rank,
                                "routed_" + projection + "_scale",
                                scale,
                                slot,
                                total_layers * self.local_experts,
                            )

            with ThreadPoolExecutor(
                max_workers=min(max_workers, self.ranks), thread_name_prefix="a3-routed-upload"
            ) as routed_pool:
                for fut in [routed_pool.submit(_upload_routed_rank, rank) for rank in all_ranks]:
                    fut.result()

    def upload_embedding(
        self,
        runtime,
        shards: list,
        *,
        name: str = "embed.weight",
        chunk_rows: int = 2048,
    ) -> None:
        """Stream-upload a replicated BF16 embedding table to all EP ranks."""
        self.checkpoint.stream_upload_table(runtime, name, shards, chunk_rows=chunk_rows)

    def lookup_rows(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Read rotated BF16 checkpoint embedding rows."""
        return self.checkpoint.tensor_rows("embed.weight", token_ids).bfloat16()
