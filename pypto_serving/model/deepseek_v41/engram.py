# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-side DeepSeek V4.1 Engram hashing and row lookup.

The text path follows the readable reference implementation shipped with the
official DeepSeek V4.1 model. Serving owns the host state and table reads;
pypto-lib is only used for the device Engram kernels and their ABI.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import io
import math

import numpy as np
import torch

from pypto_serving.tools.profile import profile_span


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """Return the first unused prime above ``start`` (official reference behavior)."""
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Build the official normalized token map from the raw tokenizer backend."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    # ``PreTrainedTokenizerFast`` exposes the Rust tokenizer as
    # ``backend_tokenizer`` while the serving loader may pass that Rust
    # ``tokenizers.Tokenizer`` directly.  The official reference operates on
    # the backend methods, so accept both forms here.
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if hasattr(tokenizer, "__len__"):
        vocab_size = len(tokenizer)
    elif hasattr(backend, "get_vocab_size"):
        vocab_size = backend.get_vocab_size(with_added_tokens=True)
    else:
        vocab_size = len(backend.get_vocab())
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int,
) -> torch.Tensor:
    """Build the official per-layer odd hash multipliers."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(0, multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Prime bucket and projection layout from ``text_config``."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config: dict) -> "EngramLayout | None":
        layer_ids = tuple(config.get("engram_layer_ids", ()))
        if not layer_ids:
            return None
        max_ngram_size = config["engram_max_ngram_size"]
        n_heads = config["engram_n_heads"]
        vocab_size = config["engram_vocab_size"]
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                current, sizes = vocab_size - 1, []
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(config["engram_num_embeddings"]),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=config["engram_head_dim"],
        )

    @property
    def hash_columns(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    @property
    def lookup_width(self) -> int:
        return self.hash_columns * self.head_dim


class _EngramShardStream(io.RawIOBase):
    """Expose each layer's rank-local checkpoint rows followed by zero padding."""

    def __init__(self, spans, *, rank, shard_rows, row_bytes):
        super().__init__()
        self._files = ExitStack()
        self._position = 0
        self._layer_bytes = shard_rows * row_bytes
        first_row = rank * shard_rows
        try:
            self._layers = []
            for path, offset, shape, _ in spans:
                rows = max(0, min(shard_rows, shape[0] - first_row))
                file = self._files.enter_context(open(path, "rb", buffering=0)) if rows else None
                self._layers.append((file, offset + first_row * row_bytes, rows * row_bytes))
        except BaseException:
            self.close()
            raise

    @property
    def _size(self):
        return len(self._layers) * self._layer_bytes

    def readable(self):
        return not self.closed

    def seekable(self):
        return not self.closed

    def tell(self):
        if self.closed:
            raise ValueError("Engram shard stream is closed")
        return self._position

    def seek(self, offset, whence=io.SEEK_SET):
        position = self.tell()
        if whence == io.SEEK_CUR:
            offset += position
        elif whence == io.SEEK_END:
            offset += self._size
        elif whence != io.SEEK_SET:
            raise ValueError("invalid Engram shard seek origin")
        if offset < 0:
            raise ValueError("negative Engram shard offset")
        self._position = offset
        return offset

    def readinto(self, buffer):
        position = self.tell()
        if position >= self._size or not len(buffer):
            return 0
        layer, offset = divmod(position, self._layer_bytes)
        file, start, data_bytes = self._layers[layer]
        with memoryview(buffer).cast("B") as target:
            if offset < data_bytes:
                file.seek(start + offset)
                with target[:data_bytes - offset] as chunk:
                    count = file.readinto(chunk)
                if not count:
                    raise EOFError("truncated Engram checkpoint shard")
            else:
                count = min(len(target), self._layer_bytes - offset)
                target[:count] = bytes(count)
        self._position += count
        return count

    def close(self):
        self._files.close()
        super().close()


class _EngramPackedShardStream(io.RawIOBase):
    """Stream rank-local Engram rows packed as [256B payload | 8B scale | 24B zero pad]."""

    _CHUNK_ROWS = 65536

    def __init__(self, payload_spans, scale_spans, *, rank, shard_rows, head_dim):
        super().__init__()
        self._files = ExitStack()
        self._position = 0
        self._head_dim = head_dim
        self._scale_bytes = head_dim // 32
        self._packed_row_bytes = head_dim + 32
        self._shard_rows = shard_rows
        self._layer_bytes = shard_rows * self._packed_row_bytes
        first_row = rank * shard_rows
        self._w_buf = bytearray(self._CHUNK_ROWS * self._head_dim)
        self._s_buf = bytearray(self._CHUNK_ROWS * self._scale_bytes)
        try:
            self._layers = []
            for p_span, s_span in zip(payload_spans, scale_spans, strict=True):
                p_path, p_offset, p_shape, _ = p_span
                s_path, s_offset, _, _ = s_span
                rows = max(0, min(shard_rows, p_shape[0] - first_row))
                if rows:
                    p_file = self._files.enter_context(open(p_path, "rb", buffering=0))
                    s_file = self._files.enter_context(open(s_path, "rb", buffering=0))
                else:
                    p_file = s_file = None
                self._layers.append((
                    p_file, p_offset + first_row * self._head_dim,
                    s_file, s_offset + first_row * self._scale_bytes,
                    rows,
                ))
        except BaseException:
            self.close()
            raise

    @property
    def _size(self):
        return len(self._layers) * self._layer_bytes

    def readable(self):
        return not self.closed

    def seekable(self):
        return not self.closed

    def tell(self):
        if self.closed:
            raise ValueError("Engram packed shard stream is closed")
        return self._position

    def seek(self, offset, whence=io.SEEK_SET):
        position = self.tell()
        if whence == io.SEEK_CUR:
            offset += position
        elif whence == io.SEEK_END:
            offset += self._size
        elif whence != io.SEEK_SET:
            raise ValueError("invalid Engram shard seek origin")
        if offset < 0:
            raise ValueError("negative Engram shard offset")
        self._position = offset
        return offset

    @staticmethod
    def _read_exact(file, offset, dest):
        file.seek(offset)
        got = 0
        need = len(dest)
        while got < need:
            n = file.readinto(dest[got:])
            if not n:
                raise EOFError("truncated Engram checkpoint shard")
            got += n

    def readinto(self, buffer):
        position = self.tell()
        if position >= self._size or not len(buffer):
            return 0
        layer, offset = divmod(position, self._layer_bytes)
        p_file, p_start, s_file, s_start, data_rows = self._layers[layer]
        row_bytes = self._packed_row_bytes
        data_bytes = data_rows * row_bytes
        with memoryview(buffer).cast("B") as target:
            if offset >= data_bytes:
                count = min(len(target), self._layer_bytes - offset)
                target[:count] = bytes(count)
            else:
                row_idx, intra = divmod(offset, row_bytes)
                if intra == 0 and len(target) >= row_bytes:
                    n_rows = min(len(target) // row_bytes, data_rows - row_idx, self._CHUNK_ROWS)
                    w_len = n_rows * self._head_dim
                    s_len = n_rows * self._scale_bytes
                    w_mv = memoryview(self._w_buf)[:w_len]
                    s_mv = memoryview(self._s_buf)[:s_len]
                    self._read_exact(p_file, p_start + row_idx * self._head_dim, w_mv)
                    self._read_exact(s_file, s_start + row_idx * self._scale_bytes, s_mv)
                    count = n_rows * row_bytes
                    out = np.frombuffer(target[:count], dtype=np.uint8).reshape(n_rows, row_bytes)
                    out[:, :self._head_dim] = np.frombuffer(w_mv, dtype=np.uint8).reshape(n_rows, self._head_dim)
                    out[:, self._head_dim:self._head_dim + self._scale_bytes] = np.frombuffer(
                        s_mv, dtype=np.uint8
                    ).reshape(n_rows, self._scale_bytes)
                    out[:, self._head_dim + self._scale_bytes:] = 0
                else:
                    row_buf = bytearray(row_bytes)
                    mv = memoryview(row_buf)
                    self._read_exact(p_file, p_start + row_idx * self._head_dim, mv[:self._head_dim])
                    self._read_exact(
                        s_file, s_start + row_idx * self._scale_bytes,
                        mv[self._head_dim:self._head_dim + self._scale_bytes],
                    )
                    count = min(len(target), row_bytes - intra)
                    target[:count] = mv[intra:intra + count]
        self._position += count
        return count

    def close(self):
        self._files.close()
        super().close()


class EngramWindowSources:
    """Validate checkpoint spans and bind them to the kernel's Host windows."""

    def __init__(self, store, layout, ranks, *, compiled_rows, packed=False):
        self.ranks = ranks
        self.num_layers = len(layout.layer_ids)
        self.head_dim = layout.head_dim
        self.packed = bool(packed)
        self.shard_rows = (max(layout.num_embeddings) + ranks - 1) // ranks
        if compiled_rows != self.shard_rows * ranks:
            raise ValueError("Engram table shape must match the forward compilation")
        if self.num_layers != len(layout.num_embeddings):
            raise ValueError("Engram requires a table size for each layer")
        self._bindings = {}
        for key, field, row_bytes, dtype in (
            ("engram_payload", "weight", layout.head_dim, torch.float8_e4m3fn),
            ("engram_scales", "scale", layout.head_dim // 32, torch.float8_e8m0fnu),
        ):
            spans = []
            for layer, rows in zip(layout.layer_ids, layout.num_embeddings, strict=True):
                name = f"layers.{layer}.engram.embed.{field}"
                span = store.tensor_span(name)
                if span[2:] != ((rows, row_bytes), dtype):
                    raise ValueError(f"unsupported Engram checkpoint layout: {name}")
                spans.append(span)
            self._bindings[key] = (spans, row_bytes)

    def domain_buffer_specs(self):
        """Return Host CommDomain buffer specs matching ``open()`` keys."""
        from pypto import DataType
        from pypto.runtime import DomainBufferSpec

        rows = self.num_layers * self.shard_rows
        if self.packed:
            return (
                DomainBufferSpec("engram_scales", (1, self.head_dim // 32), DataType.UINT8),
                DomainBufferSpec("engram_payload", (rows, self.head_dim + 32), DataType.UINT8),
            )
        return (
            DomainBufferSpec("engram_scales", (rows, self.head_dim // 32), DataType.UINT8),
            DomainBufferSpec("engram_payload", (rows, self.head_dim), DataType.UINT8),
        )

    @contextmanager
    def open(self):
        with ExitStack() as files:
            if self.packed:
                p_spans, _ = self._bindings["engram_payload"]
                s_spans, _ = self._bindings["engram_scales"]
                yield {
                    "engram_scales": tuple(
                        torch.zeros((1, self.head_dim // 32), dtype=torch.uint8)
                        for _ in range(self.ranks)
                    ),
                    "engram_payload": tuple(
                        files.enter_context(_EngramPackedShardStream(
                            p_spans, s_spans, rank=rank, shard_rows=self.shard_rows, head_dim=self.head_dim,
                        ))
                        for rank in range(self.ranks)
                    ),
                }
                return
            yield {
                key: tuple(
                    files.enter_context(_EngramShardStream(
                        spans, rank=rank, shard_rows=self.shard_rows, row_bytes=row_bytes,
                    ))
                    for rank in range(self.ranks)
                )
                for key, (spans, row_bytes) in self._bindings.items()
            }


class HostEngram:
    """Official text-only n-gram hash state plus host safetensors lookup."""

    def __init__(self, checkpoint, tokenizer, config: dict):
        self.checkpoint = checkpoint
        self.layout = EngramLayout.from_config(config)
        if self.layout is None:
            raise ValueError("Engram configuration is missing")
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        expected_vocab = config["engram_compressed_vocab_size"]
        if vocab_size != expected_vocab:
            raise ValueError(f"Engram compressed vocabulary has {vocab_size} entries, expected {expected_vocab}")
        pad_token_id = config.get("engram_pad_id", config.get("engram_pad_token_id", 2))
        self.pad_id = token_map[pad_token_id]
        model_vocab_size = int(config.get("vocab_size", len(token_map)))
        if len(token_map) > model_vocab_size:
            raise ValueError(
                f"Engram tokenizer map ({len(token_map)}) exceeds model vocab_size ({model_vocab_size})"
            )
        padded_map = torch.full((model_vocab_size,), int(self.pad_id), dtype=torch.int64)
        padded_map[:len(token_map)] = torch.tensor(token_map, dtype=torch.int64)
        self.token_map = padded_map
        flat = [[prime for per_ngram in layer for prime in per_ngram] for layer in self.layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.primes = torch.tensor(self.layout.primes, dtype=torch.int64)
        self.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)
        self.multipliers = compute_hash_multipliers(self.layout.layer_ids, self.layout.max_ngram_size, vocab_size)
        self._history_buf: dict[object, torch.Tensor] = {}
        self.history: dict[object, torch.Tensor] = {}
        self.raw_history: dict[object, list[int]] = {}
        self.history_offsets: dict[object, int] = {}
        self.kv_out = (config["hc_mult"] + 1) * config["hidden_size"]

    def _history_bufs(self) -> dict[object, torch.Tensor]:
        bufs = getattr(self, "_history_buf", None)
        if bufs is None:
            bufs = {}
            self._history_buf = bufs
        return bufs

    def release_request(self, request_id) -> None:
        bufs = getattr(self, "_history_buf", None)
        if bufs is not None:
            bufs.pop(request_id, None)
        self.history.pop(request_id, None)
        self.raw_history.pop(request_id, None)
        self.history_offsets.pop(request_id, None)

    def begin_replay(self, request_id, start_pos: int) -> None:
        """Begin a bounded replay with empty n-gram history at an absolute position."""
        if type(start_pos) is not int or start_pos < 0 or request_id in self.history:
            raise ValueError("Engram replay requires a fresh request and a nonnegative position")
        empty = torch.empty(0, dtype=torch.int64)
        self._history_bufs()[request_id] = empty
        self.history[request_id] = empty
        self.raw_history[request_id] = []
        self.history_offsets[request_id] = start_pos

    def seed_continuation(self, request_id, prompt_token_ids) -> None:
        """Restore the Engram tail at its original absolute positions."""
        if request_id in self.history or request_id in self.raw_history or not prompt_token_ids:
            raise ValueError("Engram continuation requires a fresh request with a prompt")
        start = max(0, len(prompt_token_ids) - (self.layout.max_ngram_size - 1))
        ids = torch.as_tensor(prompt_token_ids[start:], dtype=torch.int64, device="cpu")
        if ids.ndim != 1 or bool(((ids < 0) | (ids >= self.token_map.numel())).any()):
            raise ValueError("Engram continuation requires valid token IDs")
        seeded = self.token_map[ids]
        self._history_bufs()[request_id] = seeded
        self.history[request_id] = seeded
        self.raw_history[request_id] = ids.tolist()
        self.history_offsets[request_id] = start

    def append_raw_tokens(self, request_id, start_pos: int, token_ids) -> None:
        """Append raw accepted token IDs for device-side Engram hashing."""
        vocab_limit = self.token_map.numel()
        values = None
        if isinstance(token_ids, (list, tuple)):
            all_ints = True
            for tok in token_ids:
                if type(tok) is not int:
                    all_ints = False
                    break
                if tok < 0 or tok >= vocab_limit:
                    raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
            if all_ints:
                values = token_ids
        if values is None:
            ids = torch.as_tensor(token_ids, dtype=torch.int64, device="cpu")
            if ids.ndim != 1 or bool(((ids < 0) | (ids >= vocab_limit)).any()):
                raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
            values = ids.tolist()
        raw = self.raw_history.get(request_id)
        offset = self.history_offsets.get(request_id, 0)
        length = 0 if raw is None else len(raw)
        if type(start_pos) is not int or not offset <= start_pos <= offset + length:
            raise ValueError("Engram continuation requires all preceding token history")
        local_start = start_pos - offset
        if raw is None:
            raw = []
            self.raw_history[request_id] = raw
        elif local_start < len(raw):
            del raw[local_start:]
        raw.extend(values)

    def engram_history_row(self, request_id, anchor_pos: int) -> list[int]:
        """Return the raw tokens immediately preceding ``anchor_pos``, newest first."""
        width = self.layout.max_ngram_size - 1
        raw = self.raw_history.get(request_id)
        if raw is None:
            raise KeyError(f"Engram raw history is missing for request {request_id!r}")
        offset = self.history_offsets.get(request_id, 0)
        if type(anchor_pos) is not int or not offset <= anchor_pos <= offset + len(raw):
            raise ValueError("Engram history anchor is outside the recorded token stream")
        local_end = anchor_pos - offset
        return [
            raw[local_end - shift] if local_end - shift >= 0 else -1
            for shift in range(1, width + 1)
        ]

    def hash_ids(self, token_ids, start_pos: int = 0, *, request_id=0) -> torch.Tensor:
        with profile_span("v41.HostEngram.hash_ids", cat="v41.engram", level="verbose"):
            ids = torch.as_tensor(token_ids, dtype=torch.int64, device="cpu")
            vocab_limit = self.token_map.numel()
            count = ids.numel()
            if ids.ndim != 1 or (count > 0 and (int(ids.min()) < 0 or int(ids.max()) >= vocab_limit)):
                raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
            history = self.history.get(request_id)
            hist_len = 0 if history is None else history.numel()
            raw = self.raw_history.get(request_id)
            offset = self.history_offsets.get(request_id, 0)
            if type(start_pos) is not int or not offset <= start_pos <= offset + hist_len:
                raise ValueError("Engram continuation requires all preceding token history")
            local_start = start_pos - offset
            new_len = local_start + count
            history_bufs = self._history_bufs()
            buf = history_bufs.get(request_id)
            if buf is None or new_len > buf.numel():
                # Double up to 128K tokens, then grow in bounded 128K increments
                # so long 1M contexts stay amortized O(L) without wasting 8 MiB/req.
                cur = 0 if buf is None else buf.numel()
                cap = max(new_len, 1024 if cur == 0 else cur + min(cur, 131072))
                new_buf = torch.empty(cap, dtype=torch.int64)
                if local_start > 0 and history is not None:
                    new_buf[:local_start].copy_(history[:local_start])
                buf = new_buf
                history_bufs[request_id] = buf
            if count > 0:
                buf[local_start:new_len].copy_(self.token_map[ids])
            self.history[request_id] = buf[:new_len]
            if raw is None:
                raw = []
                self.raw_history[request_id] = raw
            elif local_start < len(raw):
                del raw[local_start:]
            if isinstance(token_ids, (list, tuple)):
                raw.extend(token_ids)
            else:
                raw.extend(ids.tolist())
            if count == 0:
                return torch.empty(
                    (len(self.layout.layer_ids), 0, self.layout.hash_columns),
                    dtype=torch.int64,
                )
            max_ngram = self.layout.max_ngram_size
            lookback = []
            for shift in range(max_ngram):
                if local_start >= shift:
                    lookback.append(buf[local_start - shift : new_len - shift])
                else:
                    pad_count = min(count, shift - local_start)
                    col = torch.empty(count, dtype=torch.int64)
                    col[:pad_count].fill_(self.pad_id)
                    if pad_count < count:
                        col[pad_count:].copy_(buf[: count - pad_count])
                    lookback.append(col)
            tokens = torch.stack(lookback, dim=-1)
            products = tokens.unsqueeze(0) * self.multipliers.unsqueeze(1)
            rolling, hashes = products[..., 0], []
            for shift in range(1, max_ngram):
                rolling = torch.bitwise_xor(rolling, products[..., shift])
                hashes.append(rolling.unsqueeze(-1) % self.primes[:, shift - 1].unsqueeze(1))
            return torch.cat(hashes, dim=-1) + self.offsets.unsqueeze(1)

    def lookup(self, token_ids, capacity: int | None = None, start_pos: int = 0, *, request_id=0) -> torch.Tensor:
        with profile_span("v41.HostEngram.lookup", cat="v41.engram", level="verbose"):
            if capacity is None:
                capacity = len(token_ids)
            if len(token_ids) > capacity or capacity <= 0:
                raise ValueError("Engram rows must fit the current-token capacity")
            hashes = self.hash_ids(token_ids, start_pos, request_id=request_id)
            with profile_span("v41.allocate_lookup", cat="v41.engram", level="verbose"):
                result = torch.zeros((len(self.layout.layer_ids), capacity, self.layout.lookup_width), dtype=torch.bfloat16)
            for slot, layer in enumerate(self.layout.layer_ids):
                prefix = f"layers.{layer}.engram.embed."
                with profile_span("v41.table_read.weight", cat="v41.engram", level="verbose",
                                  args={"layer": layer, "tokens": len(token_ids)}):
                    rows = self.checkpoint.tensor_rows(prefix + "weight", hashes[slot])
                with profile_span("v41.table_read.scale", cat="v41.engram", level="verbose",
                                  args={"layer": layer, "tokens": len(token_ids)}):
                    scales = self.checkpoint.tensor_rows(prefix + "scale", hashes[slot])
                if rows.dtype != torch.float8_e4m3fn or rows.shape[-1] != self.layout.head_dim:
                    raise ValueError(f"unsupported native Engram table layout: {prefix}weight")
                if scales.dtype != torch.float8_e8m0fnu or scales.shape[-1] != self.layout.head_dim // 32:
                    raise ValueError(f"unsupported native Engram table scales: {prefix}scale")
                with profile_span("v41.decode_scales", cat="v41.engram", level="verbose",
                                  args={"layer": layer, "tokens": len(token_ids)}):
                    scale_values = torch.exp2(scales.view(torch.uint8).float() - 127.0)
                with profile_span("v41.dequantize", cat="v41.engram", level="verbose",
                                  args={"layer": layer, "tokens": len(token_ids)}):
                    values = rows.float() * scale_values.repeat_interleave(32, dim=-1)
                with profile_span("v41.pack_lookup", cat="v41.engram", level="verbose",
                                  args={"layer": layer, "tokens": len(token_ids)}):
                    result[slot, :len(token_ids)] = values.flatten(1).to(torch.bfloat16)
            return result

    def preview_hash_ids(
        self,
        token_ids,
        tail_compressed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute n-gram hash IDs for one chunk without mutating request history."""
        with profile_span("v41.HostEngram.preview_hash_ids", cat="v41.engram", level="verbose"):
            ids = torch.as_tensor(token_ids, dtype=torch.int64, device="cpu")
            vocab_limit = self.token_map.numel()
            count = ids.numel()
            if ids.ndim != 1 or (count > 0 and (int(ids.min()) < 0 or int(ids.max()) >= vocab_limit)):
                raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
            compressed_chunk = self.token_map[ids]
            if count == 0:
                return (
                    torch.empty((len(self.layout.layer_ids), 0, self.layout.hash_columns), dtype=torch.int64),
                    compressed_chunk,
                )
            max_ngram = self.layout.max_ngram_size
            if tail_compressed is not None and tail_compressed.numel() > 0:
                tail = tail_compressed[-(max_ngram - 1):]
                window = torch.cat((tail, compressed_chunk))
                local_start = tail.numel()
            else:
                window = compressed_chunk
                local_start = 0
            new_len = local_start + count
            lookback = []
            for shift in range(max_ngram):
                if local_start >= shift:
                    lookback.append(window[local_start - shift : new_len - shift])
                else:
                    pad_count = min(count, shift - local_start)
                    col = torch.empty(count, dtype=torch.int64)
                    col[:pad_count].fill_(self.pad_id)
                    if pad_count < count:
                        col[pad_count:].copy_(window[: count - pad_count])
                    lookback.append(col)
            tokens = torch.stack(lookback, dim=-1)
            products = tokens.unsqueeze(0) * self.multipliers.unsqueeze(1)
            rolling, hashes = products[..., 0], []
            for shift in range(1, max_ngram):
                rolling = torch.bitwise_xor(rolling, products[..., shift])
                hashes.append(rolling.unsqueeze(-1) % self.primes[:, shift - 1].unsqueeze(1))
            return torch.cat(hashes, dim=-1) + self.offsets.unsqueeze(1), compressed_chunk

    def commit_pre_hashed(
        self,
        request_id,
        start_pos: int,
        token_ids,
        compressed_chunk: torch.Tensor,
        *,
        shared_prefix_tokens: int = 0,
    ) -> None:
        """Append pre-computed compressed tokens into request history on the device lane."""
        if shared_prefix_tokens and request_id not in self.history:
            self.begin_replay(request_id, max(0, shared_prefix_tokens - 128))
        history = self.history.get(request_id)
        hist_len = 0 if history is None else history.numel()
        offset = self.history_offsets.get(request_id, 0)
        if type(start_pos) is not int or not offset <= start_pos <= offset + hist_len:
            raise ValueError("Engram continuation requires all preceding token history")
        local_start = start_pos - offset
        count = compressed_chunk.numel()
        new_len = local_start + count
        history_bufs = self._history_bufs()
        buf = history_bufs.get(request_id)
        if buf is None or new_len > buf.numel():
            cur = 0 if buf is None else buf.numel()
            cap = max(new_len, 1024 if cur == 0 else cur + min(cur, 131072))
            new_buf = torch.empty(cap, dtype=torch.int64)
            if local_start > 0 and history is not None:
                new_buf[:local_start].copy_(history[:local_start])
            buf = new_buf
            history_bufs[request_id] = buf
        if count > 0:
            buf[local_start:new_len].copy_(compressed_chunk)
        self.history[request_id] = buf[:new_len]
        raw = self.raw_history.get(request_id)
        if raw is None:
            raw = []
            self.raw_history[request_id] = raw
        elif local_start < len(raw):
            del raw[local_start:]
        if isinstance(token_ids, (list, tuple)):
            raw.extend(int(t) for t in token_ids)
        else:
            raw.extend(torch.as_tensor(token_ids, dtype=torch.int64, device="cpu").tolist())
