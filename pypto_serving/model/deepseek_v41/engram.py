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

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import io
import math
import mmap
import os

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


class _PackedEngramShardStream(io.RawIOBase):
    """Stream each layer's rank-local rows packed as [payload | scale], zero-padded."""

    _MT_MIN_ROWS = 256
    _PACK_WORKERS = 8
    _ADVISE_STEP_BYTES = 512 << 20

    def __init__(self, payload_spans, scale_spans, *, rank, shard_rows, payload_bytes, scale_bytes):
        super().__init__()
        self._files = ExitStack()
        self._position = 0
        self._payload_bytes = payload_bytes
        self._scale_bytes = scale_bytes
        self._row_bytes = payload_bytes + scale_bytes
        self._layer_bytes = shard_rows * self._row_bytes
        self._active_layer: int | None = None
        self._active_mms: tuple[mmap.mmap, ...] = ()
        self._active_p_arr: np.ndarray | None = None
        self._active_s_arr: np.ndarray | None = None
        self._active_p_u64: np.ndarray | None = None
        self._active_s_u64: np.ndarray | None = None
        self._active_p_mm: mmap.mmap | None = None
        self._active_s_mm: mmap.mmap | None = None
        self._active_advised_row = 0
        self._pool: ThreadPoolExecutor | None = None
        first_row = rank * shard_rows
        try:
            self._layers = []
            for p_span, s_span in zip(payload_spans, scale_spans, strict=True):
                p_path, p_offset, p_shape, _ = p_span
                s_path, s_offset, _, _ = s_span
                rows = max(0, min(shard_rows, p_shape[0] - first_row))
                if rows:
                    p_file = self._files.enter_context(open(p_path, "rb", buffering=0))
                    s_file = (
                        p_file if s_path == p_path
                        else self._files.enter_context(open(s_path, "rb", buffering=0))
                    )
                else:
                    p_file = s_file = None
                self._layers.append((
                    p_file, p_offset + first_row * payload_bytes,
                    s_file, s_offset + first_row * scale_bytes,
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

    def _shutdown_pool(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=True)

    def _release_active_layer(self):
        self._active_p_u64 = None
        self._active_s_u64 = None
        self._active_p_arr = None
        self._active_s_arr = None
        self._active_p_mm = None
        self._active_s_mm = None
        mms = self._active_mms
        self._active_mms = ()
        self._active_layer = None
        self._active_advised_row = 0
        for mm in mms:
            mm.close()

    def _activate_layer(self, layer: int):
        if self._active_layer == layer:
            return
        self._release_active_layer()
        p_file, p_base, s_file, s_base, live_rows = self._layers[layer]
        if not live_rows:
            self._active_layer = layer
            return
        p_size = os.fstat(p_file.fileno()).st_size
        s_size = os.fstat(s_file.fileno()).st_size
        p_end = p_base + live_rows * self._payload_bytes
        s_end = s_base + live_rows * self._scale_bytes
        if p_end > p_size or s_end > s_size:
            raise EOFError("truncated Engram checkpoint shard")
        p_mm = mmap.mmap(p_file.fileno(), 0, access=mmap.ACCESS_READ)
        mms: tuple[mmap.mmap, ...] = (p_mm,)
        p_arr = s_arr = p_u64 = s_u64 = None
        try:
            if s_file is p_file:
                s_mm = p_mm
            else:
                s_mm = mmap.mmap(s_file.fileno(), 0, access=mmap.ACCESS_READ)
                mms = (p_mm, s_mm)
            p_arr = np.frombuffer(
                p_mm, dtype=np.uint8, offset=p_base, count=live_rows * self._payload_bytes,
            ).reshape(live_rows, self._payload_bytes)
            s_arr = np.frombuffer(
                s_mm, dtype=np.uint8, offset=s_base, count=live_rows * self._scale_bytes,
            ).reshape(live_rows, self._scale_bytes)
            if (
                self._payload_bytes % 8 == 0
                and self._scale_bytes % 8 == 0
                and p_base % 8 == 0
                and s_base % 8 == 0
            ):
                p_u64 = p_arr.view(np.uint64)
                s_u64 = s_arr.view(np.uint64)
        except BaseException:
            p_arr = s_arr = p_u64 = s_u64 = None
            for mm in mms:
                mm.close()
            raise
        self._active_mms = mms
        self._active_p_mm = p_mm
        self._active_s_mm = s_mm
        self._active_p_arr = p_arr
        self._active_s_arr = s_arr
        self._active_p_u64 = p_u64
        self._active_s_u64 = s_u64
        p_arr = s_arr = p_u64 = s_u64 = None
        self._active_layer = layer
        self._active_advised_row = 0

    def _advise_consumed(self, layer: int, consumed_row: int, *, force: bool = False):
        if consumed_row <= self._active_advised_row:
            return
        if not force:
            advise_rows = max(1, self._ADVISE_STEP_BYTES // self._payload_bytes)
            if consumed_row - self._active_advised_row < advise_rows:
                return
        if not hasattr(mmap, "MADV_DONTNEED"):
            return
        _, p_base, _, s_base, _ = self._layers[layer]
        page = mmap.PAGESIZE
        p_start = ((p_base + self._active_advised_row * self._payload_bytes + page - 1) // page) * page
        p_end = ((p_base + consumed_row * self._payload_bytes) // page) * page
        s_start = ((s_base + self._active_advised_row * self._scale_bytes + page - 1) // page) * page
        s_end = ((s_base + consumed_row * self._scale_bytes) // page) * page
        try:
            if p_end > p_start and self._active_p_mm is not None:
                self._active_p_mm.madvise(mmap.MADV_DONTNEED, p_start, p_end - p_start)
            if s_end > s_start and self._active_s_mm is not None:
                self._active_s_mm.madvise(mmap.MADV_DONTNEED, s_start, s_end - s_start)
        except (OSError, ValueError):
            pass
        self._active_advised_row = consumed_row

    def _pack_partial_row(self, row: int, row_offset: int, take: int, target, dst_pos: int):
        p_arr = self._active_p_arr
        s_arr = self._active_s_arr
        try:
            p_bytes = self._payload_bytes
            if row_offset < p_bytes:
                p_take = min(take, p_bytes - row_offset)
                target[dst_pos:dst_pos + p_take] = p_arr[row, row_offset:row_offset + p_take]
                dst_pos += p_take
                take -= p_take
                row_offset = 0
            else:
                row_offset -= p_bytes
            if take:
                target[dst_pos:dst_pos + take] = s_arr[row, row_offset:row_offset + take]
        finally:
            p_arr = s_arr = None

    @staticmethod
    def _copy_chunk(state_box: list, i0: int, i1: int):
        # Unpack views inside the worker frame so the executor's _WorkItem.args
        # never retains mmap/target exports after future.set_result().
        dst = src_p = src_s = None
        try:
            dst, src_p, src_s, row, p_cols = state_box[0]
            dst[i0:i1, :p_cols] = src_p[row + i0:row + i1]
            dst[i0:i1, p_cols:] = src_s[row + i0:row + i1]
        finally:
            dst = src_p = src_s = None

    def _pack_full_rows(self, row: int, full_rows: int, target_slice):
        p_arr = s_arr = p_u64 = s_u64 = src_p = src_s = dst = dst_u8 = None
        try:
            p_arr = self._active_p_arr
            s_arr = self._active_s_arr
            p_u64 = self._active_p_u64
            s_u64 = self._active_s_u64
            dst_u8 = np.frombuffer(target_slice, dtype=np.uint8)
            use_u64 = (
                p_u64 is not None
                and s_u64 is not None
                and (dst_u8.ctypes.data % 8 == 0)
            )
            if use_u64:
                p_cols = self._payload_bytes // 8
                row_cols = self._row_bytes // 8
                dst = dst_u8.view(np.uint64).reshape(full_rows, row_cols)
                src_p = p_u64
                src_s = s_u64
            else:
                p_cols = self._payload_bytes
                dst = dst_u8.reshape(full_rows, self._row_bytes)
                src_p = p_arr
                src_s = s_arr
            if full_rows < self._MT_MIN_ROWS:
                dst[:, :p_cols] = src_p[row:row + full_rows]
                dst[:, p_cols:] = src_s[row:row + full_rows]
            else:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self._PACK_WORKERS, thread_name_prefix="v41-engram-pack",
                    )
                step = (full_rows + self._PACK_WORKERS - 1) // self._PACK_WORKERS
                state_box = [(dst, src_p, src_s, row, p_cols)]
                futures = []
                try:
                    for i0 in range(0, full_rows, step):
                        futures.append(
                            self._pool.submit(self._copy_chunk, state_box, i0, min(i0 + step, full_rows))
                        )
                    for future in futures:
                        future.result()
                finally:
                    for future in futures:
                        future.cancel()
                    for future in futures:
                        try:
                            future.result()
                        except BaseException:
                            pass
                    state_box.clear()
        finally:
            p_arr = s_arr = p_u64 = s_u64 = src_p = src_s = dst = dst_u8 = None

    def readinto(self, buffer):
        position = self.tell()
        if position >= self._size or not len(buffer):
            return 0
        layer, offset = divmod(position, self._layer_bytes)
        _, _, _, _, live_rows = self._layers[layer]
        data_bytes = live_rows * self._row_bytes
        with memoryview(buffer).cast("B") as target:
            if offset < data_bytes:
                self._activate_layer(layer)
                limit = min(len(target), data_bytes - offset)
                start_row, row_offset = divmod(offset, self._row_bytes)
                pos = 0
                row = start_row
                if row_offset:
                    take = min(self._row_bytes - row_offset, limit)
                    self._pack_partial_row(row, row_offset, take, target, 0)
                    pos += take
                    if row_offset + take == self._row_bytes:
                        row += 1
                full_rows = (limit - pos) // self._row_bytes
                if full_rows:
                    end_pos = pos + full_rows * self._row_bytes
                    with target[pos:end_pos] as inner:
                        self._pack_full_rows(row, full_rows, inner)
                    pos = end_pos
                    row += full_rows
                rem = limit - pos
                if rem:
                    self._pack_partial_row(row, 0, rem, target, pos)
                count = limit
                if offset + count == data_bytes:
                    self._advise_consumed(layer, live_rows, force=True)
                    self._release_active_layer()
                else:
                    self._advise_consumed(layer, row)
            else:
                count = min(len(target), self._layer_bytes - offset)
                with target[:count] as pad_view:
                    np.frombuffer(pad_view, dtype=np.uint8).fill(0)
        self._position += count
        if self._position >= self._size:
            self._release_active_layer()
            self._shutdown_pool()
        return count

    def close(self):
        try:
            self._shutdown_pool()
        finally:
            try:
                self._release_active_layer()
            finally:
                self._files.close()
                super().close()


class EngramWindowSources:
    """Validate checkpoint spans and bind packed 264B rows to the Host window."""

    def __init__(self, store, layout, ranks, *, compiled_rows):
        self.ranks = ranks
        self.num_layers = len(layout.layer_ids)
        self.head_dim = layout.head_dim
        self.scale_bytes = layout.head_dim // 32
        self.row_bytes = self.head_dim + self.scale_bytes
        self.shard_rows = (max(layout.num_embeddings) + ranks - 1) // ranks
        if compiled_rows != self.shard_rows * ranks:
            raise ValueError("Engram table shape must match the forward compilation")
        if self.num_layers != len(layout.num_embeddings):
            raise ValueError("Engram requires a table size for each layer")
        self._payload_spans = []
        self._scale_spans = []
        for layer, rows in zip(layout.layer_ids, layout.num_embeddings, strict=True):
            p_name = f"layers.{layer}.engram.embed.weight"
            p_span = store.tensor_span(p_name)
            if p_span[2:] != ((rows, self.head_dim), torch.float8_e4m3fn):
                raise ValueError(f"unsupported Engram checkpoint layout: {p_name}")
            s_name = f"layers.{layer}.engram.embed.scale"
            s_span = store.tensor_span(s_name)
            if s_span[2:] != ((rows, self.scale_bytes), torch.float8_e8m0fnu):
                raise ValueError(f"unsupported Engram checkpoint layout: {s_name}")
            self._payload_spans.append(p_span)
            self._scale_spans.append(s_span)

    def domain_buffer_specs(self):
        """Return Host CommDomain buffer specs matching ``open()`` keys."""
        from pypto import DataType
        from pypto.runtime import DomainBufferSpec

        rows = self.num_layers * self.shard_rows
        return (
            DomainBufferSpec("engram_payload", (rows, self.row_bytes), DataType.UINT8),
        )

    @contextmanager
    def open(self):
        with ExitStack() as files:
            yield {
                "engram_payload": tuple(
                    files.enter_context(_PackedEngramShardStream(
                        self._payload_spans, self._scale_spans,
                        rank=rank, shard_rows=self.shard_rows,
                        payload_bytes=self.head_dim, scale_bytes=self.scale_bytes,
                    ))
                    for rank in range(self.ranks)
                )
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
        self.pad_token_id = pad_token_id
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

    def seed_continuation(
        self, request_id, prompt_token_ids, *, prompt_length: int | None = None
    ) -> None:
        """Restore the Engram tail at its original absolute positions."""
        if request_id in self.history or request_id in self.raw_history or not prompt_token_ids:
            raise ValueError("Engram continuation requires a fresh request with a prompt")
        width = self.layout.max_ngram_size - 1
        if prompt_length is None:
            total_length = len(prompt_token_ids)
        else:
            if type(prompt_length) is not int or prompt_length < len(prompt_token_ids):
                raise ValueError("Engram continuation prompt_length must cover provided tail tokens")
            if len(prompt_token_ids) < min(prompt_length, width):
                raise ValueError("Engram continuation tail is shorter than the required n-gram history")
            total_length = prompt_length
        take = min(len(prompt_token_ids), width)
        tail = prompt_token_ids[-take:] if take > 0 else ()
        start = total_length - len(tail)
        ids = torch.as_tensor(tail, dtype=torch.int64, device="cpu")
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
            return self._compute_ngram_hashes(buf.numpy(), local_start, count)

    def _compute_ngram_hashes(self, buf_np: np.ndarray, local_start: int, count: int) -> torch.Tensor:
        """Compute n-gram hash table rows in NumPy to avoid PyTorch OpenMP wakeups."""
        max_ngram = self.layout.max_ngram_size
        mult_np = self.multipliers.numpy()
        primes_np = self.primes.numpy()
        offsets_np = self.offsets.numpy()
        n_layers = mult_np.shape[0]
        new_len = local_start + count
        heads_per_shift = primes_np.shape[2]
        out = np.empty((n_layers, count, (max_ngram - 1) * heads_per_shift), dtype=np.int64)
        with np.errstate(over="ignore"):
            col0 = buf_np[local_start:new_len]
            rolling = col0[None, :] * mult_np[:, 0:1]
            for shift in range(1, max_ngram):
                if local_start >= shift:
                    col = buf_np[local_start - shift : new_len - shift]
                else:
                    pad_count = min(count, shift - local_start)
                    col = np.empty(count, dtype=np.int64)
                    col[:pad_count] = self.pad_id
                    if pad_count < count:
                        col[pad_count:] = buf_np[: count - pad_count]
                rolling = np.bitwise_xor(rolling, col[None, :] * mult_np[:, shift : shift + 1])
                col_off = (shift - 1) * heads_per_shift
                np.remainder(
                    rolling[:, :, None],
                    primes_np[:, shift - 1, None, :],
                    out=out[:, :, col_off : col_off + heads_per_shift],
                )
            out += offsets_np[:, None, :]
        return torch.from_numpy(out)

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
                window_np = np.concatenate((tail.numpy(), compressed_chunk.numpy()))
                local_start = tail.numel()
            else:
                window_np = compressed_chunk.numpy()
                local_start = 0
            return self._compute_ngram_hashes(window_np, local_start, count), compressed_chunk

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
