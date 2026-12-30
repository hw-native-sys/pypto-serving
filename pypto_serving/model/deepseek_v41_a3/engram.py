# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-side Engram n-gram hashing and row lookup for DeepSeek V4.1 A3."""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import io
import math
import mmap
import os

import numpy as np
import torch

from pypto_serving.tools.profile import profile_span

from .weights import ENGRAM_SHARD_ROWS, V41_A3_DEFAULTS


class _EngramShardStream(io.RawIOBase):
    """Expose rank-local INT8/FP32 Engram rows as one persistent byte stream."""

    _MT_MIN_BYTES = 8 << 20
    _COPY_WORKERS = 8
    _ADVISE_STEP_BYTES = 512 << 20

    def __init__(
        self,
        spans,
        *,
        rank: int,
        shard_rows: int,
        row_bytes: int,
        copy_pool: ThreadPoolExecutor | None = None,
    ):
        super().__init__()
        self._files = ExitStack()
        self._position = 0
        self._layer_bytes = shard_rows * row_bytes
        self._active_layer: int | None = None
        self._active_mm: mmap.mmap | None = None
        self._active_arr: np.ndarray | None = None
        self._active_advised_offset = 0
        self._pool: ThreadPoolExecutor | None = copy_pool
        self._owns_pool = copy_pool is None
        first_row = rank * shard_rows
        try:
            self._layers = []
            for path, offset, shape, _dtype in spans:
                rows = max(0, min(shard_rows, shape[0] - first_row))
                file = self._files.enter_context(open(path, "rb", buffering=0)) if rows else None
                self._layers.append((file, offset + first_row * row_bytes, rows * row_bytes))
        except BaseException:
            self.close()
            raise

    @property
    def _size(self) -> int:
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

    def _shutdown_pool(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None and getattr(self, "_owns_pool", False):
            self._pool = None
            pool.shutdown(wait=True)

    def _release_active_layer(self) -> None:
        self._active_arr = None
        mm = self._active_mm
        self._active_mm = None
        self._active_layer = None
        self._active_advised_offset = 0
        if mm is not None:
            mm.close()

    def _activate_layer(self, layer: int) -> None:
        if self._active_layer == layer:
            return
        self._release_active_layer()
        file, start, data_bytes = self._layers[layer]
        if not data_bytes:
            self._active_layer = layer
            return
        file_size = os.fstat(file.fileno()).st_size
        if start + data_bytes > file_size:
            raise EOFError("truncated Engram checkpoint shard")
        mm = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        arr: np.ndarray | None = None
        try:
            arr = np.frombuffer(mm, dtype=np.uint8, offset=start, count=data_bytes)
        except BaseException:
            arr = None
            mm.close()
            raise
        self._active_mm = mm
        self._active_arr = arr
        arr = None
        self._active_layer = layer
        self._active_advised_offset = 0

    def _advise_consumed(self, layer: int, consumed_offset: int, *, force: bool = False) -> None:
        if consumed_offset <= self._active_advised_offset:
            return
        if not force and consumed_offset - self._active_advised_offset < self._ADVISE_STEP_BYTES:
            return
        if not hasattr(mmap, "MADV_DONTNEED") or self._active_mm is None:
            return
        _, start, _ = self._layers[layer]
        page = mmap.PAGESIZE
        adv_start = ((start + self._active_advised_offset + page - 1) // page) * page
        adv_end = ((start + consumed_offset) // page) * page
        if adv_end > adv_start:
            try:
                self._active_mm.madvise(mmap.MADV_DONTNEED, adv_start, adv_end - adv_start)
            except (OSError, ValueError):
                pass
        self._active_advised_offset = consumed_offset

    @staticmethod
    def _copy_chunk(state_box: list, i0: int, i1: int) -> None:
        # Unpack views inside the worker frame so executor _WorkItem args never
        # retain mmap or caller buffer exports after future completion.
        dst = src = None
        try:
            dst, src, base_offset = state_box[0]
            dst[i0:i1] = src[base_offset + i0:base_offset + i1]
        finally:
            dst = src = None

    def _copy_bytes(self, offset: int, count: int, target_slice) -> None:
        src = dst = None
        try:
            src = self._active_arr
            dst = np.frombuffer(target_slice, dtype=np.uint8, count=count)
            if count < self._MT_MIN_BYTES:
                dst[:] = src[offset:offset + count]
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self._COPY_WORKERS,
                    thread_name_prefix="a3-engram-copy",
                )
            step = (count + self._COPY_WORKERS - 1) // self._COPY_WORKERS
            state_box = [(dst, src, offset)]
            futures = []
            try:
                for i0 in range(0, count, step):
                    futures.append(
                        self._pool.submit(self._copy_chunk, state_box, i0, min(i0 + step, count))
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
            src = dst = None

    def readinto(self, buffer):
        position = self.tell()
        if position >= self._size or not len(buffer):
            return 0
        layer, offset = divmod(position, self._layer_bytes)
        _, _, data_bytes = self._layers[layer]
        with memoryview(buffer).cast("B") as target:
            if offset < data_bytes:
                self._activate_layer(layer)
                count = min(len(target), data_bytes - offset)
                with target[:count] as inner:
                    self._copy_bytes(offset, count, inner)
                if offset + count == data_bytes:
                    self._advise_consumed(layer, data_bytes, force=True)
                    self._release_active_layer()
                else:
                    self._advise_consumed(layer, offset + count)
            else:
                count = min(len(target), self._layer_bytes - offset)
                pad_arr = None
                with target[:count] as pad_view:
                    try:
                        pad_arr = np.frombuffer(pad_view, dtype=np.uint8)
                        pad_arr.fill(0)
                    finally:
                        pad_arr = None
        self._position += count
        if self._position >= self._size:
            self._release_active_layer()
            self._shutdown_pool()
        return count

    def close(self):
        try:
            self._release_active_layer()
        finally:
            try:
                self._shutdown_pool()
            finally:
                self._files.close()
                super().close()


class EngramWindowSources:
    """Bind checkpoint row spans to a device-side A3 Engram lookup domain."""

    def __init__(self, checkpoint, *, ranks: int, compiled_rows: int):
        self.ranks = ranks
        self.num_layers = len(V41_A3_DEFAULTS.engram_layer_ids)
        self.head_dim = V41_A3_DEFAULTS.engram_head_dim
        self.shard_rows = ENGRAM_SHARD_ROWS
        if compiled_rows != self.shard_rows * ranks:
            raise ValueError("A3 Engram table shape must match the forward compilation")
        self._bindings = {}
        # Device Engram lookup decodes 1-byte E8M0 scales directly from a
        # DataType.UINT8 window; reject wider scale formats up front.
        fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
        scale_dtypes = (fp8_e8m0, torch.uint8) if fp8_e8m0 is not None else (torch.uint8,)
        for key, field, columns, row_bytes, dtype in (
            ("engram_payload", "weight", self.head_dim, self.head_dim, torch.int8),
            ("engram_scales", "scale", self.head_dim // 32, None, scale_dtypes),
        ):
            spans = []
            span_row_bytes = row_bytes
            for layer, rows in zip(V41_A3_DEFAULTS.engram_layer_ids, V41_A3_DEFAULTS.engram_num_embeddings, strict=True):
                name = f"layers.{layer}.engram.embed.{field}"
                span = checkpoint.tensor_span(name)
                expected = dtype if isinstance(dtype, tuple) else (dtype,)
                if span[2] != (rows, columns) or span[3] not in expected:
                    raise ValueError(f"unsupported A3 Engram checkpoint layout: {name}")
                current_row_bytes = columns * torch.empty((), dtype=span[3]).element_size()
                if span_row_bytes is None:
                    span_row_bytes = current_row_bytes
                elif span_row_bytes != current_row_bytes:
                    raise ValueError("Engram tables must use one scale dtype across layers")
                spans.append(span)
            self._bindings[key] = (spans, int(span_row_bytes))

    def domain_buffer_specs(self):
        from pypto import DataType
        from pypto.runtime import DomainBufferSpec

        rows = self.num_layers * self.shard_rows
        return (
            DomainBufferSpec("engram_scales", (rows, self.head_dim // 32), DataType.UINT8),
            DomainBufferSpec("engram_payload", (rows, self.head_dim), DataType.UINT8),
        )

    @contextmanager
    def open(self):
        with ExitStack() as files:
            copy_pool = files.enter_context(
                ThreadPoolExecutor(
                    max_workers=_EngramShardStream._COPY_WORKERS,
                    thread_name_prefix="a3-engram-copy",
                )
            )
            yield {
                key: tuple(
                    files.enter_context(_EngramShardStream(
                        spans,
                        rank=rank,
                        shard_rows=self.shard_rows,
                        row_bytes=row_bytes,
                        copy_pool=copy_pool,
                    ))
                    for rank in range(self.ranks)
                )
                for key, (spans, row_bytes) in self._bindings.items()
            }


class HostEngram:
    """Hash text history and read selected INT8 checkpoint table rows on CPU.

    Each request_id owns its compressed-token history; ``start_pos=0`` resets
    that request, and continuation requires all preceding token history.
    """

    def __init__(self, checkpoint, tokenizer, *, config=V41_A3_DEFAULTS, engram_ops=None):
        from tokenizers import Regex, normalizers

        self.checkpoint = checkpoint
        self.config = config
        self._engram_ops = engram_ops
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
        keys: dict[str, int] = {}
        token_map: list[int] = []
        for token in range(tokenizer.get_vocab_size(with_added_tokens=True)):
            text = tokenizer.decode([token], skip_special_tokens=False)
            key = tokenizer.id_to_token(token) if "\ufffd" in text else normalizer.normalize_str(text) or text
            token_map.append(keys.setdefault(key, len(keys)))
        if len(keys) != config.engram_compressed_vocab_size:
            raise ValueError(f"Engram compressed vocabulary has {len(keys)} entries")
        self.token_map = torch.tensor(token_map, dtype=torch.int64)
        self.pad_id = token_map[config.engram_pad_token_id]
        # Keep the committed compressed stream mutable so decode hashing only
        # materializes the short n-gram context, not the whole prompt prefix.
        self._history_storage: dict[object, array] = {}
        self.history: dict[object, torch.Tensor] = {}

        primes: list[list[int]] = []
        seen: set[int] = set()
        for _layer in config.engram_layer_ids:
            buckets: list[int] = []
            for _ in range(config.engram_max_ngram_size - 1):
                candidate = config.engram_vocab_size - 1
                for _ in range(config.engram_n_heads):
                    candidate += 1
                    while candidate in seen or any(
                        candidate % d == 0 for d in range(2, math.isqrt(candidate) + 1)
                    ):
                        candidate += 1
                    seen.add(candidate)
                    buckets.append(candidate)
            primes.append(buckets)
        if tuple(map(sum, primes)) != config.engram_num_embeddings:
            raise ValueError("Engram prime buckets do not match checkpoint table sizes")
        self.primes = torch.tensor(primes, dtype=torch.int64)
        self.offsets = self.primes.cumsum(-1) - self.primes
        bound = max(1, (np.iinfo(np.int64).max // len(keys)) // 2)
        self.multipliers = torch.stack([
            torch.from_numpy(
                np.random.default_rng(10007 * layer).integers(
                    0, bound, size=config.engram_max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
            )
            for layer in config.engram_layer_ids
        ])

    def _compute_hashes(
        self, token_ids, start_pos: int = 0, *, request_id: object = 0, commit: bool = True
    ) -> torch.Tensor:
        ids = torch.as_tensor(token_ids, device="cpu")
        if ids.numel() and ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Engram token IDs must have an integer dtype")
        ids = ids.long()
        if ids.ndim != 1 or bool(((ids < 0) | (ids >= self.token_map.numel())).any()):
            raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")

        storage = getattr(self, "_history_storage", None)
        if storage is not None:
            # Every hash only looks back max_ngram_size - 1 compressed tokens.
            # Keep a compact mutable stream for continuation validation and
            # truncate/append it in place when speculative work is committed.
            history_values = storage.get(request_id)
            if history_values is None:
                history_values = array("q")
            history_size = len(history_values)
            if isinstance(start_pos, bool) or not isinstance(start_pos, int) or not 0 <= start_pos <= history_size:
                raise ValueError("Engram continuation requires all preceding token history")
            depth = self.config.engram_max_ngram_size
            context_start = max(0, start_pos - depth + 1)
            preceding = torch.tensor(
                history_values[context_start:start_pos], dtype=torch.int64, device="cpu"
            )
            current = self.token_map[ids]

            if self._engram_ops is not None and ids.numel():
                recent = self._engram_ops.engram_token_windows(current, preceding, self.pad_id)
                hashes = self._engram_ops.engram_hash_rows(recent, self.multipliers, self.primes)
            else:
                # `positions` are absolute so the pad condition remains
                # identical to the full-prefix implementation.  `source` is
                # translated into the short local context before gathering.
                positions = torch.arange(start_pos, start_pos + current.numel(), dtype=torch.int64)
                context = torch.cat((preceding, current))
                local_positions = positions - context_start
                lookback = []
                for shift in range(depth):
                    source = (local_positions - shift).clamp_min(0)
                    values = context[source]
                    lookback.append(torch.where(positions >= shift, values, self.pad_id))
                tokens = torch.stack(lookback, dim=-1)
                products = tokens.unsqueeze(0) * self.multipliers.unsqueeze(1)
                rolling, parts = products[..., 0], []
                for shift in range(1, depth):
                    rolling = torch.bitwise_xor(rolling, products[..., shift])
                    begin = (shift - 1) * self.config.engram_n_heads
                    layer_primes = self.primes[:, begin : begin + self.config.engram_n_heads].unsqueeze(1)
                    parts.append(rolling.unsqueeze(-1) % layer_primes)
                hashes = torch.cat(parts, dim=-1) + self.offsets.unsqueeze(1)

            if commit:
                del history_values[start_pos:]
                history_values.extend(current.tolist())
                storage[request_id] = history_values
            return hashes

        history = self.history.get(request_id, torch.empty(0, dtype=torch.int64))
        if isinstance(start_pos, bool) or not isinstance(start_pos, int) or not 0 <= start_pos <= history.numel():
            raise ValueError("Engram continuation requires all preceding token history")
        preceding = history[:start_pos]
        current = self.token_map[ids]
        compressed = torch.cat((preceding, current))

        if self._engram_ops is not None and ids.numel():
            recent = self._engram_ops.engram_token_windows(current, preceding, self.pad_id)
            hashes = self._engram_ops.engram_hash_rows(recent, self.multipliers, self.primes)
        else:
            positions = torch.arange(start_pos, compressed.numel())
            lookback = []
            for shift in range(self.config.engram_max_ngram_size):
                source = (positions - shift).clamp_min(0)
                values = compressed[source]
                lookback.append(torch.where(positions >= shift, values, self.pad_id))
            tokens = torch.stack(lookback, dim=-1)
            products = tokens.unsqueeze(0) * self.multipliers.unsqueeze(1)
            rolling, parts = products[..., 0], []
            for shift in range(1, self.config.engram_max_ngram_size):
                rolling = torch.bitwise_xor(rolling, products[..., shift])
                begin = (shift - 1) * self.config.engram_n_heads
                layer_primes = self.primes[:, begin : begin + self.config.engram_n_heads].unsqueeze(1)
                parts.append(rolling.unsqueeze(-1) % layer_primes)
            hashes = torch.cat(parts, dim=-1) + self.offsets.unsqueeze(1)

        if commit:
            self.history[request_id] = compressed
        return hashes

    def hash_ids(self, token_ids, start_pos: int = 0, *, request_id: object = 0) -> torch.Tensor:
        """Return [layer, token, hash column] IDs and commit the current text history."""
        with profile_span("a3.HostEngram.hash_ids", cat="a3.engram", level="verbose"):
            return self._compute_hashes(token_ids, start_pos, request_id=request_id, commit=True)

    def commit_tokens(self, token_ids, start_pos: int = 0, *, request_id: object = 0) -> None:
        """Commit accepted tokens without recomputing hash rows."""
        with profile_span("a3.HostEngram.commit_history", cat="a3.engram", level="verbose"):
            storage = getattr(self, "_history_storage", None)
            # Initial PD history arrives as a full prompt. Avoid boxing every mapped
            # int64 in a Python list before appending it to the request's array.
            if (type(start_pos) is int and start_pos == 0 and storage is not None
                    and isinstance(token_ids, (tuple, list)) and len(token_ids) >= 128
                    and self.token_map.device.type == "cpu" and self.token_map.dtype == torch.int64):
                prompt = np.asarray(token_ids)
                history = array("q")
                if prompt.ndim == 1 and prompt.dtype in (np.int32, np.int64) and history.itemsize == 8:
                    if prompt.min() < 0 or prompt.max() >= self.token_map.numel():
                        raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
                    history.frombytes(memoryview(self.token_map.numpy()[prompt]).cast("B"))
                    storage[request_id] = history
                    return

            ids = torch.as_tensor(token_ids, device="cpu")
            if ids.numel() and ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("Engram token IDs must have an integer dtype")
            ids = ids.long()
            if ids.ndim != 1 or bool(((ids < 0) | (ids >= self.token_map.numel())).any()):
                raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")

            if storage is None:
                self._compute_hashes(ids, start_pos, request_id=request_id, commit=True)
                return
            history = storage.get(request_id)
            if history is None:
                history = array("q")
            if isinstance(start_pos, bool) or not isinstance(start_pos, int) or not 0 <= start_pos <= len(history):
                raise ValueError("Engram continuation requires all preceding token history")
            del history[start_pos:]
            history.extend(self.token_map[ids].tolist())
            storage[request_id] = history

    def _hash_batch(self, token_ids, start_positions, request_ids, *, commit: bool = True):
        if len(token_ids) != len(start_positions) or len(token_ids) != len(request_ids):
            raise ValueError("Engram batch inputs must have matching request counts")
        if not token_ids:
            return []
        with profile_span(
            "a3.HostEngram.hash_batch",
            cat="a3.engram",
            level="verbose",
            args={"requests": len(token_ids), "tokens": sum(len(ids) for ids in token_ids)},
        ):
            # Decode waves are normally one token per request.  Build their
            # n-gram windows as one tensor so the hash arithmetic runs once for
            # the whole DP wave instead of once per request.
            storage = getattr(self, "_history_storage", None)
            if storage is not None and all(len(ids) == 1 for ids in token_ids):
                request_ids_unique = len(set(request_ids)) == len(request_ids)
                if request_ids_unique:
                    depth = self.config.engram_max_ngram_size
                    rows = []
                    compressed_ids = []
                    for ids, start, request_id in zip(token_ids, start_positions, request_ids, strict=True):
                        raw = torch.as_tensor(ids, device="cpu")
                        if raw.ndim != 1 or raw.dtype not in (torch.int32, torch.int64):
                            raise ValueError("Engram token IDs must have an integer dtype")
                        raw = raw.long()
                        if bool(((raw < 0) | (raw >= self.token_map.numel())).any()):
                            raise ValueError("Engram requires a one-dimensional sequence of valid token IDs")
                        history = storage.get(request_id)
                        if history is None:
                            history = array("q")
                        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start <= len(history):
                            raise ValueError("Engram continuation requires all preceding token history")
                        tail = history[max(0, start - depth + 1):start]
                        compressed = int(self.token_map[raw[0]])
                        compressed_ids.append(compressed)
                        # Match current-token-first ordering expected by engram_hash_rows.
                        rows.append(
                            [compressed] + list(reversed(tail)) + [self.pad_id] * (depth - 1 - len(tail))
                        )

                    recent = torch.tensor(rows, dtype=torch.int64, device="cpu")
                    if self._engram_ops is not None:
                        hashes = self._engram_ops.engram_hash_rows(recent, self.multipliers, self.primes)
                    else:
                        products = recent.unsqueeze(0) * self.multipliers.unsqueeze(1)
                        rolling, parts = products[..., 0], []
                        for shift in range(1, depth):
                            rolling = torch.bitwise_xor(rolling, products[..., shift])
                            begin = (shift - 1) * self.config.engram_n_heads
                            layer_primes = self.primes[:, begin : begin + self.config.engram_n_heads].unsqueeze(1)
                            parts.append(rolling.unsqueeze(-1) % layer_primes)
                        hashes = torch.cat(parts, dim=-1) + self.offsets.unsqueeze(1)
                    if commit:
                        for start, request_id, compressed in zip(
                            start_positions, request_ids, compressed_ids, strict=True
                        ):
                            history = storage.get(request_id)
                            if history is None:
                                history = array("q")
                                storage[request_id] = history
                            del history[start:]
                            history.append(compressed)
                    return [hashes[:, index:index + 1, :] for index in range(len(token_ids))]
            return [
                self._compute_hashes(ids, start, request_id=request_id, commit=commit)
                for ids, start, request_id in zip(token_ids, start_positions, request_ids, strict=True)
            ]

    def hash_batch(
        self,
        token_ids,
        start_positions,
        request_ids,
        *,
        commit: bool = True,
    ) -> torch.Tensor:
        """Hash a wave of request fragments and return them in token order."""
        hashes = self._hash_batch(token_ids, start_positions, request_ids, commit=commit)
        layers = len(self.config.engram_layer_ids)
        columns = self.primes.shape[1]
        if not hashes:
            return torch.empty((layers, 0, columns), dtype=torch.int64)
        return torch.cat(hashes, dim=1)

    def read_dequantized_rows(self, layer_id: int, row_ids: torch.Tensor) -> torch.Tensor:
        """Read and dequantize selected INT8/FP32 Engram rows for one Engram layer."""
        prefix = f"layers.{layer_id}.engram.embed."
        rows = self.checkpoint.tensor_rows(prefix + "weight", row_ids)
        scales = self.checkpoint.tensor_rows(prefix + "scale", row_ids)
        head_dim = self.config.engram_head_dim
        if rows.dtype != torch.int8 or rows.shape[-1] != head_dim:
            raise ValueError(f"unsupported native Engram table layout: {prefix}weight")
        fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
        valid_scale_dtypes = (torch.float32, fp8_e8m0) if fp8_e8m0 is not None else (torch.float32,)
        if scales.dtype not in valid_scale_dtypes or scales.shape[-1] != head_dim // 32:
            raise ValueError(f"unsupported native Engram table scales: {prefix}scale")
        scale_values = scales.float()
        if self._engram_ops is not None:
            return self._engram_ops.dequantize_engram_rows(rows, scale_values)
        groups = rows.unflatten(-1, (-1, 32))
        return (groups * scale_values.unsqueeze(-1)).bfloat16().flatten(1)

    def lookup(
        self,
        token_ids,
        capacity: int,
        start_pos: int = 0,
        *,
        request_id: object = 0,
        commit: bool = True,
    ) -> torch.Tensor:
        """Read dense [2, capacity, 6144] BF16 Engram rows for Decode."""
        if len(token_ids) > capacity or capacity <= 0:
            raise ValueError("Engram rows must fit the current-token capacity")
        active = self.lookup_batch(
            (token_ids,),
            (start_pos,),
            (request_id,),
            commit=commit,
        )
        layers = len(self.config.engram_layer_ids)
        width = self.primes.shape[1] * self.config.engram_head_dim
        result = torch.zeros((layers, capacity, width), dtype=torch.bfloat16)
        if active.numel():
            result[:, : len(token_ids)].copy_(active)
        return result

    def lookup_batch(
        self,
        token_ids,
        start_positions,
        request_ids,
        *,
        commit: bool = True,
    ) -> torch.Tensor:
        """Read one contiguous Engram wave for several requests.

        ``token_ids`` is a sequence of one-dimensional token sequences.  The
        returned tensor has shape ``[layers, sum(tokens), lookup_width]`` in
        request order.  Hash state is updated once per request, while table
        rows are gathered in one call per Engram layer.  This is the hot path
        used by A3 Decode where a DP wave contains many one-token requests.
        """
        if len(token_ids) != len(start_positions) or len(token_ids) != len(request_ids):
            raise ValueError("Engram batch inputs must have matching request counts")
        layers = len(self.config.engram_layer_ids)
        width = self.primes.shape[1] * self.config.engram_head_dim
        if not token_ids:
            return torch.empty((layers, 0, width), dtype=torch.bfloat16)

        hashes = self._hash_batch(token_ids, start_positions, request_ids, commit=commit)
        counts = [int(value.shape[1]) for value in hashes]
        total = sum(counts)
        result = torch.zeros((layers, total, width), dtype=torch.bfloat16)
        if total == 0:
            return result

        # A single mapped-file gather per layer is materially cheaper than
        # opening and dequantizing rows once per request.  Small decode waves
        # additionally deduplicate repeated rows below.
        with profile_span(
            "a3.HostEngram.table_batch",
            cat="a3.engram",
            level="verbose",
            args={"layers": layers, "rows": total * self.primes.shape[1]},
        ):
            for slot, layer in enumerate(self.config.engram_layer_ids):
                row_ids = torch.cat([value[slot].reshape(-1) for value in hashes])
                # Decode waves are small enough that repeated token hashes are
                # common.  Deduplicate only the bounded hot path; large
                # prefill chunks avoid paying an O(n log n) sort just to read
                # each row once.
                restore = None
                if row_ids.numel() <= 1024:
                    unique, inverse = torch.unique(row_ids, sorted=True, return_inverse=True)
                    if unique.numel() * 2 <= row_ids.numel():
                        row_ids = unique
                        restore = inverse
                decoded = self.read_dequantized_rows(layer, row_ids)
                if restore is not None:
                    decoded = decoded.index_select(0, restore)
                result[slot].view(total, width).copy_(decoded.view(total, width))
        return result

    def prepare_wave(
        self,
        hashes: torch.Tensor,
        capacity: int,
    ) -> dict[str, torch.Tensor]:
        """Build compact deduplicated or dense Engram wave inputs for Prefill."""
        if self._engram_ops is not None:
            return self._engram_ops.prepare_engram_wave(hashes, capacity, self.read_dequantized_rows)
        layers = len(self.config.engram_layer_ids)
        n_cols = self.primes.shape[1]
        if capacity <= 0 or hashes.ndim != 3 or hashes.shape[0] != layers or hashes.shape[2] != n_cols:
            raise ValueError("Expect Engram hashes with shape [layers, active tokens, hash heads]")
        count = hashes.shape[1]
        if count > capacity:
            raise ValueError("Active Engram rows exceed the Prefill capacity")
        if not count:
            return {"engram_inverse": torch.ones(1, dtype=torch.int32)}
        limit = capacity * 2
        if hashes.numel() <= limit or torch.unique(hashes[0, :, 0]).numel() * 2 <= count:
            unique, inverse, size = [], [], 0
            for layer_ids in hashes:
                rows, indices = torch.unique(layer_ids.flatten(), sorted=True, return_inverse=True)
                if size + rows.numel() > limit:
                    break
                unique.append(rows)
                inverse.append(indices.int() + size)
                size += rows.numel()
            else:
                table = torch.cat([
                    self.read_dequantized_rows(layer, rows)
                    for layer, rows in zip(self.config.engram_layer_ids, unique, strict=True)
                ])
                header = torch.tensor([count + 1], dtype=torch.int32)
                return {"engram_unique": table, "engram_inverse": torch.cat([header, *inverse])}
        width = n_cols * self.config.engram_head_dim
        lookup = torch.zeros((layers, capacity, width), dtype=torch.bfloat16)
        for slot, layer in enumerate(self.config.engram_layer_ids):
            lookup[slot, :count] = self.read_dequantized_rows(layer, hashes[slot].flatten()).reshape(
                count, width
            )
        return {"engram_lookup": lookup, "engram_inverse": torch.zeros(1, dtype=torch.int32)}

    def release(self, request_id: object) -> None:
        storage = getattr(self, "_history_storage", None)
        if storage is not None:
            storage.pop(request_id, None)
        self.history.pop(request_id, None)
