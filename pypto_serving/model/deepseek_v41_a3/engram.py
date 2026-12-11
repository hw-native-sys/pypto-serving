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

import math

import numpy as np
import torch

from .weights import V41_A3_DEFAULTS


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
        return self._compute_hashes(token_ids, start_pos, request_id=request_id, commit=True)

    def read_dequantized_rows(self, layer_id: int, row_ids: torch.Tensor) -> torch.Tensor:
        """Read and dequantize selected INT8/FP32 Engram rows for one Engram layer."""
        prefix = f"layers.{layer_id}.engram.embed."
        rows = self.checkpoint.tensor_rows(prefix + "weight", row_ids)
        scales = self.checkpoint.tensor_rows(prefix + "scale", row_ids)
        head_dim = self.config.engram_head_dim
        if rows.dtype != torch.int8 or rows.shape[-1] != head_dim:
            raise ValueError(f"unsupported native Engram table layout: {prefix}weight")
        if scales.dtype != torch.float32 or scales.shape[-1] != head_dim // 32:
            raise ValueError(f"unsupported native Engram table scales: {prefix}scale")
        if self._engram_ops is not None:
            return self._engram_ops.dequantize_engram_rows(rows, scales)
        groups = rows.unflatten(-1, (-1, 32))
        return (groups * scales.unsqueeze(-1)).bfloat16().flatten(1)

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
        hashes = self._compute_hashes(token_ids, start_pos, request_id=request_id, commit=commit)
        layers = len(self.config.engram_layer_ids)
        width = self.primes.shape[1] * self.config.engram_head_dim
        result = torch.zeros((layers, capacity, width), dtype=torch.bfloat16)
        if not len(token_ids):
            return result
        for slot, layer in enumerate(self.config.engram_layer_ids):
            row_ids = hashes[slot].flatten()
            repeated = len(token_ids) > 1 and hashes[slot, :, 0].unique().numel() * 2 <= len(token_ids)
            if repeated:
                row_ids, restore = torch.unique(row_ids, return_inverse=True)
            decoded = self.read_dequantized_rows(layer, row_ids)
            dest = result[slot, : len(token_ids)].view(-1, self.config.engram_head_dim)
            if repeated:
                torch.index_select(decoded, 0, restore, out=dest)
            else:
                dest.copy_(decoded)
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
        self.history.pop(request_id, None)
