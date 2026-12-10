# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host writes to one packed, mutable DSpark prefill embedding slot."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch


class PrefillEmbeddingSlot:
    def __init__(self, *, dirty_rows: int = 0):
        self.used_rows = dirty_rows
        self.dirty = ((0, dirty_rows),) if dirty_rows else ()

    def stage(self, target: torch.Tensor, group_lengths: tuple[int, ...], groups: tuple[int, ...],
              offsets: tuple[int, ...], embeddings: tuple[torch.Tensor, ...]) -> None:
        ranks, rows = target.shape[:2]
        tp = ranks // len(group_lengths)
        exposed_rows = ranks * rows
        flat = target.view(exposed_rows, *target.shape[2:])
        previous = self.dirty
        self.used_rows = max(self.used_rows, exposed_rows)
        # Keep a conservative bound until every embedding has been staged.
        self.dirty = ((0, self.used_rows),)
        dirty = []
        for group, length in enumerate(group_lengths):
            first = group * tp * rows
            group_end = first + tp * rows
            if length == rows:
                dirty.append((first, group_end))
                continue
            # A fully idle TP group has one contiguous padding range.
            for start in range(first, group_end, rows if length else tp * rows):
                if length:
                    dirty.append((start, start + length))
                stop = start + (rows if length else tp * rows)
                for lo, hi in previous:
                    begin, end = max(lo, start + length), min(hi, stop)
                    if begin < end:
                        flat[begin:end].zero_()
        for group, offset, embedding in zip(groups, offsets, embeddings, strict=True):
            dest = target[group * tp:(group + 1) * tp, offset:offset + len(embedding)]
            dest.copy_(embedding)
        # Dynamic P can shrink temporarily, leaving an old dirty suffix in the backing.
        dirty.extend((max(lo, exposed_rows), hi) for lo, hi in previous if hi > exposed_rows)
        self.dirty = tuple(dirty)


class PrefillLocalHcSlot:
    """Keep one named Host allocation for the CP-owned rows of a reusable slot."""

    def __init__(self, shape: tuple[int, int, int, int], tp_size: int) -> None:
        self.shape = shape
        self.tp_size = tp_size
        self.storage: torch.Tensor | None = None
        self.source = None

    def bind(self, worker: Any) -> None:
        if self.source is not None:
            return
        ranks, tokens, paths, hidden = self.shape
        nbytes = ranks * tokens * paths * hidden * torch.float32.itemsize
        source = worker.allocate_host_copy_source(nbytes)
        view = None
        try:
            view = source.host_view()
            storage = torch.frombuffer(view, dtype=torch.float32).view(self.shape)
        except BaseException:
            if view is not None:
                view.release()
            worker.release_host_copy_source(source)
            raise
        self.source = source
        self.storage = storage

    def close(self, worker: Any) -> None:
        # Drop the exported Torch view before asking the owner to unmap the backing.
        self.storage = None
        if self.source is not None:
            worker.release_host_copy_source(self.source)
            self.source = None

    def stage(
        self,
        physical_tokens: int,
        group_lengths: tuple[int, ...],
        groups: tuple[int, ...],
        offsets: tuple[int, ...],
        embeddings: tuple[torch.Tensor, ...],
    ) -> None:
        storage = self.storage
        if storage is None:
            raise RuntimeError("DSpark HC slot has no bound Host copy source")
        local_tokens = physical_tokens // self.tp_size
        for group, length in enumerate(group_lengths):
            for tp_rank in range(self.tp_size):
                local_start = tp_rank * local_tokens
                valid_rows = min(local_tokens, max(0, length - local_start))
                rank = group * self.tp_size + tp_rank
                storage[rank, valid_rows:local_tokens].zero_()

        for group, offset, embedding in zip(groups, offsets, embeddings, strict=True):
            end = offset + len(embedding)
            for tp_rank in range(self.tp_size):
                local_start = tp_rank * local_tokens
                first = max(offset, local_start)
                last = min(end, local_start + local_tokens)
                if first < last:
                    rank = group * self.tp_size + tp_rank
                    rows = storage[rank, first - local_start:last - local_start]
                    rows.copy_(embedding[first - offset:last - offset].unsqueeze(1))

    def upload(self, worker: Any, device: Any, physical_tokens: int) -> None:
        storage, source = self.storage, self.source
        if storage is None or source is None:
            raise RuntimeError("DSpark HC slot has no bound Host copy source")
        local_tokens = physical_tokens // self.tp_size
        row_bytes = storage.stride(1) * storage.element_size()
        rank_bytes = storage.stride(0) * storage.element_size()
        nbytes = local_tokens * row_bytes
        # Copies to different chip workers can overlap. Leaving the executor
        # drains every submitted copy before the caller can reuse this slot.
        with ThreadPoolExecutor(max_workers=len(device.shards)) as pool:
            copies = [
                pool.submit(
                    worker.upload_host_copy_source,
                    shard.data_ptr,
                    source,
                    nbytes,
                    dst_offset=(rank % self.tp_size) * nbytes,
                    src_offset=rank * rank_bytes,
                    worker_id=worker_id,
                )
                for rank, (shard, worker_id) in enumerate(zip(device.shards, device.worker_ids, strict=True))
            ]
            for copy in copies:
                copy.result()
