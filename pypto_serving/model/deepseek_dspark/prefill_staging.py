# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host writes to one packed, mutable DSpark prefill embedding slot."""

import torch


class PrefillEmbeddingSlot:
    def __init__(self, *, dirty_rows: int = 0):
        self.used_rows = dirty_rows
        self.dirty = ((0, dirty_rows),) if dirty_rows else ()
        self.revision = 0
        self.can_stage_early = not dirty_rows

    def stage(self, target: torch.Tensor, group_lengths: tuple[int, ...], groups: tuple[int, ...],
              offsets: tuple[int, ...], embeddings: tuple[torch.Tensor, ...]) -> None:
        self.revision += 1
        self.can_stage_early = False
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
        self.can_stage_early = True
