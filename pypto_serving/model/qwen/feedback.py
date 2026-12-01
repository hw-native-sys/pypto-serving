# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded token versions and pending device-feedback ownership."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pypto.runtime import DeviceTensor
from pypto_serving.config.types import DecodeBatch, DecodeResult
from pypto_serving.model.common.runner.l3_dispatch import PendingL3Dispatch

if TYPE_CHECKING:
    from .npu_runner import _PreparedDecode


MAX_IN_FLIGHT = 2
TOKEN_VERSION_COUNT = MAX_IN_FLIGHT + 1


@dataclass
class TokenVersion:
    tensor: DeviceTensor
    generation: int = 0
    references: int = 0


@dataclass
class PendingFeedback:
    owner: object
    prepared: _PreparedDecode
    batch: DecodeBatch
    dispatch: PendingL3Dispatch
    output: TokenVersion
    source: TokenVersion | None
    result: DecodeResult | None = None
    error: BaseException | None = None
    terminal: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


@dataclass
class FeedbackState:
    """Own feedback buffers until computation, successor reads and Host delivery finish."""

    condition: threading.Condition = field(default_factory=threading.Condition, repr=False)
    versions: list[TokenVersion] = field(default_factory=list)
    pending: list[PendingFeedback] = field(default_factory=list)
    tail: PendingFeedback | None = None
    error: BaseException | None = None

    def reserve(self, source: TokenVersion | None) -> TokenVersion:
        """Retain token input and output for one pending dispatch; caller holds the condition."""
        output = next((version for version in self.versions if version.references == 0), None)
        if output is None:
            raise RuntimeError("No unreferenced token buffer available")
        output.generation += 1
        output.references += 1
        if source is not None:
            source.references += 1
        return output

    def publish(self, pending: PendingFeedback) -> None:
        """Retain the latest output as the next predecessor; caller holds the condition."""
        self.clear_tail()
        pending.output.references += 1
        self.tail = pending
        self.pending.append(pending)

    def clear_tail(self) -> None:
        """Drop the chain's predecessor reference; caller holds the condition."""
        if self.tail is not None:
            self.tail.output.references -= 1
            self.tail = None

    def finish(self, pending: PendingFeedback) -> None:
        """Release successful execution references; failed buffers stay retained for shutdown."""
        if pending.error is None:
            pending.output.references -= 1
            if pending.source is not None:
                pending.source.references -= 1
        self.pending.remove(pending)
        pending.terminal = True
        self.condition.notify_all()
