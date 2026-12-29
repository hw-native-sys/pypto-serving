# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Small opt-in observer boundary for serving diagnostics."""

from __future__ import annotations

from typing import Protocol


class DplbObserver(Protocol):
    """Events required by the KV allocator and scheduler diagnostics."""

    capture_id: str | None
    accepting_new_events: bool

    def emit(self, event: str, **fields) -> bool: ...

    def request_fields(self, request_id: str, **kwargs) -> dict: ...

    def begin_decision(self, request_id: str) -> dict: ...

    def captures_request_lifecycle(self, request_id: str) -> bool: ...

    def terminal(self, request_id: str, reason: str) -> None: ...
