# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Keep this package importable without the optional metrics stack: the Router
# and diagnostic transport import observability submodules on hosts that only
# install the `[pd]` extra (no prometheus_client). Expose the logger symbols
# lazily so `from pypto_serving.observability import InMemoryStatLogger` keeps
# working while submodule imports stay lightweight.
__all__ = [
    "FinishedRequestStats",
    "InMemoryStatLogger",
    "IterationStats",
    "SchedulerStats",
]

_STATS_SYMBOLS = frozenset({"FinishedRequestStats", "IterationStats", "SchedulerStats"})


def __getattr__(name: str):
    if name == "InMemoryStatLogger":
        from .logger import InMemoryStatLogger

        return InMemoryStatLogger
    if name in _STATS_SYMBOLS:
        from .stats import FinishedRequestStats, IterationStats, SchedulerStats

        return {
            "FinishedRequestStats": FinishedRequestStats,
            "IterationStats": IterationStats,
            "SchedulerStats": SchedulerStats,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
