# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compatibility entry points for the experimental DSpark timing adapter.

The implementation lives with the DSpark model integration. This module keeps
the existing offline helpers and downstream imports working while preventing
the shared observability package from owning model-specific capture logic.
"""

from __future__ import annotations

import threading
from pathlib import Path

from pypto_serving.model.deepseek_dspark.dplb_timing import (
    collection_issues,
    execution_sequence,
    interval_union_cycles,
    semantic_scope_sites,
    summarize_dispatch,
)
from pypto_serving.model.deepseek_dspark.dplb_timing import retain_capture as _retain_capture

__all__ = [
    "collection_issues",
    "enable_single_pass_capture",
    "execution_sequence",
    "interval_union_cycles",
    "retain_capture",
    "semantic_scope_sites",
    "summarize_dispatch",
]


def enable_single_pass_capture(config) -> None:
    """Use the pinned PyPTO L3 timing pass once for this decode config.

    This preserves the old diagnostic hook for downstream callers. New runner
    code configures the single-pass mode directly on ``RunConfig``.
    """
    from pypto.runtime import distributed_runner

    run_default = distributed_runner._run_l3_swimlane_two_pass
    collect_default = distributed_runner._collect_program_swimlane
    pending = threading.local()

    def run_capture(dc, requested, dfx_base, run_pass):
        if requested is not config:
            return run_default(dc, requested, dfx_base, run_pass)
        call_config = distributed_runner._make_call_config(
            dc,
            requested,
            dfx_base=dfx_base,
            co_enable_swimlane_dep_gen=False,
        )
        run_pass(call_config)
        pending.raw = True

    def collect_capture(compiled, *args, **kwargs):
        if getattr(pending, "raw", False):
            pending.raw = False
            return
        collect_default(compiled, *args, **kwargs)

    distributed_runner._run_l3_swimlane_two_pass = run_capture
    distributed_runner._collect_program_swimlane = collect_capture


def retain_capture(
    root: Path, compiled, invocation, prepared_decode: dict | None = None,
    *, capture_directory: Path | None = None,
) -> None:
    """Retain a DSpark capture, deriving the legacy runtime directory if needed."""
    if capture_directory is None:
        from pypto.runtime._artifact_runtime import runtime_output_directory

        capture_directory = Path(runtime_output_directory(compiled)) / "dfx_outputs"
    _retain_capture(
        root,
        compiled,
        invocation,
        prepared_decode,
        capture_directory=capture_directory,
    )
