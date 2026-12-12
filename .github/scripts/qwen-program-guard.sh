#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

diagnostics="$1"
mkdir -p "$diagnostics/ascend"
export ASCEND_PROCESS_LOG_PATH="$diagnostics/ascend"

snapshot() {
    local phase="$1"
    if ! npu-smi info > "$diagnostics/npu-$phase.txt" 2>&1; then
        echo "::warning::npu-smi snapshot failed; see npu-$phase.txt"
    fi
}

finish() {
    local status=$?
    trap - EXIT
    snapshot after
    exit "$status"
}
trap finish EXIT
snapshot before
python -m pytest tests/test_qwen3_serving.py -q -s \
    --basetemp="$diagnostics/pytest" --junitxml="$diagnostics/results.xml" \
    2>&1 | tee "$diagnostics/pytest.log"
