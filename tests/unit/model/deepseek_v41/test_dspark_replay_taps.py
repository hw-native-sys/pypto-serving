# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark prefill draft context must index the Decoder rows that carry target taps."""

import pytest
import torch

from pypto_serving.model.deepseek_v41.npu_runner import DSPARK_WINDOW, dspark_draft_context_rows
from pypto_serving.model.deepseek_v41.task_args import RequestSlice, plan_decoder_replay_batch


def _request(start, count, prompt):
    return RequestSlice("r", 0, 0, start, (0,) * count, prompt, {})


@pytest.mark.parametrize("bounded", [False, True])
def test_draft_context_covers_final_window_across_chunks(bounded):
    prompt = 520
    covered = []
    for start, count in ((0, 256), (256, 256), (512, 8)):
        request = _request(start, count, prompt)
        plan = plan_decoder_replay_batch((request,), 1).request_plans[0] if bounded else None
        rows = dspark_draft_context_rows(request, plan, row_offset=3)
        if rows is None:
            assert start == 0
            continue
        row_slice, positions = rows
        decoder_start = plan.positions[0] if bounded else start
        assert row_slice.start == 3 + int(positions[0]) - decoder_start
        assert row_slice.stop - row_slice.start == positions.numel()
        if bounded:
            # Bounded replay emits only the final window, so the draft context
            # fills every Decoder row of the chunk.
            assert row_slice == slice(3, 3 + plan.decoder_count)
        covered.extend(positions.tolist())
    assert covered == list(range(prompt - DSPARK_WINDOW, prompt))


def test_empty_decoder_stage_has_no_draft_context():
    request = _request(0, 2048, 4096)
    plan = plan_decoder_replay_batch((request,), 1).request_plans[0]
    assert plan.decoder_count == 0
    assert dspark_draft_context_rows(request, plan, row_offset=0) is None


def test_short_prompt_uses_all_rows():
    request = _request(0, 64, 64)
    plan = plan_decoder_replay_batch((request,), 1).request_plans[0]
    row_slice, positions = dspark_draft_context_rows(request, plan, row_offset=10)
    assert row_slice == slice(10, 74)
    assert torch.equal(positions, torch.arange(64))
