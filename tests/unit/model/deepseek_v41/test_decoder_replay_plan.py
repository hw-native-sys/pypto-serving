# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-side tests for the V4.1 bounded decoder replay plan."""

import pytest

from pypto_serving.model.deepseek_v41.task_args import (
    RequestSlice,
    plan_decoder_replay_batch,
    plan_decoder_tail,
)


def request(*, partition=0, start=0, tokens=128, prompt=128):
    return RequestSlice(
        "request", partition, 0, start, tuple(range(tokens)), prompt,
        {"window": (0,), "c2a": (0,), "c1a": (0,)},
    )


@pytest.mark.parametrize("tokens", [1, 8, 127, 128, 129])
def test_terminal_tail_selects_last_window_rows(tokens):
    req = request(start=0, tokens=tokens, prompt=tokens)
    plan = plan_decoder_tail(req)
    assert plan.positions == tuple(range(max(0, tokens - 128), tokens))
    assert plan.replay_rows == plan.positions
    assert not plan.has_cross_chunk_prefix


def test_intermediate_chunk_has_no_decoder_rows():
    req = request(start=0, tokens=2048, prompt=4096)
    plan = plan_decoder_tail(req)
    assert plan.positions == ()
    assert plan.replay_rows == ()
    assert not plan.terminal


def test_short_terminal_chunk_marks_cross_chunk_tail():
    req = request(start=2048, tokens=8, prompt=2056)
    plan = plan_decoder_tail(req)
    assert plan.positions == tuple(range(2048, 2056))
    assert plan.replay_rows == tuple(range(0, 8))
    assert plan.cross_chunk_positions == tuple(range(1928, 2048))
    assert plan.has_cross_chunk_prefix


def test_bounded_replay_splits_tail_across_chunks():
    first = plan_decoder_tail(request(start=0, tokens=2048, prompt=2056))
    last = plan_decoder_tail(request(start=2048, tokens=8, prompt=2056))
    assert first.positions == tuple(range(1928, 2048))
    assert last.positions == tuple(range(2048, 2056))
    assert first.replay_start == last.replay_start == 1928


def test_batch_plan_keeps_dp_offsets_and_counts():
    requests = (
        request(partition=0, start=0, tokens=256, prompt=256),
        request(partition=0, start=256, tokens=128, prompt=512),
        request(partition=1, start=2048, tokens=8, prompt=2056),
    )
    plan = plan_decoder_replay_batch(requests, partitions=2)
    assert plan.encoder_counts == (384, 8)
    assert plan.decoder_counts == (128, 8)
    assert plan.replay_rows[0] == tuple(range(128, 256))
    assert plan.replay_rows[1] == tuple(range(8))
    assert plan.has_cross_chunk_prefix


def test_single_terminal_batch_stays_within_one_replay_interval():
    plan = plan_decoder_replay_batch((request(tokens=256, prompt=256),), partitions=1)
    assert not plan.has_cross_chunk_prefix


def test_intermediate_batch_uses_empty_decoder_stage():
    plan = plan_decoder_replay_batch((request(tokens=2048, prompt=4096),), partitions=1)
    assert plan.decoder_counts == (0,)


def _chunks(start, prompt, sizes):
    position = start
    for size in sizes:
        if position >= prompt:
            return
        end = min(prompt, position + size)
        yield request(start=position, tokens=end - position, prompt=prompt)
        position = end


@pytest.mark.parametrize("prompt", [1, 64, 127, 128, 129, 1025, 1032, 2056, 4097, 8188])
@pytest.mark.parametrize("seed", range(4))
def test_preempted_resume_reproduces_the_same_decoder_tail(prompt, seed):
    """Recompute after preemption or a prefix hit is independent of earlier chunks."""
    import random

    rng = random.Random(prompt * 31 + seed)
    expected = tuple(range(max(0, prompt - 128), prompt))
    # Cold run, a resume that restarts from zero with different chunk sizes,
    # and a resume whose prefix hit replays from H-128 (as the scheduler does).
    hit = rng.randrange(0, prompt) // 128 * 128
    starts = (0, 0, max(0, hit - 128))
    for start in starts:
        sizes = [rng.choice((1, 7, 120, 128, 129, 1024, 2048)) for _ in range(prompt + 1)]
        positions = []
        replay_starts = set()
        for chunk in _chunks(start, prompt, sizes):
            plan = plan_decoder_tail(chunk)
            assert all(0 <= row < len(chunk.token_ids) for row in plan.replay_rows)
            assert tuple(chunk.start + row for row in plan.replay_rows) == plan.positions
            positions.extend(plan.positions)
            replay_starts.add(plan.replay_start)
        assert tuple(positions) == expected
        assert replay_starts == {expected[0] if expected else 0}
