# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bit-exact parity tests for V4.1 prefill stage_full and SWA metadata optimizations."""

from __future__ import annotations

import pytest
import torch

from pypto_serving.model.deepseek_v41.metadata import (
    PrefillMetadataResources,
    _make_prefill_swa_plan,
    prepare_swa_window_metadata,
)
from pypto_serving.model.deepseek_v41.task_args import (
    ForwardStep,
    RequestSlice,
    plan_decoder_replay_batch,
)
from pypto_serving.model.deepseek_v41.topology import SegmentTopology


def _make_meta(topo, *, max_seq_len=2048, max_requests=4, bounded=True, dspark=True):
    cos = torch.arange(max_seq_len * 32, dtype=torch.float32).reshape(max_seq_len, 32) * 0.001
    sin = -cos
    return PrefillMetadataResources(
        topo,
        max_seq_len=max_seq_len,
        max_requests=max_requests,
        window_pages=32,
        c2a_pages=32,
        c1a_pages=32,
        rope_tables=(cos, sin),
        compressed_rope_tables=(cos, sin),
        full_hidden_size=16,
        dspark_prefill=dspark,
        bounded_decoder_replay=bounded,
    )


def _req(req_id, partition, slot, start, length, prompt, *, shared=0, base_page=0):
    end = start + length
    win_n = min(3, (end + 127) // 128)
    c1a_n = (end + 127) // 128
    c2a_n = max(1, ((end // 2) + 63) // 64)
    pages = {
        "window": tuple(base_page + i for i in range(win_n)),
        "c2a": tuple(base_page + i for i in range(c2a_n)),
        "c1a": tuple(base_page + i for i in range(c1a_n)),
    }
    tokens = tuple((start + i) % 100 + 1 for i in range(length))
    return RequestSlice(req_id, partition, slot, start, tokens, prompt, pages, shared)


def _reference_stage1_swa_plan(meta_fresh, step):
    """Explicit full-128-row clipping reference for bounded decoder replay SWA."""
    replay_plan = plan_decoder_replay_batch(step.requests, meta_fresh.topology.dp)
    f = meta_fresh.fields
    win = torch.full_like(f["window_indices"], -1)
    enc_off = [0] * meta_fresh.topology.dp
    dec_off = [0] * meta_fresh.topology.dp
    dp_lens = [[] for _ in range(meta_fresh.topology.dp)]
    dp_ret = [[] for _ in range(meta_fresh.topology.dp)]
    for request, rplan in zip(step.requests, replay_plan.request_plans, strict=True):
        dp_rank = request.partition
        rows = [enc_off[dp_rank] + r for r in rplan.replay_rows]
        start = dec_off[dp_rank]
        end = start + len(rows)
        dp_lens[dp_rank].append(len(rows))
        if rows:
            src = torch.tensor(rows, dtype=torch.long)
            src_win = f["window_indices"][dp_rank, src]
            win[dp_rank, start:end] = src_win
            min_origin = max(0, request.shared_prefix_tokens - 128)
            pos_slice = f["c2a_position_ids"][dp_rank, src]
            for rel_idx in range(len(rows)):
                pos = int(pos_slice[rel_idx])
                full_start = max(min_origin, pos - 127)
                drop = rplan.replay_start - full_start
                if drop > 0:
                    w = src_win[rel_idx]
                    valid = w[w >= 0]
                    bounded = valid[drop:]
                    win[dp_rank, start + rel_idx].fill_(-1)
                    if bounded.numel():
                        win[dp_rank, start + rel_idx, :bounded.numel()] = bounded
            first_live = int((win[dp_rank, start] >= 0).sum())
            dp_ret[dp_rank].append(max(0, first_live - 1))
        else:
            dp_ret[dp_rank].append(0)
        dec_off[dp_rank] = end
        enc_off[dp_rank] += len(request.token_ids)
    hist_cap = meta_fresh._history_slots_view.shape[-1]
    out_idx = torch.full_like(win, -1)
    out_hist = torch.full((meta_fresh.topology.dp, hist_cap), -1, dtype=torch.int32)
    for dp_rank in range(meta_fresh.topology.dp):
        if any(dp_lens[dp_rank]):
            _make_prefill_swa_plan(
                win[dp_rank], dp_lens[dp_rank], dp_ret[dp_rank], hist_cap,
                indices_out=out_idx[dp_rank], history_out=out_hist[dp_rank],
            )
    return out_idx, out_hist


@pytest.mark.parametrize("bounded", [True, False])
def test_stage_full_reused_slot_matches_fresh_and_full_clip_reference(bounded):
    topo = SegmentTopology(tp=1, dp=4, local_capacity=1024)
    reused = _make_meta(topo, bounded=bounded, dspark=True)

    steps = [
        # Step 1: intermediate chunk on DP0 + short terminal on DP1 + empty DP2/DP3.
        ForwardStep("prefill", (
            _req("r0", 0, 0, start=0, length=512, prompt=1024, base_page=0),
            _req("r1", 1, 0, start=0, length=64, prompt=64, base_page=0),
        ), epoch=1),
        # Step 2: terminal chunk with clip (r0) + prefix-hit terminal (r2) on DP0,
        # intermediate on DP2, empty DP1 (verifies stage-1 & draft tail clears on DP1).
        ForwardStep("prefill", (
            _req("r0", 0, 0, start=512, length=512, prompt=1024, base_page=0),
            _req("r2", 0, 1, start=384, length=300, prompt=684, shared=512, base_page=10),
            _req("r3", 2, 0, start=0, length=256, prompt=1024, base_page=0),
        ), epoch=2),
        # Step 3: all-intermediate step across ranks (clears dirty stage-1 & draft from Step 2).
        ForwardStep("prefill", (
            _req("r3", 2, 0, start=256, length=256, prompt=1024, base_page=0),
            _req("r4", 0, 2, start=0, length=256, prompt=1024, base_page=20),
        ), epoch=3),
        # Step 4: cross-chunk split tail + second short request on same DP rank.
        ForwardStep("prefill", (
            _req("r5", 0, 0, start=768, length=16, prompt=784, base_page=0),
            _req("r6", 0, 1, start=0, length=12, prompt=12, base_page=10),
            _req("r7", 3, 0, start=0, length=200, prompt=200, base_page=0),
        ), epoch=4),
    ]

    compare_fields = (
        "full_counts",
        "full_identity_rows",
        "full_replay_rows",
        "full_position_ids",
        "full_window_slots",
        "full_window_indices",
        "full_token_requests",
        "full_query_starts",
        "full_logit_rows",
        "draft_num_tokens",
        "draft_context_slots",
        "draft_context_rope_cos",
        "draft_context_rope_sin",
    )

    for step_idx, step in enumerate(steps):
        fresh = _make_meta(topo, bounded=bounded, dspark=True)
        counts_reused = reused.stage_full(step, None, None)
        counts_fresh = fresh.stage_full(step, None, None)
        assert counts_reused == counts_fresh
        for name in compare_fields:
            assert torch.equal(reused.fields[name], fresh.fields[name]), (
                f"step {step_idx} bounded={bounded} mismatch in {name}"
            )
        assert torch.equal(reused._history_slots_view, fresh._history_slots_view)
        assert torch.equal(reused._main_slots_view, fresh._main_slots_view)
        assert torch.equal(reused._main_map_view, fresh._main_map_view)
        if bounded:
            ref_idx, ref_hist = _reference_stage1_swa_plan(fresh, step)
            assert torch.equal(reused.fields["full_window_indices"][:, 1], ref_idx), (
                f"step {step_idx} row-0 clip diverged from full-row clip reference"
            )
            assert torch.equal(reused._history_slots_view[:, 1], ref_hist)


def test_stage_full_error_resets_dirty_marks_for_next_call():
    topo = SegmentTopology(tp=1, dp=4, local_capacity=512)
    meta = _make_meta(topo, max_requests=20, bounded=True, dspark=True)

    # First populate draft & stage-1 buffers.
    s1 = ForwardStep("prefill", (
        _req("r0", 0, 0, start=0, length=200, prompt=200, base_page=0),
    ), epoch=1)
    meta.stage_full(s1, None, None)
    assert meta._draft_dirty_end[0] > 0

    # Inject error during draft staging (valid compressor slot 16 >= DSPARK_MAX_BATCH_PER_DP=16).
    bad = ForwardStep("prefill", (
        _req("r1", 0, 16, start=0, length=64, prompt=64, base_page=0),
    ), epoch=2)
    with pytest.raises(ValueError, match="exceeds draft cache capacity"):
        meta.stage_full(bad, None, None)
    assert meta._draft_dirty_end == [512, 512, 512, 512]

    # Subsequent valid intermediate step must fully clear previous state.
    s3 = ForwardStep("prefill", (
        _req("r2", 1, 0, start=0, length=128, prompt=512, base_page=0),
    ), epoch=3)
    fresh = _make_meta(topo, max_requests=20, bounded=True, dspark=True)
    meta.stage_full(s3, None, None)
    fresh.stage_full(s3, None, None)
    for name in (
        "full_window_indices", "full_window_slots", "full_position_ids",
        "draft_num_tokens", "draft_context_slots",
        "draft_context_rope_cos", "draft_context_rope_sin",
    ):
        assert torch.equal(meta.fields[name], fresh.fields[name]), f"mismatch in {name}"


def test_prepare_swa_window_metadata_tp1_parity():
    topo1 = SegmentTopology(tp=1, dp=2, local_capacity=256)
    topo2 = SegmentTopology(tp=2, dp=2, local_capacity=128)
    step = ForwardStep("prefill", (
        _req("r0", 0, 0, start=0, length=150, prompt=150, base_page=0),
        _req("r1", 1, 0, start=128, length=40, prompt=168, base_page=0),
    ), epoch=1)
    m1 = prepare_swa_window_metadata(step, topo1, cache_pages=16)
    m2 = prepare_swa_window_metadata(step, topo2, cache_pages=16)
    assert m1.window_indices.shape == (2, 256, 128)
    assert m2.window_indices.shape == (4, 256, 128)
    assert torch.equal(m2.window_indices[0], m1.window_indices[0])
    assert torch.equal(m2.window_indices[1], m1.window_indices[0])
    assert torch.equal(m2.window_indices[2], m1.window_indices[1])
    assert torch.equal(m2.window_indices[3], m1.window_indices[1])
