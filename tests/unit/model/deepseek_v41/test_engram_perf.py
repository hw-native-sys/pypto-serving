# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may obtain a copy of the License at
# https://www.hiascend.com/licenses/cann-osla-2.0
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for DeepSeek V4.1 HostEngram incremental hashing and tail staging."""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch

from pypto_serving.model.deepseek_v41.engram import (
    EngramLayout,
    HostEngram,
    compute_hash_multipliers,
)
from pypto_serving.model.deepseek_v41.metadata import HostEngramResources
from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestSlice
from pypto_serving.model.deepseek_v41.topology import SegmentTopology


def _make_host_engram(vocab_size: int = 256, max_ngram_size: int = 4) -> HostEngram:
    host = HostEngram.__new__(HostEngram)
    host.checkpoint = None
    primes = (
        ((101, 103, 107, 109), (113, 127, 131, 137), (139, 149, 151, 157)),
        ((163, 167, 173, 179), (181, 191, 193, 197), (199, 211, 223, 227)),
    )
    if max_ngram_size == 3:
        primes = tuple(layer[:2] for layer in primes)
    host.layout = EngramLayout(
        layer_ids=(1, 14),
        max_ngram_size=max_ngram_size,
        n_heads=4,
        head_dim=64,
        primes=primes,
        num_embeddings=(4096, 4096),
    )
    host.pad_id = 2
    host.token_map = torch.tensor([(i * 37 + 5) % 199 for i in range(vocab_size)], dtype=torch.int64)
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in host.layout.primes]
    offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
    host.primes = torch.tensor(host.layout.primes, dtype=torch.int64)
    host.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)
    host.multipliers = compute_hash_multipliers(host.layout.layer_ids, max_ngram_size, 199)
    host._history_buf = {}
    host.history = {}
    host.raw_history = {}
    host.history_offsets = {}
    host.kv_out = 1024
    return host


def _reference_hash_ids(host: HostEngram, full_tokens: list[int], start_pos: int = 0) -> torch.Tensor:
    compressed = host.token_map[torch.tensor(full_tokens, dtype=torch.int64)]
    positions = torch.arange(start_pos, compressed.numel(), dtype=torch.int64)
    lookback = []
    for shift in range(host.layout.max_ngram_size):
        source = (positions - shift).clamp_min(0)
        values = compressed[source]
        lookback.append(torch.where(positions >= shift, values, host.pad_id))
    tokens = torch.stack(lookback, dim=-1)
    products = tokens.unsqueeze(0) * host.multipliers.unsqueeze(1)
    rolling, hashes = products[..., 0], []
    for shift in range(1, host.layout.max_ngram_size):
        rolling = torch.bitwise_xor(rolling, products[..., shift])
        hashes.append(rolling.unsqueeze(-1) % host.primes[:, shift - 1].unsqueeze(1))
    return torch.cat(hashes, dim=-1) + host.offsets.unsqueeze(1)


def test_hash_ids_multi_chunk_matches_full_reference_and_grows_in_place():
    host = _make_host_engram()
    tokens = [(i * 19 + 7) % 256 for i in range(4500)]
    expected = _reference_hash_ids(host, tokens, start_pos=0)

    chunks = []
    pos = 0
    for step_size in (1, 2, 5, 17, 1024, 1024, 1024, 1024, 379):
        chunk = tokens[pos : pos + step_size]
        chunks.append(host.hash_ids(chunk, pos, request_id="r1"))
        pos += len(chunk)
    assert pos == len(tokens)
    actual = torch.cat(chunks, dim=1)
    assert torch.equal(actual, expected)
    assert host.history["r1"].numel() == len(tokens)
    assert host.raw_history["r1"] == tokens
    assert host.engram_history_row("r1", len(tokens)) == [tokens[-1], tokens[-2], tokens[-3]]


def test_hash_ids_rollback_begin_replay_and_empty_chunk():
    host = _make_host_engram()
    first = [10, 20, 30, 40, 50, 60]
    host.hash_ids(first, 0, request_id="r_rb")
    # Roll back to position 2 and append different continuation.
    replacement = [99, 88, 77]
    out = host.hash_ids(replacement, 2, request_id="r_rb")
    expected = _reference_hash_ids(host, [10, 20, 99, 88, 77], start_pos=2)
    assert torch.equal(out, expected)
    assert host.raw_history["r_rb"] == [10, 20, 99, 88, 77]

    # Empty chunk at current end preserves state and returns 0-row tensor.
    empty_out = host.hash_ids([], 5, request_id="r_rb")
    assert empty_out.shape == (2, 0, host.layout.hash_columns)
    assert host.raw_history["r_rb"] == [10, 20, 99, 88, 77]

    # Bounded replay with nonzero offset.
    host.begin_replay("r_rep", 128)
    out_rep = host.hash_ids([3, 4, 5, 6, 7], 128, request_id="r_rep")
    assert torch.equal(out_rep, _reference_hash_ids(host, [3, 4, 5, 6, 7], start_pos=0))
    assert host.engram_history_row("r_rep", 130) == [4, 3, -1]

    host.release_request("r_rb")
    assert "r_rb" not in host.history and "r_rb" not in host._history_buf


def test_append_raw_tokens_fast_path_and_validation():
    host = _make_host_engram()
    host.append_raw_tokens("r1", 0, (1, 2, 3))
    host.append_raw_tokens("r1", 3, [4, 5])
    host.append_raw_tokens("r1", 2, (9, 8))
    assert host.raw_history["r1"] == [1, 2, 9, 8]
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        host.append_raw_tokens("r1", 4, [-1])
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        host.append_raw_tokens("r1", 4, [True])
    with pytest.raises(ValueError, match="preceding token history"):
        host.append_raw_tokens("r1", 10, [1])


def test_stage_ids_tail_clear_cleans_shrinking_batches_and_recovers_on_error():
    host = _make_host_engram()
    resources = HostEngramResources.__new__(HostEngramResources)
    resources.host = host
    resources._staged_rows = {}
    topo = SegmentTopology(dp=2, tp=1, local_capacity=8)
    target = torch.zeros((2, 2 * 8 * host.layout.hash_columns, 1), dtype=torch.int32)

    def _slice(req_id, partition, start, toks):
        return RequestSlice(
            request_id=req_id,
            partition=partition,
            state_slot=0,
            start=start,
            token_ids=tuple(toks),
            prompt_length=start + len(toks),
            pages=MappingProxyType({}),
        )

    step1 = ForwardStep("prefill", (_slice("a", 0, 0, [1, 2, 3, 4]), _slice("b", 1, 0, [5, 6])), 1)
    resources.stage_ids(target, step1, topo)
    view = target.view(2, 2, 8, host.layout.hash_columns)
    assert (view[0, :, :4] >= 0).all()
    assert (view[0, :, 4:] == -1).all()
    assert (view[1, :, :2] >= 0).all()
    assert (view[1, :, 2:] == -1).all()

    # Second step shrinks rank 0 to 1 token and rank 1 to 0 tokens.
    step2 = ForwardStep("prefill", (_slice("a", 0, 4, [7]),), 2)
    resources.stage_ids(target, step2, topo)
    assert (view[0, :, :1] >= 0).all()
    assert (view[0, :, 1:] == -1).all()
    assert (view[1, :, :] == -1).all()

    # Error invalidates cached high-water mark so next valid call cleanly resets.
    bad_step = ForwardStep("prefill", (_slice("bad", 0, 0, [1] * 9),), 3)
    with pytest.raises(ValueError, match="current-token capacity"):
        resources.stage_ids(target, bad_step, topo)
    assert not resources._staged_rows


def test_consume_dspark_decode_outputs_skips_host_engram_on_device_state():
    from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources

    host = _make_host_engram()
    host.hash_ids([1, 2, 3, 4], 0, request_id="req1")
    assert len(host.raw_history["req1"]) == 4

    workspace = {
        "accepted_counts": torch.tensor([[2, 0]], dtype=torch.int32),
        "active_widths": torch.tensor([[4, 0]], dtype=torch.int32),
        "accepted_ids": torch.tensor([[[10, 11, 0, 0, 0, 0], [0] * 6]], dtype=torch.int32),
        "last_sampled": torch.tensor([[12, -1]], dtype=torch.int32),
    }
    res = V41ResidentResources.__new__(V41ResidentResources)
    res.dspark_programs = {"decode": object()}
    res.dspark_param_names = {"decode": ("slot_ids", "generations")}
    res.dspark_host_resources = SimpleNamespace(decode_slot=lambda _s: SimpleNamespace(workspace=workspace))
    res.engram_host = SimpleNamespace(host=host)
    res.ledger = SimpleNamespace(
        max_seq_len=128,
        owners={"req1": SimpleNamespace(length=4, anchor_token=9)},
    )
    assert res.supports_device_dspark_state is True
    out = res.consume_dspark_decode_outputs(["req1"], [0], [0], buffer_slot=0)
    assert out.accepted_token_ids == [[10, 11]]
    assert out.num_draft_tokens == [3]
    assert res.ledger.owners["req1"].anchor_token == 12
    # Device-state decode must not grow Host raw_history.
    assert len(host.raw_history["req1"]) == 4

    # Legacy host-engram ABI still updates raw_history.
    res.dspark_param_names = {"decode": ("slot_ids", "engram_history")}
    assert res.supports_device_dspark_state is False
    res.ledger.owners["req1"].anchor_token = 9
    res.consume_dspark_decode_outputs(["req1"], [0], [0], buffer_slot=0)
    assert host.raw_history["req1"] == [1, 2, 3, 4, 9, 10]


def test_host_engram_history_buf_bounds_overshoot_above_128k():
    host = _make_host_engram()
    chunk = [1] * 1024
    # Grow past 128K + 1 chunk so the bounded 128K growth step kicks in.
    for pos in range(0, 131072 + 1024, 1024):
        host.hash_ids(chunk, pos, request_id="long")
    buf_len = host._history_buf["long"].numel()
    assert buf_len == 262144
    # Next step above 256K grows by 128K (not 2x to 512K).
    for pos in range(131072 + 1024, 262144 + 1024, 1024):
        host.hash_ids(chunk, pos, request_id="long")
    assert host._history_buf["long"].numel() == 262144 + 131072
    host.release_request("long")
    assert "long" not in host._history_buf
    assert "long" not in host.raw_history

