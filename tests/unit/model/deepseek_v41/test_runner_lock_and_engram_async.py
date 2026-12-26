# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for prepare_decode lock narrowing and off-lane prefill Engram staging."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    KVCacheGroupSpec,
    KVCacheSpec,
    PrefillBatch,
    RuntimeConfig,
)
from pypto_serving.model.deepseek_v41.engram import (
    EngramLayout,
    HostEngram,
    compute_hash_multipliers,
)
from pypto_serving.model.deepseek_v41.metadata import HostEngramResources
from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, V41PreparedPrefill
from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestLedger, RequestSlice
from pypto_serving.model.deepseek_v41.topology import SegmentTopology


def _make_host_engram(vocab_size: int = 256) -> HostEngram:
    host = HostEngram.__new__(HostEngram)
    host.checkpoint = None
    primes = (
        ((101, 103, 107, 109), (113, 127, 131, 137), (139, 149, 151, 157)),
        ((163, 167, 173, 179), (181, 191, 193, 197), (199, 211, 223, 227)),
    )
    host.layout = EngramLayout(
        layer_ids=(1, 14),
        max_ngram_size=4,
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
    host.multipliers = compute_hash_multipliers(host.layout.layer_ids, 4, 199)
    host._history_buf = {}
    host.history = {}
    host.raw_history = {}
    host.history_offsets = {}
    host.kv_out = 1024
    return host


def test_preview_hash_ids_and_commit_matches_hash_ids_and_preserves_state_on_discard():
    ref_host = _make_host_engram()
    host = _make_host_engram()
    tokens = [(i * 17 + 3) % 256 for i in range(120)]

    # Preview without commit must leave HostEngram untouched.
    discarded_hashes, _ = host.preview_hash_ids(tokens[:32], None)
    assert discarded_hashes.shape == (2, 32, host.layout.hash_columns)
    assert "r1" not in host.history and "r1" not in host.raw_history

    # Multi-chunk preview + commit must match reference hash_ids bit-for-bit.
    pos = 0
    tail = None
    for size in (1, 2, 17, 50, 50):
        chunk = tokens[pos : pos + size]
        expected = ref_host.hash_ids(chunk, pos, request_id="r1")
        actual, comp = host.preview_hash_ids(chunk, tail)
        assert torch.equal(actual, expected)
        host.commit_pre_hashed("r1", pos, chunk, comp)
        tail = host.history["r1"][-3:].clone()
        pos += size
    assert torch.equal(host.history["r1"], ref_host.history["r1"])
    assert host.raw_history["r1"] == ref_host.raw_history["r1"]


def test_stage_ids_preview_matches_stage_ids_including_shrinking_batches():
    topo = SegmentTopology(dp=2, tp=1, local_capacity=8)
    ref_host = _make_host_engram()
    ref_res = HostEngramResources.__new__(HostEngramResources)
    ref_res.host = ref_host

    async_host = _make_host_engram()
    async_res = HostEngramResources.__new__(HostEngramResources)
    async_res.host = async_host

    ref_target = torch.zeros((2, 2 * 8 * ref_host.layout.hash_columns, 1), dtype=torch.int32)
    async_target = torch.zeros_like(ref_target)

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
    ref_res.stage_ids(ref_target, step1, topo)
    commits1 = async_res.stage_ids_preview(async_target, step1, topo, {"a": torch.empty(0, dtype=torch.int64), "b": torch.empty(0, dtype=torch.int64)})
    assert torch.equal(async_target, ref_target)
    async_res.commit_staged_ids(commits1)

    # Shrinking batch on step 2 (rank 0 shrinks to 2 tokens, rank 1 has 0 tokens).
    step2 = ForwardStep("prefill", (_slice("a", 0, 4, [7, 8]),), 2)
    ref_res.stage_ids(ref_target, step2, topo)
    commits2 = async_res.stage_ids_preview(async_target, step2, topo, {"a": async_host.history["a"][-3:].clone()})
    assert torch.equal(async_target, ref_target)
    async_res.commit_staged_ids(commits2)
    assert async_host.raw_history["a"] == ref_host.raw_history["a"]


def _make_decode_runner():
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            sliding_window=256,
            max_blocks_per_seq=3,
            num_blocks=16,
            prefix_cacheable=False,
        ),
    )
    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.Lock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._in_flight_prefill_slots = set()
    runner.failed = False
    runner.closed = False
    runner.preflight = lambda: None
    runner._committed_upper_bounds = {}
    runner.runtime = RuntimeConfig(num_speculative_tokens=3, kv_cache_groups=groups, max_seq_len=1024)
    runner._draft_tokens = runner.runtime.num_speculative_tokens
    runner.bindings = SimpleNamespace(cache_groups=groups)

    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))
    step = ledger.begin_prefill([("req1", 0, 0, (10, 11), 2, {"window": (0,)})])
    ledger.commit(step)
    ledger.owners["req1"].anchor_token = 12
    runner.ledger = ledger

    lock_was_free = []
    seen_owner_states = {}

    class _FakeResources:
        def prepare_dspark_decode(self, *, model, batch, buffer_slot=0, async_mode=True, owner_states=None, max_seq_len=None):
            acquired = runner._lock.acquire(blocking=False)
            lock_was_free.append(acquired)
            if acquired:
                runner._lock.release()
            seen_owner_states.update(owner_states or {})
            return (0,), (0,), ("arg",)

    runner.resources = _FakeResources()
    batch = DecodeBatch(
        request_ids=["req1"],
        token_ids=torch.tensor([[12]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        block_ids=[[0]],
        block_ids_by_group=[{"window": (0,)}],
        cache_partitions=[0],
    )
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=256, max_position_embeddings=1024))
    return runner, model, batch, lock_was_free, seen_owner_states


def test_prepare_decode_runs_staging_outside_runner_lock():
    runner, model, batch, lock_was_free, seen_owner_states = _make_decode_runner()
    prepared = runner.prepare_decode(model, batch, buffer_slot=0)
    assert lock_was_free == [True]
    assert "req1" in seen_owner_states
    assert seen_owner_states["req1"][0] == runner.ledger.owners["req1"].slot
    assert prepared.bound_args == ("arg",)


@pytest.mark.parametrize("staged", [False, True])
def test_terminal_prefill_overlaps_only_unrelated_decode_preparation(staged):
    runner, model, batch, lock_was_free, owner_states = _make_decode_runner()
    runner._prefill_snapshot_lock = threading.Lock()
    runner._prefill_snapshot = None
    runner.resources.supports_device_dspark_state = True
    runner.resources.dspark_host_resources = SimpleNamespace(decode_slots=(0, 1))
    runner.bindings.wait = lambda _resources: None
    runner._reset_request = lambda *_args: None
    runner._committed_upper_bounds["req1"] = 5
    prefill = PrefillBatch(
        request_ids=["req2"], token_ids=torch.tensor([13, 14]), input_embeddings=None,
        seq_lens=[2], chunk_lens=[2], chunk_offsets=[0], chunk_starts=[0], prompt_lens=[2],
        block_ids=[[1]], block_ids_by_group=[{"window": (1,)}], read_block_ids_by_group=[{}],
        cache_partitions=[0],
    )
    plan = V41PreparedPrefill(
        buffer_slot=0, requests=(("req2", 0, 0, (13, 14), 2, {"window": (1,)}),),
        prefix_hits={}, predicted_slots={"req2": (1, 0)}, embeddings=None, device_embedding=True,
    ) if staged else None
    started, resume, submitted = threading.Event(), threading.Event(), threading.Event()

    def forward(*_args):
        started.set()
        assert resume.wait(5)

    runner._execute_step = forward
    runner.resources.begin_step = lambda *_args, **_kwargs: None
    runner.resources.run_prefill_fwd = forward
    runner._finish_step = lambda *_args: None
    runner.resources.submit_dspark_decode = lambda _args: submitted.set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = pool.submit(runner.run_prefill_in_slot, model, prefill, prepared=plan)
        try:
            assert started.wait(3)
            assert runner._snapshot_for_decode(prefill) is None
            assert runner._snapshot_for_decode(SimpleNamespace(request_ids=["req1", "req2"])) is None
            prepared = pool.submit(runner.prepare_decode, model, batch).result(timeout=3)
            assert prepared.prefill_snapshot is not None
            assert prepared.predecessor_upper_bounds == {"req1": 5}
            assert lock_was_free == [False]
            assert owner_states["req1"] == (0, runner.ledger.owners["req1"].generation, 2, 12)
            reached_barrier = threading.Event()
            original_wait = runner._wait_for_in_flight_prefills

            def observe_wait():
                reached_barrier.set()
                original_wait()

            runner._wait_for_in_flight_prefills = observe_wait
            dispatch = pool.submit(runner.dispatch_prepared_decode, model, batch, prepared)
            assert reached_barrier.wait(3)
            assert not submitted.is_set()
        finally:
            resume.set()
        pending.result(timeout=3)
        dispatch.result(timeout=3)
    assert submitted.is_set()
    assert runner._prefill_snapshot is None


def test_prefill_snapshot_revalidates_abort_generation_and_page_ownership():
    runner, model, batch, _, _ = _make_decode_runner()
    runner._lock = threading.RLock()
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_snapshot_lock = threading.Lock()
    runner._prefill_snapshot = None
    runner.resources.supports_device_dspark_state = True
    runner.resources.dspark_host_resources = SimpleNamespace(decode_slots=(0, 1))
    prefill = SimpleNamespace(request_ids=["req2"])
    with pytest.raises(ValueError, match="aborted"):
        with runner._lock, runner._publish_prefill_snapshot(prefill):
            aborted = runner.prepare_decode(model, batch)
            raise ValueError("aborted")
    assert runner._prefill_snapshot is None
    with pytest.raises(RuntimeError, match="uncommitted"):
        runner.dispatch_prepared_decode(model, batch, aborted)
    with runner._lock, runner._publish_prefill_snapshot(prefill):
        prepared = runner.prepare_decode(model, batch)
    runner.ledger.owners["req1"].generation += 1
    with pytest.raises(RuntimeError, match="owner changed"):
        runner.dispatch_prepared_decode(model, batch, prepared)
    batch.block_ids_by_group[0] = {"window": (1,)}
    with runner._lock, runner._publish_prefill_snapshot(prefill):
        prepared = runner.prepare_decode(model, batch)
        runner.ledger.commit(runner.ledger.begin_prefill([("req2", 0, 0, (13, 14), 2, {"window": (1,)})]))
    with pytest.raises(ValueError, match="another live request"):
        runner.dispatch_prepared_decode(model, batch, prepared)


def test_prepare_prefill_stages_engram_off_lock_and_commits_after_reset():
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            sliding_window=256,
            max_blocks_per_seq=3,
            num_blocks=16,
            prefix_cacheable=False,
        ),
    )
    topo = SegmentTopology(dp=2, tp=1, local_capacity=8)
    engram_host = HostEngramResources.__new__(HostEngramResources)
    engram_host.host = _make_host_engram()
    engram_ids = torch.zeros((2, 2 * 8 * engram_host.host.layout.hash_columns, 1), dtype=torch.int32)

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.Lock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._in_flight_prefill_slots = set()
    runner.failed = False
    runner.closed = False
    runner.preflight = lambda: None
    runner.runtime = RuntimeConfig(num_speculative_tokens=3, kv_cache_groups=groups, max_seq_len=1024)
    runner._draft_tokens = runner.runtime.num_speculative_tokens
    runner.bindings = SimpleNamespace(
        cache_groups=groups,
        reset_request=lambda *_a, **_kw: None,
    )
    runner.ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))

    lock_free_during_stage = []
    stage_ids_called = []
    committed_called = []
    orig_preview = engram_host.stage_ids_preview

    def spy_preview(*args, **kwargs):
        acquired = runner._lock.acquire(blocking=False)
        lock_free_during_stage.append(acquired)
        if acquired:
            runner._lock.release()
        return orig_preview(*args, **kwargs)

    engram_host.stage_ids_preview = spy_preview
    engram_host.stage_ids = lambda *_a, **_kw: stage_ids_called.append(True)
    orig_commit = engram_host.commit_staged_ids
    engram_host.commit_staged_ids = lambda commits: (committed_called.append(len(commits)), orig_commit(commits))

    slot_host = SimpleNamespace(
        topology=topo,
        fields={"engram_ids": engram_ids},
        stage_full=lambda *_a, **_kw: None,
    )

    class _FakeResources:
        _prefill_fwd = object()
        supports_device_prefill_embedding = True

        def __init__(self):
            self.engram_host = engram_host

        def prefill_host_slot(self, _slot):
            return slot_host

        def release_request(self, key):
            self.engram_host.release_request(key)

        def begin_step(self, _emb, _step, *, prefill_slot=0, pre_staged=False, engram_commits=None):
            assert pre_staged is True
            assert engram_commits is not None
            self.engram_host.commit_staged_ids(engram_commits)

        def submit_prefill_fwd(self, _step, *, buffer_slot=0):
            return SimpleNamespace(result=lambda: None)

    runner.resources = _FakeResources()
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=256, max_position_embeddings=1024, model_id="v41"))

    # Chunk 0 (new request): prepare stages off-lock; dispatch resets first then commits history.
    b0 = PrefillBatch(
        request_ids=["r_async"],
        token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        input_embeddings=None,
        seq_lens=[4],
        chunk_lens=[4],
        chunk_offsets=[0],
        chunk_starts=[0],
        prompt_lens=[8],
        block_ids=[[0]],
        block_ids_by_group=[{"window": (0,)}],
        read_block_ids_by_group=[{}],
        cache_partitions=[0],
    )
    p0 = runner.prepare_prefill(model, b0, buffer_slot=0)
    assert p0 is not None and p0.engram_commits is not None
    assert lock_free_during_stage == [True]
    # History is not mutated until dispatch commits.
    assert "r_async" not in engram_host.host.history

    # Back-to-back Chunk 1 prepared BEFORE Chunk 0 dispatches uses _engram_preview_tails.
    b1 = PrefillBatch(
        request_ids=["r_async"],
        token_ids=torch.tensor([5, 6, 7, 8], dtype=torch.long),
        input_embeddings=None,
        seq_lens=[8],
        chunk_lens=[4],
        chunk_offsets=[0],
        chunk_starts=[4],
        prompt_lens=[8],
        block_ids=[[0]],
        block_ids_by_group=[{"window": (0,)}],
        read_block_ids_by_group=[{}],
        cache_partitions=[0],
    )
    p1 = runner.prepare_prefill(model, b1, buffer_slot=1)
    assert p1 is not None and p1.engram_commits is not None

    runner.dispatch_prepared_prefill(model, b0, p0)
    assert stage_ids_called == []
    assert committed_called == [1]
    assert engram_host.host.raw_history["r_async"] == [1, 2, 3, 4]


def test_stage_ids_fallback_updates_staged_rows_for_subsequent_smaller_preview():
    host = _make_host_engram()
    res = HostEngramResources.__new__(HostEngramResources)
    res.host = host
    topo = SimpleNamespace(world=1, dp=1, tp=1, capacity=16)
    target = torch.full((1, 2, 16, host.layout.hash_columns), 99, dtype=torch.int64)

    # 1. Small preview (2 rows)
    step2 = SimpleNamespace(requests=[
        SimpleNamespace(request_id="r1", partition=0, start=0, token_ids=[1, 2], shared_prefix_tokens=0),
    ])
    res.stage_ids_preview(target, step2, topo, {})
    assert (target[0, :, 2:, :] == -1).all()

    # 2. Larger fallback stage_ids (8 rows) on the same target buffer
    step8 = SimpleNamespace(requests=[
        SimpleNamespace(request_id="r2", partition=0, start=0, token_ids=list(range(1, 9)), shared_prefix_tokens=0),
    ])
    res.stage_ids(target, step8, topo)
    assert (target[0, :, :8, :] >= 0).all()
    assert (target[0, :, 8:, :] == -1).all()

    # 3. Subsequent smaller preview (2 rows) must clear rows 2..7 back to -1
    res.stage_ids_preview(target, step2, topo, {})
    assert (target[0, :, :2, :] >= 0).all()
    assert (target[0, :, 2:, :] == -1).all()


def test_prepare_prefill_falls_back_on_same_step_restart_with_prefix_cache_hit():
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            sliding_window=256,
            max_blocks_per_seq=3,
            num_blocks=16,
            prefix_cacheable=False,
        ),
    )
    topo = SegmentTopology(dp=2, tp=1, local_capacity=8)
    engram_host = HostEngramResources.__new__(HostEngramResources)
    engram_host.host = _make_host_engram()
    engram_ids = torch.zeros((2, 2 * 8 * engram_host.host.layout.hash_columns, 1), dtype=torch.int32)

    # Seed stale non-empty history for "r_restart" (simulating prior run whose
    # release_finished_requests has not yet executed on the device lane).
    engram_host.host.hash_ids([10, 20, 30, 40, 50, 60] * 30, 0, request_id="r_restart")

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.Lock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._in_flight_prefill_slots = set()
    runner.failed = False
    runner.closed = False
    runner.preflight = lambda: None
    runner.runtime = RuntimeConfig(num_speculative_tokens=3, kv_cache_groups=groups, max_seq_len=1024)
    runner._draft_tokens = runner.runtime.num_speculative_tokens
    runner.bindings = SimpleNamespace(cache_groups=groups, reset_request=lambda *_a, **_kw: None)
    runner.ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))

    preview_calls = []
    orig_preview = engram_host.stage_ids_preview
    engram_host.stage_ids_preview = lambda *a, **kw: (preview_calls.append(True), orig_preview(*a, **kw))[1]
    slot_host = SimpleNamespace(topology=topo, fields={"engram_ids": engram_ids}, stage_full=lambda *_a, **_kw: None)

    class _FakeResources:
        _prefill_fwd = object()
        supports_device_prefill_embedding = True

        def __init__(self):
            self.engram_host = engram_host

        def prefill_host_slot(self, _slot):
            return slot_host

        def release_request(self, key):
            self.engram_host.release_request(key)

    runner.resources = _FakeResources()
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=256, max_position_embeddings=1024, model_id="v41"))

    # Prefix cache hit of 256 tokens -> replay starts at max(0, 256 - 128) = 128.
    batch = PrefillBatch(
        request_ids=["r_restart"],
        token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        input_embeddings=None,
        seq_lens=[132],
        chunk_lens=[4],
        chunk_offsets=[0],
        chunk_starts=[128],
        prompt_lens=[260],
        block_ids=[[0, 1]],
        block_ids_by_group=[{"window": (0, 1)}],
        read_block_ids_by_group=[{}],
        cache_partitions=[0],
        prefix_cache_hit_tokens=[256],
    )
    prepared = runner.prepare_prefill(model, batch, buffer_slot=0)
    assert prepared is not None
    assert prepared.engram_commits is None
    assert preview_calls == []

    # Once reset clears stale history and begins an empty replay at start=128,
    # off-lane preview staging is safe again.
    runner._engram_preview_tails = {"r_restart": (132, torch.tensor([1, 2, 3], dtype=torch.int64))}
    runner._reset_request("r_restart", None)
    assert "r_restart" not in runner._engram_preview_tails
    engram_host.host.begin_replay("r_restart", 128)
    prepared_clean = runner.prepare_prefill(model, batch, buffer_slot=0)
    assert prepared_clean is not None and prepared_clean.engram_commits is not None
    assert len(preview_calls) == 1


def test_prepare_decode_propagates_internal_type_error_and_locks_legacy_stub():
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            sliding_window=256,
            max_blocks_per_seq=3,
            num_blocks=16,
            prefix_cacheable=False,
        ),
    )
    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.Lock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._in_flight_prefill_slots = set()
    runner.failed = False
    runner.closed = False
    runner.preflight = lambda: None
    runner._committed_upper_bounds = {}
    runner.runtime = RuntimeConfig(num_speculative_tokens=3, kv_cache_groups=groups, max_seq_len=1024)
    runner._draft_tokens = runner.runtime.num_speculative_tokens
    runner.bindings = SimpleNamespace(cache_groups=groups)

    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))
    step = ledger.begin_prefill([("req1", 0, 0, (10, 11), 2, {"window": (0,)})])
    ledger.commit(step)
    ledger.owners["req1"].anchor_token = 12
    runner.ledger = ledger

    batch = DecodeBatch(
        request_ids=["req1"],
        token_ids=torch.tensor([[12]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([3], dtype=torch.int32),
        block_ids=[[0]],
        block_ids_by_group=[{"window": (0,)}],
        cache_partitions=[0],
    )
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=256, max_position_embeddings=1024))

    # 1. Internal TypeError inside modern prepare_dspark_decode must propagate without silent retry.
    calls = []

    class _BuggyResources:
        def prepare_dspark_decode(self, *, model, batch, buffer_slot=0, async_mode=True, owner_states=None, max_seq_len=None):
            calls.append(1)
            raise TypeError("internal bug")

    runner.resources = _BuggyResources()
    with pytest.raises(TypeError, match="internal bug"):
        runner.prepare_decode(model, batch, buffer_slot=0)
    assert len(calls) == 1

    # 2. Legacy stub without owner_states runs while holding runner._lock.
    lock_held = []

    class _LegacyResources:
        def prepare_dspark_decode(self, *, model, batch, buffer_slot=0, async_mode=True):
            acquired = runner._lock.acquire(blocking=False)
            lock_held.append(not acquired)
            if acquired:
                runner._lock.release()
            return (0,), (0,), ("legacy",)

    runner.resources = _LegacyResources()
    prepared = runner.prepare_decode(model, batch, buffer_slot=0)
    assert lock_held == [True]
    assert prepared.bound_args == ("legacy",)


def test_commit_pre_hashed_initializes_history_bufs_when_missing():
    host = _make_host_engram()
    del host._history_buf
    tokens = [1, 2, 3, 4]
    _, comp = host.preview_hash_ids(tokens, None)
    host.commit_pre_hashed("r_init", 0, tokens, comp)
    assert hasattr(host, "_history_buf") and "r_init" in host._history_buf
    assert host.history["r_init"].numel() == 4
