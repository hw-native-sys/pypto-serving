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
from types import MappingProxyType, SimpleNamespace

import numpy as np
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
from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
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


def test_prepare_decode_runs_staging_outside_runner_lock():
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
    runner._draft_tokens = 3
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
    prepared = runner.prepare_decode(model, batch, buffer_slot=0)
    assert lock_was_free == [True]
    assert "req1" in seen_owner_states
    assert seen_owner_states["req1"][0] == ledger.owners["req1"].slot
    assert prepared.bound_args == ("arg",)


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
    import pytest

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
    runner._draft_tokens = 3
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


def _make_async_prefill_runner(*, world: int = 2, vocab: int = 128, logit_cap: int = 32):
    from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources
    from pypto_serving.model.deepseek_v41.topology import _SAMPLING_INPUTS

    def _make_slot():
        return SimpleNamespace(
            topology=SimpleNamespace(world=world, dp=world, tp=1, local_capacity=16),
            _last_group_counts=(1, 1),
            _full_logit_rows_cap=logit_cap,
            fields={
                "full_sampled_ids": torch.full((world, logit_cap, 8), -1, dtype=torch.int32),
                "full_sampling_temperatures": torch.full((world, logit_cap), 1e-5, dtype=torch.float32),
                "full_sampling_top_ks": torch.full((world, logit_cap), -1, dtype=torch.int32),
                "full_sampling_top_ps": torch.ones((world, logit_cap), dtype=torch.float32),
                "full_sampling_seeds": torch.zeros((world, logit_cap), dtype=torch.int64),
                "full_sampling_positions": torch.zeros((world, logit_cap), dtype=torch.int32),
            },
        )

    slots = (_make_slot(), _make_slot())
    submitted = []
    cleared_draft_slots = []

    class _StubHandle:
        def __init__(self, slot_idx, tok_id):
            self.slot_idx = slot_idx
            self.tok_id = tok_id

        def result(self):
            slots[self.slot_idx].fields["full_sampled_ids"][0, 0, 0] = self.tok_id

    class _StubPrefillFwd:
        arguments = {name: None for name in _SAMPLING_INPUTS}

        def submit(self, **kwargs):
            submitted.append(kwargs)
            slot_idx = 0 if kwargs["metadata"] is slots[0] else 1
            return _StubHandle(slot_idx, 42 + slot_idx)

    res = V41ResidentResources.__new__(V41ResidentResources)
    res.closed = False
    res.failed = False
    res._step = None
    res._group_counts = None
    res._output_rows = None
    res._active_prefill_slot = 0
    res._active_prefill_steps = {}
    res._first_dispatches = {"prefill"}
    res.prefill_hosts = slots
    res.engram_host = None
    res.engram = None
    res._draft_slot_reset = "reset_buf"
    res.dspark_cache = SimpleNamespace(
        clear_slot=lambda rank, slot, reset_buf: cleared_draft_slots.append((rank, slot, reset_buf))
    )
    res._prefill_fwd = _StubPrefillFwd()
    res._prefill_binding = (True,)
    res.final = SimpleNamespace(
        device_logits="dev_logits",
        host=SimpleNamespace(logits=torch.zeros((world, logit_cap, vocab), dtype=torch.float32)),
    )
    res._activate_prefill = lambda: None

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.Lock()
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._decode_cond = threading.Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._in_flight_decodes = 0
    runner._deferred_resets = []
    runner.failed = False
    runner.closed = False
    runner.num_pages = 8
    runner.runtime = SimpleNamespace(num_speculative_tokens=0)
    runner.ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=world, sliding_groups=("window",))
    runner.resources = res
    runner._reset_request = lambda key, owner: None
    return runner, res, slots, submitted, cleared_draft_slots


def test_async_terminal_prefill_dispatch_and_reclaim_uses_slot_buffers(monkeypatch):
    from pypto_serving.config.types import SamplingParams
    from pypto_serving.model.deepseek_v41.npu_runner import V41PreparedPrefill

    runner, res, slots, submitted, cleared_draft_slots = _make_async_prefill_runner()
    assert runner.supports_async_terminal_prefill is True

    monkeypatch.setenv("PYPTO_V41_ASYNC_TERMINAL_PREFILL", "0")
    assert runner.supports_async_terminal_prefill is False
    monkeypatch.delenv("PYPTO_V41_ASYNC_TERMINAL_PREFILL", raising=False)
    assert runner.supports_async_terminal_prefill is True

    prepared = V41PreparedPrefill(
        buffer_slot=1,
        requests=(("req1", 0, 0, (1, 2), 2, {"window": (0,)}),),
        prefix_hits=MappingProxyType({}),
        predicted_slots=MappingProxyType({"req1": (0, 0)}),
        embeddings=None,
        device_embedding=True,
    )
    batch = PrefillBatch(
        request_ids=["req1"],
        token_ids=torch.tensor([1, 2], dtype=torch.long),
        input_embeddings=None,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        chunk_offsets=[0],
        chunk_starts=[0],
        chunk_lens=[2],
        prompt_lens=[2],
        block_ids=[[0]],
        block_ids_by_group=[{"window": (0,)}],
        cache_partitions=[0],
        sampling_params={"req1": SamplingParams(temperature=0.0, top_p=1.0)},
    )
    pending = runner.dispatch_prepared_prefill(
        SimpleNamespace(config=SimpleNamespace(model_id="m")), batch, prepared,
    )
    assert len(submitted) == 1
    assert len(cleared_draft_slots) == 1
    assert submitted[0]["sampled_ids"] is slots[1].fields["full_sampled_ids"]
    assert submitted[0]["sampling_inputs"]["sampling_temperatures"] is slots[1].fields["full_sampling_temperatures"]
    assert submitted[0]["logits"] == "dev_logits"

    out = runner.reclaim_prepared_prefill(pending)
    assert out.sampled_token_ids is not None
    assert int(out.sampled_token_ids[0].item()) == 43
    assert 1 not in res._active_prefill_steps
    assert runner._in_flight_prefills == 0


def test_validate_page_tables_and_ledger_identity_fast_paths():
    import pytest
    from types import MappingProxyType
    from pypto_serving.model.deepseek_v41.npu_runner import validate_page_tables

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
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            max_blocks_per_seq=16,
            num_blocks=32,
        ),
    )
    ledger = RequestLedger(max_requests=4, max_seq_len=2048, partitions=2, sliding_groups=("window",))
    step_p = ledger.begin_prefill([
        ("r0", 0, 0, (1, 2), 2, {"window": (0,), "c2a": (0,)}),
        ("r1", 0, 0, (3, 4), 2, {"window": (1,), "c2a": (1,)}),
    ])
    ledger.commit(step_p)
    ledger.owners["r0"].anchor_token = 10
    ledger.owners["r1"].anchor_token = 11

    prev_pages = [ledger.owners["r0"].pages, ledger.owners["r1"].pages]
    # Unchanged tuples reuse the exact committed MappingProxyType objects.
    same_input = [
        {"window": prev_pages[0]["window"], "c2a": prev_pages[0]["c2a"]},
        {"window": prev_pages[1]["window"], "c2a": prev_pages[1]["c2a"]},
    ]
    validated = validate_page_tables(
        same_input, [0, 0], [6, 6], groups, defer_ownership=True, previous_pages=prev_pages,
    )
    assert isinstance(validated[0], MappingProxyType)
    assert validated[0] is prev_pages[0]
    assert validated[1] is prev_pages[1]

    # Depth-2 pipelined decode hits the O(batch) committed-unchanged fast path.
    reqs0 = (("r0", 0, 2, 10, validated[0]), ("r1", 0, 2, 11, validated[1]))
    drafts = {"r0": (0, 0, 0), "r1": (0, 0, 0)}
    s0 = ledger.begin_decode(reqs0, drafts=drafts, max_in_flight=2, optimistic=True)
    assert s0.requests[0].pages is prev_pages[0]
    reqs1 = (("r0", 0, 6, 0, validated[0]), ("r1", 0, 6, 0, validated[1]))
    s1 = ledger.begin_decode(reqs1, drafts=drafts, max_in_flight=2, optimistic=True)
    assert s1.requests[0].pages is prev_pages[0]

    # Mutating a page to alias another live request still triggers full validation error.
    ledger.commit(s0, accepted_counts=[2, 2])
    ledger.commit(s1, accepted_counts=[2, 2])
    aliased = (("r0", 0, 6, 0, {"window": (1,), "c2a": (0,)}),)
    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_decode(aliased, drafts={"r0": (0, 0, 0)}, max_in_flight=2, optimistic=True)


def test_pipelined_new_prefill_and_host_only_release_overlap_without_drain():
    """New even-start Prefill steps and finished releases overlap at depth 2 with zero device resets."""
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=2,
            max_blocks_per_seq=4,
            num_blocks=16,
            sliding_window=128,
        ),
    )

    class _FakeSlotHost:
        def __init__(self):
            self.fields = {"full_sampled_ids": torch.zeros((2, 4, 1), dtype=torch.int64)}

        def stage_full(self, *_a, **_kw):
            pass

    class _FakeResources:
        def __init__(self):
            self.failed = False
            self._step = None
            self._prefill_fwd = object()
            self.prefill_hosts = (_FakeSlotHost(), _FakeSlotHost())
            self.final = SimpleNamespace(device_logits=object())
            self.engram_host = None
            self.host_only_resets = []
            self.submitted = []

        def prefill_host_slot(self, slot):
            return self.prefill_hosts[slot]

        def begin_step(self, *_a, **_kw):
            pass

        def submit_prefill_fwd(self, step, *, buffer_slot=0):
            ev = threading.Event()
            self.submitted.append((step, buffer_slot, ev))

            class _Handle:
                def result(self_h):
                    ev.wait(timeout=2.0)

            return _Handle()

        def finish_pipelined_prefill(self, *_a, **_kw):
            return SimpleNamespace(last_hidden=None, logits=None, sampled_token_ids=torch.tensor([1]))

        def clear_active_step(self, **_kw):
            pass

        def reset_request_host_only(self, key, owner, *, mark_dirty=False):
            self.host_only_resets.append((key, owner.partition, owner.slot, mark_dirty))

        def release_request(self, _key):
            pass

    device_resets = []
    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner._lock = threading.RLock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._prefill_cond = threading.Condition(runner._lock)
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._prefill_dispatch_seq = 0
    runner._prefill_failed_from_seq = None
    runner._committed_upper_bounds = {}
    runner._deferred_resets = []
    runner.failed = False
    runner.closed = False
    runner.preflight = lambda: None
    runner.runtime = RuntimeConfig(
        num_speculative_tokens=3, kv_cache_groups=groups, max_seq_len=1024, max_batch_size=4,
    )
    runner._draft_tokens = 3
    runner.bindings = SimpleNamespace(
        cache_groups=groups,
        reset_request=lambda _res, key, _owner: device_resets.append(key),
        wait=lambda _res: None,
    )
    runner.ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))
    res = _FakeResources()
    runner.resources = res

    # Admit and commit an earlier request r_done so we can test zero-drain release while r0 is in flight.
    done_step = runner.ledger.begin_prefill([("r_done", 0, 0, (1, 2), 2, {"window": (0,)})])
    runner.ledger.commit(done_step)

    model = SimpleNamespace(
        config=SimpleNamespace(model_id="v41", vocab_size=32, hidden_size=8, max_position_embeddings=1024)
    )

    def _mk_batch(req_id, page_id):
        return PrefillBatch(
            request_ids=[req_id],
            token_ids=torch.tensor([10, 11, 12, 13], dtype=torch.long),
            input_embeddings=torch.zeros((4, 8), dtype=torch.bfloat16),
            seq_lens=[4],
            chunk_offsets=[0],
            chunk_starts=[0],
            chunk_lens=[4],
            prompt_lens=[4],
            block_ids=[[page_id]],
            block_ids_by_group=[{"window": (page_id,)}],
            read_block_ids_by_group=[{}],
            cache_partitions=[0],
            prefix_cache_hit_tokens=[0],
            sampling_params={},
        )

    b0 = _mk_batch("r0", 1)
    p0 = runner.prepare_prefill(model, b0, buffer_slot=0)
    assert p0 is not None
    pending0 = runner.dispatch_prepared_prefill(model, b0, p0)
    assert runner._in_flight_prefills == 1
    assert device_resets == []
    assert res.host_only_resets == [("r0", 0, p0.predicted_slots["r0"][0], True)]

    # Prepare r1 BEFORE releasing r_done so LIFO slot prediction is tested across release_finished_requests.
    b1 = _mk_batch("r1", 2)
    p1 = runner.prepare_prefill(model, b1, buffer_slot=1)
    assert p1 is not None

    # Release finished r_done while r0 is STILL in flight — must NOT drain r0 and must preserve LIFO slot.
    runner.release_finished_requests(["r_done"])
    assert runner._in_flight_prefills == 1
    assert "r_done" not in runner.ledger.owners
    assert device_resets == []
    assert res.host_only_resets[-1][0] == "r_done"

    # Dispatch new even-start request r1 while r0 is STILL in flight — depth-2 overlap with 0 device resets!
    pending1 = runner.dispatch_prepared_prefill(model, b1, p1)
    assert runner._in_flight_prefills == 2
    assert device_resets == []
    assert runner.ledger.owners["r1"].slot == p1.predicted_slots["r1"][0]

    # Complete both in FIFO order.
    for _, _, ev in res.submitted:
        ev.set()
    runner.reclaim_prepared_prefill(pending0)
    runner.reclaim_prepared_prefill(pending1)
    assert runner._in_flight_prefills == 0
    assert runner.ledger.owners["r0"].length == 4
    assert runner.ledger.owners["r1"].length == 4


