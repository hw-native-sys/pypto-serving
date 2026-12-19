# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Phase 1b scheduler and grouped KV cache optimizations."""

from __future__ import annotations

import hashlib
import struct

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.serving.memory.kv_cache import KvCacheManager, hash_block_tokens
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig


def _make_grouped_manager(num_partitions: int = 2) -> KvCacheManager:
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            sliding_window=256,
            max_blocks_per_seq=3,
            prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(1,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            max_blocks_per_seq=64,
            prefix_cacheable=True,
        ),
        KVCacheGroupSpec(
            name="c1a",
            layer_indices=(2,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            max_blocks_per_seq=64,
            prefix_cacheable=True,
        ),
    )
    mgr = KvCacheManager(enable_prefix_cache=True)
    rt = RuntimeConfig(kv_cache_groups=groups)
    mgr.initialize(
        rt,
        num_blocks=16 * num_partitions,
        group_num_blocks={
            "window": 16 * num_partitions,
            "c2a": 64 * num_partitions,
            "c1a": 64 * num_partitions,
        },
    )
    return mgr


def test_hash_block_tokens_matches_struct_reference():
    parent = hashlib.sha256(b"seed").digest()
    tokens = tuple(range(128))
    expected_digest = hashlib.sha256()
    expected_digest.update(parent)
    expected_digest.update(struct.pack(">I", len(tokens)))
    expected_digest.update(struct.pack(f">{len(tokens)}q", *map(int, tokens)))
    assert hash_block_tokens(parent, tokens) == expected_digest.digest()
    assert hash_block_tokens(parent, ()) == hashlib.sha256(parent + struct.pack(">I", 0)).digest()


def test_compute_group_block_hashes_deduplicates_identical_group_specs(monkeypatch):
    mgr = _make_grouped_manager()
    calls = 0
    orig = mgr._iter_token_block_hashes

    def counting(token_ids, block_size):
        nonlocal calls
        calls += 1
        return orig(token_ids, block_size)

    monkeypatch.setattr(mgr, "_iter_token_block_hashes", counting)
    hashes = mgr.compute_group_block_hashes(list(range(512)))
    assert calls == 1
    assert hashes["c2a"] == hashes["c1a"]
    assert hashes["c2a"] is not hashes["c1a"]
    assert len(hashes["c2a"]) == 4


def test_ensure_group_blocks_zero_new_blocks_fast_path_and_growth(monkeypatch):
    mgr = _make_grouped_manager()
    first = mgr.ensure_group_blocks("req-1", 200, partition=0)
    assert len(first["c2a"]) == 2
    assert len(first["window"]) == 2

    # Subsequent calls within allocated logical blocks hit the O(1) fast path.
    def fail_candidate(*_args, **_kwargs):
        raise AssertionError("fast path must not scan candidate partitions")

    monkeypatch.setattr(mgr, "_candidate_group_partitions", fail_candidate)
    same = mgr.ensure_group_blocks("req-1", 256, partition=0)
    assert same == first
    assert same["c2a"] is not first["c2a"]
    monkeypatch.undo()

    # Crossing into the next block grows incrementally.
    grown = mgr.ensure_group_blocks("req-1", 257, partition=0)
    assert len(grown["c2a"]) == 3
    assert grown["c2a"][:2] == first["c2a"]
    assert len(grown["window"]) == 3


def test_can_ensure_group_blocks_scopes_candidate_scan_to_partition(monkeypatch):
    mgr = _make_grouped_manager(num_partitions=4)
    seen_partitions = []
    orig = mgr._candidate_group_partitions

    def spy(request_id, token_count, partitions=None):
        seen_partitions.append(partitions)
        return orig(request_id, token_count, partitions=partitions)

    monkeypatch.setattr(mgr, "_candidate_group_partitions", spy)
    assert mgr.can_ensure_group_blocks("req-p2", 128, partition=2) is True
    assert seen_partitions == [(2,)]


def test_scheduler_pops_finished_requests_without_leaking():
    mgr = KvCacheManager(num_blocks=32, block_size=16, enable_prefix_cache=False)
    sched = Scheduler(SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=64), mgr)
    req = Request(request_id="done-1", prompt_token_ids=[1, 2, 3], max_new_tokens=1, eos_token_id=99)
    sched.add_request(req)
    assert "done-1" in sched.requests
    out = sched.schedule()
    sched.update_from_output(out, {"done-1": [10]})
    assert req.status is RequestStatus.FINISHED_LENGTH
    assert "done-1" not in sched.requests

    req2 = Request(request_id="stop-2", prompt_token_ids=[1, 2, 3], max_new_tokens=4)
    sched.add_request(req2)
    sched.schedule()
    sched.finish_request("stop-2", RequestStatus.FINISHED_STOP)
    assert "stop-2" not in sched.requests


def test_prefill_token_slice_avoids_full_concat_and_matches_property():
    req = Request(request_id="r", prompt_token_ids=[10, 20, 30, 40], max_new_tokens=4)
    req.output_token_ids.extend([50, 60, 70])
    req.num_replay_tokens = 2
    full = req.prefill_token_ids
    assert full == [10, 20, 30, 40, 50, 60]
    for start in range(0, len(full) + 1):
        for stop in range(start, len(full) + 1):
            assert req.prefill_token_slice(start, stop) == full[start:stop]


def test_record_waiting_group_prefix_skips_history_scan_without_checkpoints(monkeypatch):
    mgr = _make_grouped_manager()
    assert mgr.has_checkpoint_state_groups is False
    sched = Scheduler(SchedulerConfig(enable_prefix_cache=True), mgr)

    def fail_history(*_args, **_kwargs):
        raise AssertionError("group_history_prefix_hit should be skipped without checkpoint pools")

    monkeypatch.setattr(mgr, "group_history_prefix_hit", fail_history)
    req = Request(request_id="w1", prompt_token_ids=list(range(256)), max_new_tokens=4)
    req.group_block_hashes = mgr.compute_group_block_hashes(req.prompt_token_ids)
    sched._record_waiting_group_prefix(req, ({}, 0, None))
    assert req.group_shared_prefix_boundary == 0


def test_ensure_group_blocks_materializes_empty_private_group_after_prefix_claim():
    mgr = _make_grouped_manager(num_partitions=1)
    tokens = list(range(384))
    hashes = mgr.compute_group_block_hashes(tokens)
    # Seed prefix cache with the first request across 256 tokens.
    mgr.ensure_group_blocks("seed", 256, partition=0)
    mgr.cache_group_blocks("seed", hashes, 256, {})
    mgr.release_all_group_requests("seed")

    # Claim cached prefix at boundary 256: private `window` is unshared so its
    # claimed physical table starts empty while logical count is 2.
    blocks, boundary, partition = mgr.select_group_prefix_blocks(
        hashes,
        max_cache_hit_tokens=256,
        shareable_group_names=("c2a", "c1a"),
        partition=0,
    )
    assert boundary == 256
    assert partition == 0
    claimed, boundary, partition = mgr.claim_group_prefix_blocks(
        "replay-req", blocks, boundary, partition,
    )
    assert boundary == 256
    assert partition == 0
    assert claimed["window"] == []

    # Replaying up to 256 tokens must NOT take the fast path with an empty
    # private window table; it must materialize the 2 window blocks.
    ensured = mgr.ensure_group_blocks("replay-req", 256, partition=0)
    assert len(ensured["c2a"]) == 2
    assert len(ensured["window"]) == 2
    assert len(set(ensured["window"])) == 2


def test_admit_prefilled_removes_request_when_finished_on_first_token():
    mgr = _make_grouped_manager(num_partitions=1)
    sched = Scheduler(
        SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=1024),
        mgr,
    )
    reservation = mgr.reserve_group_cache("res-1", "pd-done-1", token_capacity=16, partition=0)
    mgr.authorize_group_cache_write(reservation.reservation_id)
    mgr.commit_group_cache(reservation.reservation_id)
    req, output = sched.admit_prefilled(
        request_id="pd-done-1",
        prompt_token_ids=[1, 2, 3, 4],
        first_token=99,
        reservation_id=reservation.reservation_id,
        max_new_tokens=1,
        eos_token_id=99,
    )
    assert output.finished is True
    assert req.status.is_finished
    assert "pd-done-1" not in sched.requests
    assert req not in sched.running


def test_prefix_affinity_waits_for_large_hit_when_partition_transiently_busy():
    mgr = _make_grouped_manager(num_partitions=2)
    # Seed a 512-token prefix (>= 2x per-partition chunk budget of 256) on partition 0.
    prompt = list(range(100, 100 + 640))
    hashes = mgr.compute_group_block_hashes(prompt)
    mgr.ensure_group_blocks("seed", 512, partition=0)
    mgr.cache_group_blocks("seed", hashes, 512, {})
    mgr.release_all_group_requests("seed")

    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=4,
            max_num_scheduled_tokens=512,
            max_num_scheduled_tokens_per_partition=256,
            long_prefill_token_threshold=256,
            max_prefill_tokens_per_request=256,
            max_seq_len=2048,
            enable_prefix_cache=True,
            prefix_cache_affinity_max_wait_steps=2,
        ),
        mgr,
    )
    # Occupy partition 0's 256-token budget on step 1 with an unrelated running prefill.
    busy_req = Request(
        request_id="busy-p0",
        prompt_token_ids=list(range(2000, 2000 + 512)),
        max_new_tokens=4,
    )
    sched.add_request(busy_req)
    out0 = sched.schedule()
    assert out0.scheduled_requests[0].cache_partition == 0
    sched.update_from_output(out0, {})

    # Now add a warm request hitting 512 tokens on partition 0 plus a cold request.
    warm_req = Request(request_id="warm-p0", prompt_token_ids=prompt, max_new_tokens=4)
    cold_req = Request(request_id="cold-other", prompt_token_ids=list(range(5000, 5256)), max_new_tokens=4)
    sched.add_request(warm_req)
    sched.add_request(cold_req)

    # Step 2: busy-p0 uses partition 0's 256-token budget; warm-p0 must wait (not fall back
    # to partition 1), while cold-other is still admitted onto idle partition 1.
    out1 = sched.schedule()
    scheduled_ids = {s.request.request_id: s for s in out1.scheduled_requests}
    assert "busy-p0" in scheduled_ids and scheduled_ids["busy-p0"].cache_partition == 0
    assert "cold-other" in scheduled_ids and scheduled_ids["cold-other"].cache_partition == 1
    assert "warm-p0" not in scheduled_ids
    assert warm_req.prefix_cache_wait_steps == 1
    sched.update_from_output(out1, {"busy-p0": [1], "cold-other": [2]})

    # Step 3: partition 0 is now free; warm-p0 gets admitted on partition 0 WITH its 512-token hit!
    out2 = sched.schedule()
    warm_sched = [s for s in out2.scheduled_requests if s.request.request_id == "warm-p0"]
    assert len(warm_sched) == 1
    assert warm_sched[0].cache_partition == 0
    assert warm_sched[0].num_computed_tokens == 512
    assert warm_req.prefix_cache_wait_steps == 0


def test_grouped_cache_phase_respects_decode_and_prefill_bursts():
    mgr = _make_grouped_manager(num_partitions=1)
    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=4,
            max_num_scheduled_tokens=512,
            max_seq_len=1024,
            requires_homogeneous_prefill_decode=True,
            grouped_decode_burst=3,
            grouped_prefill_burst=2,
        ),
        mgr,
    )
    dec = Request(
        request_id="dec",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=10,
        num_computed_tokens=4,
        output_token_ids=[99],
        status=RequestStatus.RUNNING,
    )
    pre = Request(
        request_id="pre",
        prompt_token_ids=[5] * 256,
        max_new_tokens=4,
        status=RequestStatus.RUNNING,
    )
    sched.running = [dec, pre]
    sched.requests = {"dec": dec, "pre": pre}

    phases = [sched._grouped_cache_phase() for _ in range(10)]
    assert phases == [
        "decode", "decode", "decode",
        "prefill", "prefill",
        "decode", "decode", "decode",
        "prefill", "prefill",
    ]


def _make_tight_window_manager(
    *,
    num_partitions: int = 2,
    window_blocks_per_partition: int = 6,
    prefix_blocks_per_partition: int = 64,
    prefix_max_blocks_per_seq: int = 64,
) -> KvCacheManager:
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            sliding_window=256,
            max_blocks_per_seq=3,
            prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(1,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            max_blocks_per_seq=prefix_max_blocks_per_seq,
            prefix_cacheable=True,
        ),
        KVCacheGroupSpec(
            name="c1a",
            layer_indices=(2,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_partitions=num_partitions,
            max_blocks_per_seq=prefix_max_blocks_per_seq,
            prefix_cacheable=True,
        ),
    )
    mgr = KvCacheManager(enable_prefix_cache=True)
    rt = RuntimeConfig(kv_cache_groups=groups)
    mgr.initialize(
        rt,
        num_blocks=window_blocks_per_partition,
        group_num_blocks={
            "window": window_blocks_per_partition,
            "c2a": prefix_blocks_per_partition,
            "c1a": prefix_blocks_per_partition,
        },
    )
    return mgr


def test_prefix_affinity_waits_on_sliding_window_slot_saturation_and_recovers():
    mgr = _make_tight_window_manager(
        num_partitions=2,
        window_blocks_per_partition=6,
        prefix_blocks_per_partition=64,
    )
    # Seed a 512-token prefix on partition 0.
    prompt = list(range(100, 100 + 640))
    hashes = mgr.compute_group_block_hashes(prompt)
    mgr.ensure_group_blocks("seed", 512, partition=0)
    mgr.cache_group_blocks("seed", hashes, 512, {})
    mgr.release_all_group_requests("seed")

    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=8,
            max_num_scheduled_tokens=512,
            max_num_scheduled_tokens_per_partition=256,
            long_prefill_token_threshold=256,
            max_prefill_tokens_per_request=256,
            max_seq_len=2048,
            enable_prefix_cache=True,
            requires_homogeneous_prefill_decode=True,
            grouped_decode_burst=1,
            grouped_prefill_burst=1,
            prefix_cache_affinity_max_wait_steps=8,
        ),
        mgr,
    )
    # Fill all 6 sliding-window blocks on partition 0 with 2 active decoding requests
    # (3 window blocks each = 6/6 used), leaving partition 1 completely empty.
    for idx in range(2):
        rid = f"dec-{idx}"
        allocated = mgr.ensure_group_blocks(rid, 300, partition=0)
        dec = Request(
            request_id=rid,
            prompt_token_ids=list(range(2000 + idx * 500, 2000 + idx * 500 + 300)),
            max_new_tokens=10,
            num_computed_tokens=300,
            output_token_ids=[99],
            status=RequestStatus.RUNNING,
            cache_partition=0,
            allocated_group_block_ids=allocated,
        )
        sched.running.append(dec)
        sched.requests[rid] = dec

    assert mgr._group_pools["window"].num_free_blocks_in(0) == 0
    assert mgr.can_ensure_prefix_cacheable_blocks("warm-p0", 640, partition=0) is True

    # Add warm request hitting 512 tokens on partition 0.
    warm_req = Request(request_id="warm-p0", prompt_token_ids=prompt, max_new_tokens=4)
    sched.add_request(warm_req)

    # Prefill turn: warm-p0 waits rather than falling back cold to partition 1.
    sched._next_grouped_cache_phase = "prefill"
    sched._grouped_cache_phase_streak = 0
    out0 = sched.schedule()
    assert out0.is_empty
    assert warm_req.prefix_cache_wait_steps == 1
    assert warm_req in sched.waiting

    # Next step rotates to decode and progresses the busy partition.
    out_dec = sched.schedule()
    assert {s.request.request_id for s in out_dec.scheduled_requests} == {"dec-0", "dec-1"}
    assert all(not s.is_prefill for s in out_dec.scheduled_requests)
    sched.update_from_output(out_dec, {"dec-0": [1], "dec-1": [2]})

    # Finish dec-0 so 3 sliding-window blocks open up on partition 0.
    sched.finish_request("dec-0", RequestStatus.FINISHED_STOP)
    assert mgr._group_pools["window"].num_free_blocks_in(0) == 3

    # Next prefill turn admits warm-p0 on partition 0 with its full 512-token prefix hit.
    sched._next_grouped_cache_phase = "prefill"
    sched._grouped_cache_phase_streak = 0
    out1 = sched.schedule()
    warm_sched = [s for s in out1.scheduled_requests if s.request.request_id == "warm-p0"]
    assert len(warm_sched) == 1
    assert warm_sched[0].cache_partition == 0
    assert warm_sched[0].num_computed_tokens == 512
    assert warm_req.prefix_cache_wait_steps == 0


def test_prefix_affinity_falls_back_when_prefix_cacheable_kv_genuinely_full():
    # Prefix-cacheable pools have only 5 blocks per partition (640 tokens total).
    mgr = _make_tight_window_manager(
        num_partitions=2,
        window_blocks_per_partition=16,
        prefix_blocks_per_partition=5,
        prefix_max_blocks_per_seq=5,
    )
    prompt = list(range(100, 100 + 640))
    hashes = mgr.compute_group_block_hashes(prompt)
    mgr.ensure_group_blocks("seed", 512, partition=0)
    mgr.cache_group_blocks("seed", hashes, 512, {})
    mgr.release_all_group_requests("seed")

    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=8,
            max_num_scheduled_tokens=512,
            max_num_scheduled_tokens_per_partition=256,
            long_prefill_token_threshold=256,
            max_prefill_tokens_per_request=256,
            max_seq_len=2048,
            enable_prefix_cache=True,
            prefix_cache_affinity_max_wait_steps=8,
        ),
        mgr,
    )
    # Pin an unrelated 128-token request on partition 0 so c2a/c1a has 4 cached + 1 pinned = 5/5 used.
    # Claiming the 4 cached blocks plus 1 suffix block needs 1 free block, which is unavailable.
    allocated = mgr.ensure_group_blocks("pin-0", 128, partition=0)
    pin = Request(
        request_id="pin-0",
        prompt_token_ids=list(range(9000, 9128)),
        max_new_tokens=10,
        num_computed_tokens=128,
        output_token_ids=[7],
        status=RequestStatus.RUNNING,
        cache_partition=0,
        allocated_group_block_ids=allocated,
    )
    sched.running.append(pin)
    sched.requests["pin-0"] = pin

    warm_req = Request(request_id="warm-oom", prompt_token_ids=prompt, max_new_tokens=4)
    sched.add_request(warm_req)

    out = sched.schedule()
    warm_sched = [s for s in out.scheduled_requests if s.request.request_id == "warm-oom"]
    assert len(warm_sched) == 1
    assert warm_sched[0].cache_partition == 1
    assert warm_sched[0].num_computed_tokens == 0


def test_finish_request_clears_block_hash_buffers():
    mgr = _make_grouped_manager(num_partitions=1)
    sched = Scheduler(
        SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=512, enable_prefix_cache=True),
        mgr,
    )
    req = Request(request_id="h1", prompt_token_ids=list(range(256)), max_new_tokens=4)
    sched.add_request(req)
    assert req.group_block_hashes
    req.block_hashes.append(b"dummy")
    sched.finish_request("h1", RequestStatus.FINISHED_STOP)
    assert req.group_block_hashes == {}
    assert req.block_hashes == []


def test_prefix_affinity_fast_wait_avoids_claim_and_select_while_partition_busy(monkeypatch):
    mgr = _make_tight_window_manager(
        num_partitions=2,
        window_blocks_per_partition=6,
        prefix_blocks_per_partition=64,
    )
    prompt = list(range(100, 100 + 640))
    hashes = mgr.compute_group_block_hashes(prompt)
    mgr.ensure_group_blocks("seed", 512, partition=0)
    mgr.cache_group_blocks("seed", hashes, 512, {})
    mgr.release_all_group_requests("seed")

    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=8,
            max_num_scheduled_tokens=512,
            max_num_scheduled_tokens_per_partition=256,
            long_prefill_token_threshold=256,
            max_prefill_tokens_per_request=256,
            max_seq_len=2048,
            enable_prefix_cache=True,
            prefix_cache_affinity_max_wait_steps=8,
        ),
        mgr,
    )
    # Fill all 6 window blocks on partition 0 with 2 active decoding requests.
    for idx in range(2):
        rid = f"dec-{idx}"
        allocated = mgr.ensure_group_blocks(rid, 300, partition=0)
        dec = Request(
            request_id=rid,
            prompt_token_ids=list(range(2000 + idx * 500, 2000 + idx * 500 + 300)),
            max_new_tokens=10,
            num_computed_tokens=300,
            output_token_ids=[99],
            status=RequestStatus.RUNNING,
            cache_partition=0,
            allocated_group_block_ids=allocated,
        )
        sched.running.append(dec)
        sched.requests[rid] = dec

    warm_req = Request(request_id="warm-fast", prompt_token_ids=prompt, max_new_tokens=4)
    sched.add_request(warm_req)

    select_calls = 0
    claim_calls = 0
    orig_select = mgr.select_group_prefix_blocks
    orig_claim = mgr.claim_group_prefix_blocks

    def spy_select(*args, **kwargs):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*args, **kwargs)

    def spy_claim(*args, **kwargs):
        nonlocal claim_calls
        claim_calls += 1
        return orig_claim(*args, **kwargs)

    monkeypatch.setattr(mgr, "select_group_prefix_blocks", spy_select)
    monkeypatch.setattr(mgr, "claim_group_prefix_blocks", spy_claim)

    # First wait step: select runs once, claim is NEVER called (zero LRU churn).
    sched.schedule()
    assert warm_req.prefix_cache_wait_steps == 1
    assert warm_req.prefix_cache_wait_partition == 0
    assert select_calls == 1
    assert claim_calls == 0

    # Second wait step: O(1) fast defer skips BOTH select and claim!
    sched.schedule()
    assert warm_req.prefix_cache_wait_steps == 2
    assert select_calls == 1
    assert claim_calls == 0

    # Free one window slot on partition 0: warm-fast gets admitted with full 512-token hit.
    sched.finish_request("dec-0", RequestStatus.FINISHED_STOP)
    out = sched.schedule()
    warm_sched = [s for s in out.scheduled_requests if s.request.request_id == "warm-fast"]
    assert len(warm_sched) == 1
    assert warm_sched[0].cache_partition == 0
    assert warm_sched[0].num_computed_tokens == 512
    assert claim_calls == 1


def test_scheduler_add_request_reuses_precomputed_group_block_hashes(monkeypatch):
    mgr = _make_grouped_manager(num_partitions=1)
    sched = Scheduler(
        SchedulerConfig(max_num_running_reqs=4, max_num_scheduled_tokens=512, enable_prefix_cache=True),
        mgr,
    )
    prompt = list(range(256))
    precomputed = mgr.compute_group_block_hashes(prompt)

    def fail_compute(*_args, **_kwargs):
        raise AssertionError("compute_group_block_hashes should be skipped when precomputed")

    monkeypatch.setattr(mgr, "compute_group_block_hashes", fail_compute)
    req = Request(
        request_id="prehashed",
        prompt_token_ids=prompt,
        max_new_tokens=4,
        group_block_hashes=precomputed,
    )
    sched.add_request(req)
    assert req.group_block_hashes is precomputed
