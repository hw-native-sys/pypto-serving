# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dynamic-serving correctness tests for V4.1 decode Host path optimizations."""

from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.model.deepseek_v41.npu_runner import validate_page_tables
from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources
from pypto_serving.model.deepseek_v41.task_args import RequestLedger, V41CacheGroups
from pypto_serving.serving.memory.kv_cache import KvCacheManager


def _make_v41_groups(*, dp_size: int = 2, max_reqs: int = 4, blocks: int = 32):
    return (
        KVCacheGroupSpec(
            "window", tuple(range(40)), KVCacheSpec(128, 16, 1), 3,
            num_blocks=blocks, num_partitions=dp_size,
            max_requests_per_partition=max_reqs, sliding_window=128, prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            "c2a", (2, 8, 14), KVCacheSpec(128, 16, 2), min(blocks, 64),
            num_blocks=blocks, num_partitions=dp_size,
            max_requests_per_partition=max_reqs, prefix_cacheable=True,
        ),
        KVCacheGroupSpec(
            "c1a", (20, 26, 32), KVCacheSpec(128, 16, 1), min(blocks, 64),
            num_blocks=blocks, num_partitions=dp_size,
            max_requests_per_partition=max_reqs, prefix_cacheable=True,
        ),
    )


def test_ledger_dynamic_arrival_exit_growth_and_conflict_detection():
    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))

    # Prefill request A (length 126: page 0 is still mutable since 126 < 128).
    s1 = ledger.begin_prefill([
        ("a", 0, 0, [1] * 126, 126, {"window": [0], "c2a": [10], "c1a": [20]}),
    ])
    ledger.commit(s1)

    # Request B cannot share mutable page 10 from A even if B claims shared_prefix_tokens=128.
    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_prefill([
            ("b", 0, 0, [1] * 256, 256, {"window": [1, 2], "c2a": [10, 11], "c1a": [21, 22]}),
        ], prefix_cache_hits={"b": 128})

    # Advance A across 128-token boundary (126 -> 130): page 0 flips immutable, page 1 added.
    d1 = ledger.begin_decode(
        [("a", 0, 126, 2, {"window": [0, 1], "c2a": [10, 12], "c1a": [20, 22]})],
        drafts={"a": (0, 0, 0)},
        max_in_flight=2,
        optimistic=True,
    )
    # While d1 is in flight, B cannot steal newly added in-flight page 12.
    ledger.commit(d1, accepted_counts=[4])  # A is now at length 130 -> page 0 immutable!

    # Now B CAN share immutable page 10 at index 0, and cannot alias page 12 (mutable index 1).
    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_prefill([
            ("b", 0, 0, [1] * 256, 256, {"window": [2, 3], "c2a": [10, 12], "c1a": [20, 23]}),
        ], prefix_cache_hits={"b": 128})

    s2 = ledger.begin_prefill([
        ("b", 0, 0, [1] * 256, 256, {"window": [2, 3], "c2a": [10, 13], "c1a": [20, 23]}),
    ], prefix_cache_hits={"b": 128})
    ledger.commit(s2)

    # Self-aliasing on newly appended page must still be rejected.
    with pytest.raises(ValueError, match="must not alias its own cache pages"):
        ledger.begin_decode([
            ("a", 0, 130, 3, {"window": [0, 1], "c2a": [10, 12, 10], "c1a": [20, 22, 24]}),
        ])

    # Mutation of committed prefix must be rejected.
    with pytest.raises(ValueError, match="continuation must preserve committed full-history pages"):
        ledger.begin_decode([
            ("a", 0, 130, 3, {"window": [0, 1], "c2a": [99, 12], "c1a": [20, 22]}),
        ])

    # Releasing A frees page 12 for a new request C, while B still holds immutable page 10.
    ledger.release(["a"], lambda *_: None)
    s3 = ledger.begin_prefill([
        ("c", 0, 0, [1] * 128, 128, {"window": [0], "c2a": [12], "c1a": [22]}),
    ])
    ledger.commit(s3)
    assert "a" not in ledger.owners
    assert "b" in ledger.owners and "c" in ledger.owners


def test_ledger_optimistic_in_flight_and_abort():
    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=1, sliding_groups=("window",))
    s0 = ledger.begin_prefill([
        ("a", 0, 0, [1] * 128, 128, {"window": [0], "c2a": [1], "c1a": [2]}),
        ("b", 0, 0, [1] * 128, 128, {"window": [3], "c2a": [4], "c1a": [5]}),
    ])
    ledger.commit(s0)

    d1 = ledger.begin_decode(
        [
            ("a", 0, 128, 2, {"window": [0, 6], "c2a": [1, 7], "c1a": [2, 8]}),
            ("b", 0, 128, 2, {"window": [3, 9], "c2a": [4, 10], "c1a": [5, 11]}),
        ],
        drafts={"a": (0, 0, 0), "b": (0, 0, 0)},
        max_in_flight=2,
        optimistic=True,
    )
    assert ledger._in_flight_max_advance("a") == 4
    assert ledger._in_flight_min_advance("a") == 1

    # Optimistic d2 only includes A (B exited/paused); B's in-flight page 10 cannot be taken by A.
    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_decode(
            [("a", 0, 132, 3, {"window": [0, 6], "c2a": [1, 7, 10], "c1a": [2, 8, 12]})],
            drafts={"a": (0, 0, 0)},
            max_in_flight=2,
            optimistic=True,
        )

    d2 = ledger.begin_decode(
        [("a", 0, 132, 3, {"window": [0, 6], "c2a": [1, 7], "c1a": [2, 8]})],
        drafts={"a": (0, 0, 0)},
        max_in_flight=2,
        optimistic=True,
    )
    assert ledger._in_flight_max_advance("a") == 8
    assert ledger._in_flight_min_advance("a") == 2

    # Abort d1: B is no longer in flight -> released; A is still in d2 -> deferred & poisoned.
    released = []
    ledger.abort(d1, lambda key, _: released.append(key))
    assert released == ["b"]
    assert ledger.poisoned is True
    assert ledger._in_flight_max_advance("a") == 4
    assert ledger._in_flight_max_advance("b") == 0


def test_kv_cache_request_pin_deferred_free_and_readmission():
    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=16)
    mgr = KvCacheManager(block_size=128, enable_prefix_cache=True)
    mgr.init_groups(groups, max_batch_size=2)

    initial_c2a_free = mgr.group_num_free_blocks("c2a", 0)
    ids_a = mgr.ensure_group_blocks("req_a", 512, partition=0)
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free - 4

    # Acquire two overlapping in-flight request snapshots (async pipeline depth 2).
    snap1 = mgr.retain_request_group_block_snapshot("req_a", ids_a, 0, token_count=512, record_span=False)
    snap2 = mgr.retain_request_group_block_snapshot("req_a", ids_a, 0, token_count=512, record_span=False)

    # Simulate dynamic abort/preemption while BOTH snapshots are still in flight.
    mgr.release_all_group_requests("req_a")
    # Request slot is reopened, but full-history blocks MUST remain pinned (not free!).
    assert mgr.group_request_partition("req_a") is None
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free - 4
    assert mgr.group_num_free_blocks("c1a", 0) == initial_c2a_free - 4

    # Re-admitting a brand-new request with the EXACT SAME request_id gets isolated pins.
    ids_a_new = mgr.ensure_group_blocks("req_a", 256, partition=0)
    assert set(ids_a_new["c2a"]).isdisjoint(ids_a["c2a"])
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free - 6

    # Releasing snap1 keeps old blocks pinned until snap2 also releases.
    mgr.release_group_block_snapshot(snap1, record_span=False)
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free - 6

    # Releasing snap2 frees the old 4 blocks cleanly without touching the new req_a!
    mgr.release_group_block_snapshot(snap2, record_span=False)
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free - 2

    mgr.release_all_group_requests("req_a")
    assert mgr.group_num_free_blocks("c2a", 0) == initial_c2a_free
    assert all(b.ref_cnt == 0 for p in mgr._group_pools.values() for b in p.blocks)


def test_validate_page_tables_incremental_matches_full_checks():
    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=16)
    prev = ({"window": (0, 1), "c2a": (2, 3), "c1a": (4, 5)},)

    # Unchanged prefix returns exact tuple.
    out = validate_page_tables(
        [{"window": [0, 1], "c2a": [2, 3], "c1a": [4, 5]}],
        [0], [256], groups, defer_ownership=True, previous_pages=prev,
    )
    assert out[0]["c2a"] == (2, 3)

    # Appended duplicate in tail must still be rejected.
    with pytest.raises(ValueError, match="must not alias its own cache pages"):
        validate_page_tables(
            [{"window": [0, 1, 7], "c2a": [2, 3, 2], "c1a": [4, 5, 6]}],
            [0], [384], groups, defer_ownership=True, previous_pages=prev,
        )

    # Appended out-of-bounds block in tail must still be rejected.
    with pytest.raises(ValueError, match="exceeds the configured cache pool"):
        validate_page_tables(
            [{"window": [0, 1, 7], "c2a": [2, 3, 99], "c1a": [4, 5, 6]}],
            [0], [384], groups, defer_ownership=True, previous_pages=prev,
        )

    # Mutated prefix element must fall back and reject invalid value.
    with pytest.raises(ValueError, match="nonnegative integers"):
        validate_page_tables(
            [{"window": [0, 1], "c2a": [-1, 3], "c1a": [4, 5]}],
            [0], [256], groups, defer_ownership=True, previous_pages=prev,
        )


def test_stage_dspark_tables_incremental_dynamic_rows_and_ping_pong():
    res = V41ResidentResources.__new__(V41ResidentResources)
    res.cache = SimpleNamespace(plan=SimpleNamespace(family_groups=V41CacheGroups("window", "c2a", "c1a")))
    res.ledger = SimpleNamespace(owners={
        "r0": SimpleNamespace(slot=0, generation=1),
        "r1": SimpleNamespace(slot=2, generation=1),
        "r2": SimpleNamespace(slot=5, generation=1),
    })

    def make_slot():
        return SimpleNamespace(cache_tables={
            "target_window": torch.full((2, 8, 3), -1, dtype=torch.int32),
            "target_c1a": torch.full((2, 8, 16), -1, dtype=torch.int32),
            "target_c2a": torch.full((2, 8, 16), -1, dtype=torch.int32),
            "draft": torch.full((2, 4, 8, 2), -1, dtype=torch.int32),
        })

    slot0, slot1 = make_slot(), make_slot()
    resources = SimpleNamespace(layout=SimpleNamespace(dp_size=2))

    # Step 1 on slot0: r0 (rank 0 row 0, 3 pages) and r1 (rank 0 row 1, 2 pages).
    b1 = SimpleNamespace(
        request_ids=("r0", "r1"),
        block_ids_by_group=(
            {"window": [1, 2], "c1a": [10, 11, 12], "c2a": [20, 21, 22]},
            {"window": [3], "c1a": [13, 14], "c2a": [23, 24]},
        ),
    )
    res._stage_dspark_tables(resources, b1, (0, 0), (0, 1), slot_buffers=slot0)
    assert slot0.cache_tables["target_c1a"][0, 0, :4].tolist() == [10, 11, 12, -1]
    assert slot0.cache_tables["target_c1a"][0, 1, :3].tolist() == [13, 14, -1]
    assert slot0.cache_tables["draft"][0, 0, 1].tolist() == [4, 5]  # slot=2, pages_per_slot=2

    # Step 2 on slot1 (independent ping-pong buffer): r0 grows by 1 page, r1 unchanged.
    b2 = SimpleNamespace(
        request_ids=("r0", "r1"),
        block_ids_by_group=(
            {"window": [1, 2, 4], "c1a": [10, 11, 12, 15], "c2a": [20, 21, 22, 25]},
            {"window": [3], "c1a": [13, 14], "c2a": [23, 24]},
        ),
    )
    res._stage_dspark_tables(resources, b2, (0, 0), (0, 1), slot_buffers=slot1)
    assert slot1.cache_tables["target_c1a"][0, 0, :5].tolist() == [10, 11, 12, 15, -1]
    # slot0 must remain untouched!
    assert slot0.cache_tables["target_c1a"][0, 0, :4].tolist() == [10, 11, 12, -1]

    # Step 3 on slot0: r0 exits! r1 shifts from row 1 -> row 0 (shorter than old r0!),
    # and row 1 is vacated. Tail of row 0 and all of row 1 MUST be cleared to -1!
    b3 = SimpleNamespace(
        request_ids=("r1",),
        block_ids_by_group=(
            {"window": [5], "c1a": [13, 14], "c2a": [23, 24]},
        ),
    )
    res._stage_dspark_tables(resources, b3, (0,), (0,), slot_buffers=slot0)
    assert slot0.cache_tables["target_window"][0, 0].tolist() == [5, -1, -1]
    assert slot0.cache_tables["target_c1a"][0, 0, :4].tolist() == [13, 14, -1, -1]
    assert slot0.cache_tables["target_c2a"][0, 0, :4].tolist() == [23, 24, -1, -1]
    assert slot0.cache_tables["draft"][0, 0, 0].tolist() == [4, 5]
    # Vacated row 1 fully cleared to -1!
    assert (slot0.cache_tables["target_window"][0, 1] == -1).all()
    assert (slot0.cache_tables["target_c1a"][0, 1] == -1).all()
    assert (slot0.cache_tables["target_c2a"][0, 1] == -1).all()
    assert (slot0.cache_tables["draft"][0, :, 1] == -1).all()

    # Step 4: partial write onto a previously inactive rank followed by a failure on the
    # next row must invalidate the shadow cache so the retry clears that partial write.
    bad = SimpleNamespace(
        request_ids=("r2", "r1"),
        block_ids_by_group=(
            {"window": [7], "c1a": [30], "c2a": [31]},
            {"window": [], "c1a": [13], "c2a": [23]},
        ),
    )
    with pytest.raises(Exception, match="missing window pages"):
        res._stage_dspark_tables(resources, bad, (1, 0), (0, 0), slot_buffers=slot0)
    # Row (rank=1, row=0) was partially written before row 1 raised.
    assert slot0.cache_tables["target_c1a"][1, 0, 0].item() == 30
    # Retry with only rank 0: cache invalidation must clear the stale rank 1 write to -1.
    b4 = SimpleNamespace(
        request_ids=("r1",),
        block_ids_by_group=({"window": [6], "c1a": [13, 14], "c2a": [23, 24]},),
    )
    res._stage_dspark_tables(resources, b4, (0,), (0,), slot_buffers=slot0)
    assert slot0.cache_tables["target_c1a"][0, 0, :3].tolist() == [13, 14, -1]
    assert slot0.cache_tables["draft"][0, 0, 0].tolist() == [4, 5]
    assert (slot0.cache_tables["target_window"][1] == -1).all()
    assert (slot0.cache_tables["target_c1a"][1] == -1).all()
    assert (slot0.cache_tables["target_c2a"][1] == -1).all()
    assert (slot0.cache_tables["draft"][1] == -1).all()


def test_deferred_slot_reset_on_active_decode_exit():
    """Releasing a finished request while unrelated decodes are in flight must not stall the pipeline."""
    from threading import Condition, RLock
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._committed_upper_bounds = {"r0": 12, "r1": 12}
    runner._deferred_resets = []

    wait_calls = []
    device_resets = []
    engram_releases = []
    runner.bindings = SimpleNamespace(
        wait=lambda res: wait_calls.append("wait"),
        reset_request=lambda res, key, owner: device_resets.append((key, owner.partition, owner.slot, owner.generation)),
    )
    runner.resources = SimpleNamespace(
        failed=False,
        release_request=lambda key: engram_releases.append(key),
    )

    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    runner.ledger = ledger

    # Prefill r0 and r1 on partition 0 (consuming both slots: 1 and 0).
    p_r0 = {"window": (0,), "c2a": (0,), "c1a": (0,)}
    p_r1 = {"window": (1,), "c2a": (1,), "c1a": (1,)}
    s0 = ledger.begin_prefill([("r0", 0, 0, [1, 2], 2, p_r0), ("r1", 0, 0, [3, 4], 2, p_r1)])
    ledger.commit(s0)
    r0_slot = ledger.owners["r0"].slot
    r0_gen = ledger.owners["r0"].generation
    assert ledger.free[0] == []

    # Step 1: r1 enters an in-flight decode (r0 is NOT in flight).
    d1 = ledger.begin_decode([("r1", 0, 2, 5, p_r1)], max_in_flight=2, optimistic=True)
    runner._in_flight_decodes = 1

    # Release r0 while r1 is in flight: must NOT wait/drain or touch device buffers!
    runner.release_finished_requests(["r0"])
    assert wait_calls == []
    assert device_resets == []
    assert engram_releases == ["r0"]
    assert "r0" not in ledger.owners
    assert "r0" not in runner._committed_upper_bounds
    # Slot remains quarantined (not in free) until synchronous reset runs.
    assert ledger.free[0] == []
    assert len(runner._deferred_resets) == 1

    # Step 2: r1 immediately reuses r0's freed KV pages (block 0) on the very next decode step!
    p_r1_reused = {"window": (1, 0), "c2a": (1, 0), "c1a": (1, 0)}
    d2 = ledger.begin_decode([("r1", 0, 3, 6, p_r1_reused)], max_in_flight=2, optimistic=True)
    runner._in_flight_decodes = 2
    ledger.commit(d1, accepted_counts=[1])
    ledger.commit(d2, accepted_counts=[1])
    runner._in_flight_decodes = 0

    # Flushing deferred resets (e.g. before prefill or on idle release) executes device reset once
    # and returns r0_slot with bumped generation without re-releasing Engram host state.
    with runner._lock:
        runner._flush_deferred_resets_locked()
    assert wait_calls == ["wait"]
    assert device_resets == [("r0", 0, r0_slot, r0_gen)]
    assert engram_releases == ["r0"]  # NOT called a second time
    assert ledger.free[0] == [r0_slot]
    assert runner._deferred_resets == []

    # Re-admitting same request ID "r0" allocates the reset slot with generation bumped
    # (finish_deferred_reset bumps +1 on release and begin_prefill bumps +1 on allocate).
    s_new = ledger.begin_prefill([("r0", 0, 0, [7, 8], 2, {"window": (2,), "c2a": (2,), "c1a": (2,)})])
    ledger.commit(s_new)
    assert ledger.owners["r0"].slot == r0_slot
    assert ledger.owners["r0"].generation == r0_gen + 2


def test_deferred_slot_reset_failure_poisons_and_keeps_slot_quarantined():
    """If device reset fails during deferred flush, ledger is poisoned and slot is not freed."""
    from threading import Condition, RLock
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 1
    runner._in_flight_decode_slots = set()
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._committed_upper_bounds = {}
    runner._deferred_resets = []

    def boom(*_args):
        raise RuntimeError("device copy_to failed")

    runner.bindings = SimpleNamespace(wait=lambda _res: None, reset_request=boom)
    runner.resources = SimpleNamespace(failed=False, release_request=lambda _k: None)

    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    runner.ledger = ledger
    s0 = ledger.begin_prefill([
        ("r0", 0, 0, [1], 1, {"window": (0,), "c2a": (0,), "c1a": (0,)}),
        ("r1", 0, 0, [2], 1, {"window": (1,), "c2a": (1,), "c1a": (1,)}),
    ])
    ledger.commit(s0)
    d1 = ledger.begin_decode([("r1", 0, 1, 3, {"window": (1,), "c2a": (1,), "c1a": (1,)})])

    runner.release_finished_requests(["r0"])
    assert ledger.free[0] == []
    ledger.commit(d1, accepted_counts=[1])
    runner._in_flight_decodes = 0

    from pypto_serving.config.types import ExecutorFatalError

    with pytest.raises(ExecutorFatalError, match="device copy_to failed"):
        with runner._lock:
            runner._flush_deferred_resets_locked()
    assert runner.failed is True
    assert runner.resources.failed is True
    assert ledger.poisoned is True
    assert ledger.free[0] == []
    assert len(runner._deferred_resets) == 1


def test_validate_page_tables_rejects_bool_and_float_on_prefix_match():
    """Fast prefix comparison must never accept bool or float IDs equal to validated ints."""
    groups = _make_v41_groups(blocks=16, dp_size=1)
    prev = validate_page_tables(
        [{"window": [0, 1], "c2a": [0, 1], "c1a": [0, 1]}],
        [0],
        [200],
        groups,
        defer_ownership=True,
    )
    with pytest.raises(ValueError, match="nonnegative integers"):
        validate_page_tables(
            [{"window": [False, True], "c2a": [0, 1], "c1a": [0, 1]}],
            [0],
            [200],
            groups,
            defer_ownership=True,
            previous_pages=prev,
        )
    with pytest.raises(ValueError, match="nonnegative integers"):
        validate_page_tables(
            [{"window": [0, 1, 2], "c2a": [0.0, 1.0, 2], "c1a": [0, 1, 2]}],
            [0],
            [300],
            groups,
            defer_ownership=True,
            previous_pages=prev,
        )


def test_deferred_flush_wait_failure_poisons_and_idle_release_waits_once():
    """bindings.wait failure poisons ledger; idle release with deferred resets waits once."""
    from threading import Condition, RLock
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 1
    runner._in_flight_decode_slots = set()
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._committed_upper_bounds = {}
    runner._deferred_resets = []

    wait_calls = []
    runner.bindings = SimpleNamespace(
        wait=lambda _res: wait_calls.append("wait"),
        reset_request=lambda _res, _k, _o: None,
    )
    runner.resources = SimpleNamespace(failed=False, release_request=lambda _k: None)

    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    runner.ledger = ledger
    s0 = ledger.begin_prefill([
        ("r0", 0, 0, [1], 1, {"window": (0,), "c2a": (0,), "c1a": (0,)}),
        ("r1", 0, 0, [2], 1, {"window": (1,), "c2a": (1,), "c1a": (1,)}),
    ])
    ledger.commit(s0)
    d1 = ledger.begin_decode([("r1", 0, 1, 3, {"window": (1,), "c2a": (1,), "c1a": (1,)})])

    # Detach r0 while r1 is in flight, then finish r1 and release r1 while idle.
    runner.release_finished_requests(["r0"])
    ledger.commit(d1, accepted_counts=[1])
    runner._in_flight_decodes = 0
    runner.release_finished_requests(["r1"])
    assert wait_calls == ["wait"]  # Only ONE wait for both deferred flush and synchronous release.

    # Now verify wait() exception poisons runner and ledger.
    s1 = ledger.begin_prefill([
        ("r2", 0, 0, [1], 1, {"window": (0,), "c2a": (0,), "c1a": (0,)}),
        ("r3", 0, 0, [2], 1, {"window": (1,), "c2a": (1,), "c1a": (1,)}),
    ])
    ledger.commit(s1)
    d2 = ledger.begin_decode([("r3", 0, 1, 3, {"window": (1,), "c2a": (1,), "c1a": (1,)})])
    runner._in_flight_decodes = 1
    runner.release_finished_requests(["r2"])
    ledger.commit(d2, accepted_counts=[1])
    runner._in_flight_decodes = 0
    runner.bindings = SimpleNamespace(
        wait=lambda _res: (_ for _ in ()).throw(RuntimeError("wait failed")),
        reset_request=lambda _res, _k, _o: None,
    )
    from pypto_serving.config.types import ExecutorFatalError

    with pytest.raises(ExecutorFatalError, match="wait failed"):
        with runner._lock:
            runner._flush_deferred_resets_locked()
    assert runner.failed is True
    assert runner.resources.failed is True
    assert ledger.poisoned is True


def test_retain_request_snapshot_detects_middle_block_tampering():
    """Tampering with a middle full-history block must fall back to full validation."""
    groups = _make_v41_groups(blocks=16, dp_size=1)
    mgr = KvCacheManager(block_size=128, enable_prefix_cache=True)
    mgr.init_groups(groups, max_batch_size=2)
    allocated = mgr.ensure_group_blocks("req-0", 384, partition=0)
    assert len(allocated["c1a"]) == 3
    tampered = {
        "window": list(allocated["window"]),
        "c1a": [allocated["c1a"][0], 15, allocated["c1a"][2]],  # 15 is unowned!
        "c2a": list(allocated["c2a"]),
    }
    with pytest.raises(RuntimeError, match="unowned grouped KV block"):
        mgr.retain_request_group_block_snapshot("req-0", tampered, 0, token_count=384)


def test_ledger_begin_decode_copies_mapping_proxy_backing_dict():
    """Mutating a caller's dict behind a MappingProxyType must not mutate retained ledger pages."""
    from types import MappingProxyType

    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    s0 = ledger.begin_prefill([("a", 0, 0, [1], 1, {"window": (0,), "c2a": (0,), "c1a": (1,)})])
    ledger.commit(s0)

    backing = {"window": (0,), "c2a": (0,), "c1a": (1,)}
    proxy = MappingProxyType(backing)
    d1 = ledger.begin_decode([("a", 0, 1, 2, proxy)])
    ledger.commit(d1, accepted_counts=[1])

    # Mutate caller's backing dict after commit; ledger ownership and index must remain intact.
    backing["c1a"] = (9,)
    assert ledger.owners["a"].pages["c1a"] == (1,)
    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_prefill([("b", 0, 0, [3], 1, {"window": (2,), "c2a": (2,), "c1a": (1,)})])


def test_kv_cache_request_pin_releases_post_snapshot_tail_immediately_and_readmits():
    """Tail full-history pages appended after a snapshot must free immediately on request release."""
    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=16)
    mgr = KvCacheManager(block_size=128, enable_prefix_cache=True)
    mgr.init_groups(groups, max_batch_size=2)

    initial_free = mgr.group_num_free_blocks("c1a", 0)
    # 1. Allocate 3 pages (384 tokens) and capture snap1 covering [0..2].
    ids_3 = mgr.ensure_group_blocks("req_a", 384, partition=0)
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 3
    snap1 = mgr.retain_request_group_block_snapshot("req_a", ids_3, 0, token_count=384)

    # 2. Expand req_a to 5 pages (640 tokens) after snap1; capture snap2 covering [0..4],
    #    then expand once more to 6 pages (768 tokens) with no snapshot covering page 5.
    ids_5 = mgr.ensure_group_blocks("req_a", 640, partition=0)
    snap2 = mgr.retain_request_group_block_snapshot("req_a", ids_5, 0, token_count=640)
    mgr.ensure_group_blocks("req_a", 768, partition=0)
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 6

    # 3. Release req_a (e.g. preemption/exit): page 5 (uncovered by any live snapshot) MUST
    #    return immediately, while pages [0..4] remain fenced by snap2.
    mgr.release_all_group_requests("req_a")
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 5

    # 4. Re-admit req_a immediately using the freed capacity while snap1/snap2 are still live!
    mgr.ensure_group_blocks("req_a", 128, partition=0)
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 6

    # 5. Releasing snap2 (out of order before snap1) shrinks coverage from 5 -> 3 and
    #    immediately returns pages [3, 4], keeping only [0..2] fenced by snap1.
    mgr.release_group_block_snapshot(snap2)
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 4  # 3 (snap1) + 1 (new req_a)

    # 6. Releasing snap1 frees [0..2]; releasing new req_a restores full pool capacity.
    mgr.release_group_block_snapshot(snap1)
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free - 1
    mgr.release_all_group_requests("req_a")
    assert mgr.group_num_free_blocks("c1a", 0) == initial_free


def test_scheduler_normal_async_completion_emits_batch_release_profile_span(monkeypatch):
    """Normal async completion must emit one batch-level cache.snapshot.release profiling span."""
    from pypto_serving.serving.sched.scheduler import (
        Request,
        RequestStatus,
        Scheduler,
        SchedulerConfig,
    )

    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=16)
    mgr = KvCacheManager(block_size=128, enable_prefix_cache=True)
    mgr.init_groups(groups, max_batch_size=2)
    sched = Scheduler(
        SchedulerConfig(
            max_num_running_reqs=2,
            max_num_scheduled_tokens=256,
            async_scheduling=True,
        ),
        mgr,
    )
    req0 = Request(request_id="r0", prompt_token_ids=[1, 2, 3, 4], max_new_tokens=4)
    req1 = Request(request_id="r1", prompt_token_ids=[5, 6, 7, 8], max_new_tokens=4)
    sched.add_request(req0)
    sched.add_request(req1)

    spans: list[str] = []
    from contextlib import contextmanager

    import pypto_serving.serving.sched.scheduler as sched_mod

    @contextmanager
    def _record_span(name, *args, **kwargs):
        spans.append(name)
        yield

    monkeypatch.setattr(sched_mod, "profile_span", _record_span)

    out = sched.schedule()
    assert len(out.scheduled_requests) == 2
    sched.advance_after_schedule(out)
    assert spans == ["cache.snapshot.retain"]

    spans.clear()
    sched.update_from_output(out, {"r0": [9], "r1": [10]})
    assert spans == ["cache.snapshot.release"]
    assert req0.status is RequestStatus.RUNNING
    assert req1.status is RequestStatus.RUNNING


def test_select_disable_pgo_programs_policy(monkeypatch):
    """A5 static Calendar caching is enabled by default for V4.1 prefill and decode."""
    from pypto_serving.model.deepseek_v41.metadata import _prefill_shape_bucketing_enabled
    from pypto_serving.model.deepseek_v41.resident_resources import (
        _needs_outer_calendar_hash,
        _select_disable_pgo_programs,
        _v41_calendar_pgo_mode,
    )

    prefill_prog = SimpleNamespace(name="prefill")
    decode_prog = SimpleNamespace(name="decode")
    gen_prog = SimpleNamespace(name="generation_head")
    programs = [prefill_prog, decode_prog, gen_prog]

    for key in (
        "PYPTO_V41_ENABLE_DECODE_PGO",
        "PYPTO_V41_PREFILL_CALENDAR_PGO_MODE",
        "PYPTO_V41_DECODE_CALENDAR_PGO_MODE",
        "PYPTO_V41_PREFILL_SHAPE_BUCKETING",
    ):
        monkeypatch.delenv(key, raising=False)

    # Default: static Calendar caching ("disabled") + prefill shape bucketing enabled.
    assert _v41_calendar_pgo_mode("prefill") == "disabled"
    assert _v41_calendar_pgo_mode("decode") == "disabled"
    assert _prefill_shape_bucketing_enabled() is True
    assert _select_disable_pgo_programs(programs, prefill_prog) == ()

    # Explicitly disabling prefill shape bucketing auto-disables prefill Calendar caching
    # unless PYPTO_V41_PREFILL_CALENDAR_PGO_MODE is explicitly forced.
    monkeypatch.setenv("PYPTO_V41_PREFILL_SHAPE_BUCKETING", "0")
    assert _prefill_shape_bucketing_enabled() is False
    assert _v41_calendar_pgo_mode("prefill") is None
    assert _select_disable_pgo_programs(programs, prefill_prog) == (prefill_prog,)

    monkeypatch.setenv("PYPTO_V41_PREFILL_CALENDAR_PGO_MODE", "static")
    assert _v41_calendar_pgo_mode("prefill") == "disabled"
    assert _select_disable_pgo_programs(programs, prefill_prog) == ()

    monkeypatch.delenv("PYPTO_V41_PREFILL_SHAPE_BUCKETING", raising=False)
    monkeypatch.setenv("PYPTO_V41_ENABLE_DECODE_PGO", "1")
    assert _v41_calendar_pgo_mode("decode") == "default"
    assert _select_disable_pgo_programs([decode_prog], None) == ()

    monkeypatch.delenv("PYPTO_V41_ENABLE_DECODE_PGO", raising=False)
    monkeypatch.setenv("PYPTO_V41_PREFILL_CALENDAR_PGO_MODE", "static")
    monkeypatch.setenv("PYPTO_V41_DECODE_CALENDAR_PGO_MODE", "disabled")
    assert _v41_calendar_pgo_mode("prefill") == "disabled"
    assert _v41_calendar_pgo_mode("decode") == "disabled"
    assert _select_disable_pgo_programs(programs, prefill_prog) == ()
    assert _needs_outer_calendar_hash(SimpleNamespace(outer_calendar_hash=0, calendar_pgo_mode="disabled"))
    assert _needs_outer_calendar_hash(SimpleNamespace(outer_calendar_hash=0, calendar_pgo_mode=2))
    assert _needs_outer_calendar_hash(SimpleNamespace(outer_calendar_hash=0, calendar_pgo_mode="graph_only"))
    monkeypatch.setenv("PYPTO_V41_PREFILL_CALENDAR_PGO_MODE", "off")
    monkeypatch.setenv("PYPTO_V41_DECODE_CALENDAR_PGO_MODE", "off")
    assert _prefill_shape_bucketing_enabled() is False
    assert _select_disable_pgo_programs(programs, prefill_prog) == (
        prefill_prog,
        decode_prog,
        gen_prog,
    )


def test_make_segment_worker_disables_a5_pgo_only_for_selected_programs(monkeypatch):
    """A5 disable_pgo wiring must pass disable_pgo=True only for selected ChipCallables."""
    import sys
    import types

    from pypto_serving.model.deepseek_v41.resident_resources import make_segment_worker

    class _FakeChipCallable:
        def __init__(self, name: str) -> None:
            self.name = name

    prefill_cc = _FakeChipCallable("l2_prefill_fwd_dspark")
    decode_cc = _FakeChipCallable("l2_decode_fwd_dspark")
    prefill_prog = SimpleNamespace(compiled=object())
    decode_prog = SimpleNamespace(compiled=object())
    calls: list[tuple[object, dict]] = []

    class _FakeInnerWorker:
        level = 3
        _config = {"platform": "a5", "runtime": "host_build_graph"}

        def register(self, target, *, workers=None, disable_pgo: bool = False):
            calls.append((target, {"workers": workers, "disable_pgo": disable_pgo}))
            return len(calls)

    class _FakeDistributedWorker:
        def __init__(self, compiled_programs, **kwargs):
            self._w = _FakeInnerWorker()
            loaded = [
                (prefill_prog.compiled, {"l2_prefill_fwd_dspark": prefill_cc}, {}),
                (decode_prog.compiled, {"l2_decode_fwd_dspark": decode_cc}, {}),
            ]
            self._register_and_start_worker(loaded, kwargs.get("config"))

        def _register_and_start_worker(self, loaded, config):
            for _, chip_callables, _ in loaded:
                for cc in chip_callables.values():
                    self._w.register(cc)

    fake_pypto_runtime = types.ModuleType("pypto.runtime")
    fake_pypto_runtime.DistributedWorker = _FakeDistributedWorker
    fake_simpler_worker = types.ModuleType("simpler.worker")
    fake_simpler_worker.ChipCallable = _FakeChipCallable
    monkeypatch.setitem(sys.modules, "pypto.runtime", fake_pypto_runtime)
    monkeypatch.setitem(sys.modules, "simpler.worker", fake_simpler_worker)

    worker = make_segment_worker(
        [prefill_prog, decode_prog],
        run_config=object(),
        disable_pgo_programs=(prefill_prog,),
    )
    assert worker._w.register.__name__ == "register"
    assert calls == [
        (prefill_cc, {"workers": None, "disable_pgo": True}),
        (decode_cc, {"workers": None, "disable_pgo": False}),
    ]

    calls.clear()
    worker_all = make_segment_worker(
        [prefill_prog, decode_prog],
        run_config=object(),
        disable_pgo_programs=(prefill_prog, decode_prog),
    )
    assert worker_all._w.register.__name__ == "register"
    assert calls == [
        (prefill_cc, {"workers": None, "disable_pgo": True}),
        (decode_cc, {"workers": None, "disable_pgo": True}),
    ]

    # enable_pgo_programs overrides pypto#3992's automatic disable_pgo=True for host-tensor callables,
    # and _register_and_start_worker accepts pypto#3999's extra disabled_names argument.
    class _HostTensorDistributedWorker(_FakeDistributedWorker):
        def __init__(self, compiled_programs, **kwargs):
            self._w = _FakeInnerWorker()
            loaded = [
                (prefill_prog.compiled, {"l2_prefill_fwd_dspark": prefill_cc}, {}),
                (decode_prog.compiled, {"l2_decode_fwd_dspark": decode_cc}, {}),
            ]
            self._register_and_start_worker(loaded, kwargs.get("config"), frozenset())

        def _register_and_start_worker(self, loaded, config, disabled_names=frozenset()):
            for _, chip_callables, _ in loaded:
                for cc in chip_callables.values():
                    self._w.register(cc, disable_pgo=True)

    calls.clear()
    fake_pypto_runtime.DistributedWorker = _HostTensorDistributedWorker
    make_segment_worker(
        [prefill_prog, decode_prog],
        run_config=object(),
        disable_pgo_programs=(prefill_prog,),
        enable_pgo_programs=(decode_prog,),
    )
    assert calls == [
        (prefill_cc, {"workers": None, "disable_pgo": True}),
        (decode_cc, {"workers": None, "disable_pgo": False}),
    ]
    fake_pypto_runtime.DistributedWorker = _FakeDistributedWorker

    # Older simpler runtimes without a disable_pgo parameter fall back cleanly.
    legacy_calls: list[object] = []

    class _LegacyInnerWorker:
        level = 3
        _config = {"platform": "a5", "runtime": "host_build_graph"}

        def register(self, target, *, workers=None):
            legacy_calls.append(target)
            return len(legacy_calls)

    class _LegacyDistributedWorker(_FakeDistributedWorker):
        def __init__(self, compiled_programs, **kwargs):
            self._w = _LegacyInnerWorker()
            loaded = [
                (prefill_prog.compiled, {"l2_prefill_fwd_dspark": prefill_cc}, {}),
                (decode_prog.compiled, {"l2_decode_fwd_dspark": decode_cc}, {}),
            ]
            self._register_and_start_worker(loaded, kwargs.get("config"))

    fake_pypto_runtime.DistributedWorker = _LegacyDistributedWorker
    make_segment_worker(
        [prefill_prog, decode_prog],
        run_config=object(),
        disable_pgo_programs=(prefill_prog, decode_prog),
    )
    assert legacy_calls == [prefill_cc, decode_cc]


def test_dspark_max_batch_per_dp_32_layout_topology_and_buckets():
    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkResourceLayout,
        allocate_dspark_host_resources,
        validate_resource_mapping,
    )
    from pypto_serving.model.deepseek_v41.resident_resources import _bucket_dspark_decode_requests
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology.for_decode(tp=1, dp=8, lm_head_tp=8, max_requests=32)
    assert topo.decode_batch == 32
    assert topo.local_capacity == 128

    prefill_topo = SegmentTopology.for_prefill(dp=8, max_tokens=4096, lm_head_tp=8, max_requests=32)
    assert prefill_topo.decode_batch == 32
    assert prefill_topo.local_capacity == 4096

    layout = DSparkResourceLayout(dp_size=8, max_seq_len=4096, vocab_size=129280, max_batch_per_dp=32)
    assert layout.target_rows == 128
    assert layout.padded_rows == 128
    assert layout.state_shapes["slot_ids"] == (8, 32)
    assert layout.decode_shapes["active_widths"] == (8, 32)
    assert layout.decode_shapes["x_hc"] == (8, 128, 4, 5120)
    assert layout.decode_shapes["query_starts"] == (8, 33)

    host = allocate_dspark_host_resources(layout)
    validate_resource_mapping(host, "decode")
    assert host.cache_tables["target_window"].shape == (8, 32, 3)
    assert host.cache_tables["draft"].shape == (8, 3, 32, 3)

    assert _bucket_dspark_decode_requests(1, 32) == 1
    assert _bucket_dspark_decode_requests(9, 32) == 10
    assert _bucket_dspark_decode_requests(16, 32) == 16
    assert _bucket_dspark_decode_requests(17, 32) == 20
    assert _bucket_dspark_decode_requests(21, 32) == 24
    assert _bucket_dspark_decode_requests(25, 32) == 32
    assert _bucket_dspark_decode_requests(16, 16) == 16


def test_hbm_budget_history_kv_sizing_decouples_from_max_num_seqs(monkeypatch):
    import pytest
    from types import SimpleNamespace

    from pypto_serving.model.deepseek_v41.cache_pools import (
        estimate_kv_memory_budget_bytes,
        plan_decode_cache_pools,
    )
    from pypto_serving.model.deepseek_v41.task_args import build_cache_groups
    from pypto_serving.model.deepseek_v41.weight_loader import LayerPlan

    layers = tuple(
        LayerPlan(
            layer_id=i,
            mode="c1a_full" if i == 30 else ("c2a_full" if i in (0, 10, 20) else "c2a_reuse"),
            kv_source=30 if i >= 30 else ((i // 10) * 10),
            index_source=30 if i >= 30 else ((i // 10) * 10),
            candidate_source=30 if i >= 30 else ((i // 10) * 10),
        )
        for i in range(40)
    )
    abi = SimpleNamespace(
        N_LAYERS=40, KV_SOURCE_COUNT=4, C2A_SOURCE_COUNT=3, INDEX_SOURCE_COUNT=4,
        BLOCK_SIZE=128, C2A_STORAGE_ROWS=64, C1A_STORAGE_ROWS=128, COMPRESSED_POOL_UNIT_ROWS=64,
        HEAD_DIM=512, INDEX_DIM=128, INDEX_CACHE_GROUP=32,
        WINDOW_CACHE_BYTES=528, COMPRESSED_CACHE_BYTES=288,
        STATE_CAPACITY=8, STATE_WIDTH=1024, EP_SIZE=8, TP_SIZE=1,
    )
    groups = build_cache_groups(layers, 1048576, dp_size=8, request_slots=16)
    budget_pf = estimate_kv_memory_budget_bytes(
        npu_memory_utilization=0.90, ring_heap_bytes=16 << 30, total_hbm_bytes=96 << 30, ep_size=8,
    )
    monkeypatch.setenv("PYPTO_V41_KV_HBM_SIZING", "1")
    plan_pf = plan_decode_cache_pools(
        layers, groups, max_seq_len=1048576, primary_num_blocks=3 * 16,
        request_slots=16, abi=abi, kv_memory_budget_bytes=budget_pf,
    )
    assert plan_pf.group_blocks["window"] == 48
    assert plan_pf.group_blocks["c2a"] == plan_pf.group_blocks["c1a"] == 190976
    assert plan_pf.physical_group_blocks["c2a"] * 64 * 288 <= (1 << 32) - 1

    # Explicit budget is respected strictly (never overridden upward by legacy slot sizing)
    # and fails clearly if it cannot fit even one max-length sequence.
    plan_1g = plan_decode_cache_pools(
        layers, groups, max_seq_len=1048576, primary_num_blocks=3 * 16,
        request_slots=16, abi=abi, kv_memory_budget_bytes=1 << 30,
    )
    assert 8192 <= plan_1g.group_blocks["c2a"] < 16 * 8192
    with pytest.raises(ValueError, match="cannot fit one max-length sequence"):
        plan_decode_cache_pools(
            layers, groups, max_seq_len=1048576, primary_num_blocks=3 * 16,
            request_slots=16, abi=abi, kv_memory_budget_bytes=512 << 20,
        )

    # EP4 accounts for 2x routed MoE weight reserve (falls back cleanly when 96G headroom <= 0,
    # and sizes conservatively on 128G cards instead of allocating a 20 GiB pool).
    assert estimate_kv_memory_budget_bytes(
        npu_memory_utilization=0.90, ring_heap_bytes=18 << 30, total_hbm_bytes=96 << 30, ep_size=4,
    ) is None
    budget_ep4_128g = estimate_kv_memory_budget_bytes(
        npu_memory_utilization=0.90, ring_heap_bytes=18 << 30, total_hbm_bytes=128 << 30, ep_size=4,
    )
    assert budget_ep4_128g is not None and 8 << 30 <= budget_ep4_128g <= 10 << 30

    monkeypatch.setenv("PYPTO_V41_KV_HBM_SIZING", "0")
    plan_legacy = plan_decode_cache_pools(
        layers, groups, max_seq_len=1048576, primary_num_blocks=3 * 16,
        request_slots=16, abi=abi, kv_memory_budget_bytes=budget_pf,
    )
    assert plan_legacy.group_blocks["c2a"] == 16 * 8192


def test_a5_pd_decode_async_release_and_join_overlap():
    """A5 PD Decode supports async finished release, host-only slot release, and split join overlap."""
    from queue import Queue
    from threading import Condition, RLock
    from types import MappingProxyType, SimpleNamespace

    from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, V41PreparedDecode
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.serving.server.ipc import DecodeRequest, NewRequestData, StepCommand
    from pypto_serving.serving.server.serving_worker import WorkerProcess, _PreparedDecodeWork

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 1
    runner._in_flight_decode_slots = {0}
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._in_flight_prefill_slots = set()
    runner._committed_upper_bounds = {"fin": 10}
    runner._deferred_resets = []
    runner._pd_decode_role = True
    runner._draft_tokens = 5
    runner.runtime = SimpleNamespace(num_speculative_tokens=5)

    host_resets = []
    device_resets = []
    wait_calls = []
    runner.bindings = SimpleNamespace(
        wait=lambda _res: wait_calls.append("wait"),
        reset_request=lambda _res, key, owner: device_resets.append((key, owner.slot)),
    )
    runner.resources = SimpleNamespace(
        failed=False,
        supports_async_dspark_reclaim=True,
        reset_request_host_only=lambda key, owner, *, mark_dirty=False: host_resets.append(
            (key, owner.slot, mark_dirty)
        ),
        release_request=lambda _key: None,
    )

    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    runner.ledger = ledger
    owner_fin = ledger.reserve_import("fin", 0, 4)
    ledger.commit_import("fin", 4, {"window": (0,), "c2a": (0,), "c1a": (0,)}, 0)
    owner_fin.anchor_token = 11
    owner_join = ledger.reserve_import("join", 0, 4)
    ledger.commit_import("join", 4, {"window": (1,), "c2a": (1,), "c1a": (1,)}, 0)
    owner_join.anchor_token = 42
    assert ledger.free[0] == []

    executor = DeepSeekV41PyptoExecutor.__new__(DeepSeekV41PyptoExecutor)
    executor.runners = {"m": runner}
    decode_ext = SimpleNamespace(
        transfer=SimpleNamespace(settings=SimpleNamespace(role="decode")),
        retire=lambda _ids: None,
    )
    executor._pd_extensions = {"m": decode_ext}
    assert executor.supports_async_decode_reclaim is True
    assert executor.supports_async_finished_release is True

    prepared = V41PreparedDecode(
        buffer_slot=1,
        request_ids=("join",),
        requests=(),
        planned_drafts=MappingProxyType({}),
        request_ranks=(0,),
        request_rows=(0,),
        bound_args=(),
    )
    batch = SimpleNamespace(
        request_ids=["join"],
        cache_partitions=[0],
        block_ids_by_group=[{"window": (1,), "c2a": (1,), "c1a": (1,)}],
        prefill_first_tokens=(("join", 42),),
        constraint_states={},
        stop_token_masks={},
    )
    reg = NewRequestData(
        "join", [1, 2, 3, 4], 0.0, 1.0, None,
        initialize_from_cache=True, initial_output_token_ids=(42,),
    )
    assert executor.can_overlap_decode_join(prepared, batch, [reg]) is True
    # Reject mismatched handoff token or non-decode PD role.
    bad_batch = SimpleNamespace(**{**batch.__dict__, "prefill_first_tokens": (("join", 99),)})
    assert executor.can_overlap_decode_join(prepared, bad_batch, [reg]) is False
    executor._pd_extensions = {
        "m": SimpleNamespace(transfer=SimpleNamespace(settings=SimpleNamespace(role="prefill")))
    }
    assert executor.can_overlap_decode_join(prepared, batch, [reg]) is False
    executor._pd_extensions = {"m": decode_ext}

    # Worker allows simultaneous disjoint join + deferred finish on the split path.
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = executor
    worker._pending_decode_condition = Condition()
    worker._pending_decode_request_counts = {}
    worker._pending_prefill_request_counts = {}
    worker.output_queue = Queue()
    work = _PreparedDecodeWork(prepared=prepared, buffer_slot=1, batch=batch)
    cmd_both = StepCommand(
        new_requests=[reg],
        prefill_requests=[],
        decode_requests=[
            DecodeRequest("join", -1, 5, [], block_ids_by_group=batch.block_ids_by_group[0], cache_partition=0)
        ],
        finished_request_ids=["fin"],
        step_id=2,
    )
    assert worker._can_split_decode_output(cmd_both, work) is True
    assert worker._can_defer_finished_release(cmd_both, work) is True

    # Overlapping join + finished ID must NOT take the split path.
    cmd_overlap = StepCommand(
        new_requests=[reg],
        prefill_requests=[],
        decode_requests=cmd_both.decode_requests,
        finished_request_ids=["join"],
        step_id=3,
    )
    assert worker._can_split_decode_output(cmd_overlap, work) is False

    # Host-only PD Decode release frees "fin" without draining, without device copy,
    # and returns its slot directly to ledger.free.
    runner.release_finished_requests(["fin"])
    assert wait_calls == []
    assert device_resets == []
    assert host_resets == [("fin", owner_fin.slot, False)]
    assert "fin" not in ledger.owners
    assert "fin" not in runner._committed_upper_bounds
    assert runner._deferred_resets == []
    assert ledger.free[0] == [owner_fin.slot]


def test_dspark_staged_slot_init_avoids_in_flight_decode_drain():
    """Per-step slot header staging admits joining requests while decode is in flight without draining."""
    from threading import Condition, RLock
    from types import MappingProxyType, SimpleNamespace

    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkResourceLayout,
        _STATE_ANCHOR,
        _STATE_GENERATION,
        _STATE_LIMIT,
        _STATE_VALID,
        allocate_dspark_host_resources,
    )
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, V41PreparedDecode
    from pypto_serving.model.deepseek_v41.resident_resources import (
        ResidentDSparkBuffers,
        V41ResidentResources,
    )
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger

    layout = DSparkResourceLayout(
        dp_size=4, max_batch_per_dp=4, max_seq_len=256, vocab_size=1024, draft_tokens=5,
    )
    host = allocate_dspark_host_resources(layout, pipeline_slots=2)

    buffers = ResidentDSparkBuffers.__new__(ResidentDSparkBuffers)
    buffers.host = host
    buffers._dirty_slots = set()
    copy_calls = []
    buffers._copy_slot_header = lambda rank, slot: copy_calls.append((rank, slot))

    # Simulate rank 0 slot 0 active (already in flight) and rank 0 slot 1 newly joined (dirty).
    buffers.initialize_slot(
        0, 0, generation=1, prompt_length=8, anchor_token=101, position_limit=256, defer_device_copy=True,
    )
    buffers.initialize_slot(
        0, 1, generation=2, prompt_length=12, anchor_token=202, position_limit=256, defer_device_copy=True,
    )
    assert buffers._dirty_slots == {(0, 0), (0, 1)}

    # Exclude in-flight slot (0, 0): only (0, 1) is staged into slot1; (0, 0) stays dirty.
    slot1 = host.decode_slot(1)
    assert buffers.stage_dirty_slots_into(slot1, exclude={(0, 0)}) == ((0, 1),)
    assert buffers._dirty_slots == {(0, 0)}
    assert slot1.init_slot_mask[0].tolist() == [0, 1, 0, 0]
    assert int(slot1.init_state_tokens[0, 1, 0]) == 202
    assert int(slot1.init_state_meta[0, 1, _STATE_VALID]) == 1
    assert int(slot1.init_state_meta[0, 1, _STATE_GENERATION]) == 2
    assert int(slot1.init_state_meta[0, 1, _STATE_ANCHOR]) == 12
    assert int(slot1.init_state_meta[0, 1, _STATE_LIMIT]) == 256

    # Next step reusing slot1 with no dirty non-excluded slots must clear init_slot_mask back to 0.
    assert buffers.stage_dirty_slots_into(slot1, exclude={(0, 0)}) == ()
    assert slot1.init_slot_mask[0].tolist() == [0, 0, 0, 0]

    # End-to-end dispatch_prepared_decode with 1 decode in flight on buffer_slot=0:
    # joining r1 on buffer_slot=1 must NOT wait on _decode_cond and must NOT call flush_dirty_slots.
    buffers._dirty_slots.clear()
    buffers.initialize_slot(
        0, 2, generation=1, prompt_length=16, anchor_token=303, position_limit=256, defer_device_copy=True,
    )
    res = V41ResidentResources.__new__(V41ResidentResources)
    res.failed = False
    res.dspark_param_names = {
        "decode": ("slot_ids", "generations", "init_slot_mask", "init_state_tokens", "init_state_meta"),
    }
    res.dspark_host_resources = host
    res.dspark_buffers = buffers
    submitted = []
    res.submit_dspark_decode = lambda bound_args: (submitted.append(bound_args), SimpleNamespace())[1]

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner.num_pages = 16
    runner.runtime = SimpleNamespace(num_speculative_tokens=5, max_seq_len=256)
    runner._draft_tokens = 5
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 1
    runner._in_flight_decode_slots = {0}
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._committed_upper_bounds = {}
    runner._deferred_resets = []
    runner.resources = res

    ledger = RequestLedger(max_requests=4, max_seq_len=256, partitions=2, sliding_groups=("window",))
    runner.ledger = ledger
    p0 = {"window": (0,), "c2a": (0,), "c1a": (0,)}
    p1 = {"window": (1,), "c2a": (1,), "c1a": (1,)}
    o0 = ledger.reserve_import("r0", 0, 8)
    ledger.commit_import("r0", 8, p0, 0)
    o0.anchor_token = 101
    o1 = ledger.reserve_import("r1", 0, 16)
    ledger.commit_import("r1", 16, p1, 0)
    o1.anchor_token = 303
    # Ensure dirty slot matches o1's assigned slot on partition 0.
    buffers._dirty_slots.clear()
    buffers.host.state.meta[0, o1.slot, _STATE_VALID] = 0
    buffers.initialize_slot(
        0, o1.slot, generation=o1.generation, prompt_length=16, anchor_token=303,
        position_limit=256, defer_device_copy=True,
    )
    # Mark r0 as in-flight step 0.
    ledger.begin_decode([("r0", 0, 8, 101, p0)], drafts={"r0": (0, 0, 0, 0, 0)}, max_in_flight=2)

    prepared = V41PreparedDecode(
        buffer_slot=1,
        request_ids=("r0", "r1"),
        requests=(("r0", 0, 14, 101, p0), ("r1", 0, 16, 303, p1)),
        planned_drafts=MappingProxyType({"r0": (0, 0, 0, 0, 0), "r1": (0, 0, 0, 0, 0)}),
        request_ranks=(0, 0),
        request_rows=(0, 1),
        bound_args=("mock",),
        optimistic=True,
    )
    pending = runner.dispatch_prepared_decode(SimpleNamespace(), SimpleNamespace(), prepared)
    assert pending is not None
    assert len(submitted) == 1
    assert copy_calls == []
    assert buffers._dirty_slots == set()
    assert int(slot1.init_slot_mask[0, o1.slot]) == 1
    assert int(slot1.init_slot_mask[0, o0.slot]) == 0
    assert int(slot1.init_state_tokens[0, o1.slot, 0]) == 303
    assert runner._in_flight_decodes == 2


def test_v41_prefix_probe_quiesces_dispatch_until_after_snapshot(tmp_path, monkeypatch):
    """Prefix probe snapshots must never overlap in-flight decode dispatches."""
    import ctypes
    import threading
    import time

    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
    from tests.v41_prefix_probe import install

    orig_methods = {
        name: getattr(V41ModelRunner, name)
        for name in (
            "_run_transaction",
            "dispatch_prepared_prefill",
            "reclaim_prepared_prefill",
            "run_prefill_in_slot",
            "dispatch_prepared_decode",
            "run_decode",
            "run_prepared_decode",
            "run_dspark_decode_batch",
            "release_finished_requests",
            "_reset_request",
        )
    }
    in_flight = 0
    in_flight_lock = threading.Lock()
    reclaim_done = threading.Event()
    errors: list[BaseException] = []
    copy_calls = 0

    class FakeWorker:
        def copy_from(self, dst_ptr, base_ptr, nbytes, *, src_offset=0, worker_id=0):
            nonlocal copy_calls
            with in_flight_lock:
                if in_flight > 0:
                    raise RuntimeError(f"Worker.copy_from: {in_flight} run(s) still in flight")
            # Hold briefly so an unguarded concurrent dispatch would overlap.
            time.sleep(0.02)
            with in_flight_lock:
                if in_flight > 0:
                    raise RuntimeError(f"Worker.copy_from raced with {in_flight} run(s)")
            ctypes.memset(dst_ptr, 0, nbytes)
            copy_calls += 1

    class FakeCache:
        def __init__(self):
            self.plan = SimpleNamespace(
                family_groups=SimpleNamespace(c2a="c2a", c1a="c1a"),
                group_blocks={"c2a": 4, "c1a": 4},
                group_sources={
                    "c2a": {"compressed": ("c2a_s0",), "index": ("c2a_s0",)},
                    "c1a": {"compressed": ("c1a_s0",), "index": ("c1a_s0",)},
                },
            )
            self._buf = torch.zeros((1, 5, 4), dtype=torch.uint8)

        def view(self, field, source):
            shard = SimpleNamespace(data_ptr=self._buf.data_ptr(), byte_offset=0)
            return SimpleNamespace(shape=self._buf.shape, dtype=self._buf.dtype, shards=(shard,), worker_ids=(0,))

    def fake_dispatch_prefill(self, model, batch, prepared):
        nonlocal in_flight
        with in_flight_lock:
            in_flight += 1
        return SimpleNamespace(
            prepared=prepared,
            step=SimpleNamespace(requests=()),
        )

    def fake_reclaim_prefill(self, pending):
        nonlocal in_flight
        with in_flight_lock:
            in_flight -= 1
        reclaim_done.set()
        return SimpleNamespace()

    def fake_dispatch_decode(self, model, batch, prepared):
        nonlocal in_flight
        with in_flight_lock:
            in_flight += 1
        time.sleep(0.005)
        with in_flight_lock:
            in_flight -= 1
        return SimpleNamespace()

    monkeypatch.setattr(V41ModelRunner, "dispatch_prepared_prefill", fake_dispatch_prefill)
    monkeypatch.setattr(V41ModelRunner, "reclaim_prepared_prefill", fake_reclaim_prefill)
    monkeypatch.setattr(V41ModelRunner, "dispatch_prepared_decode", fake_dispatch_decode)

    try:
        install(tmp_path)
        runner = V41ModelRunner.__new__(V41ModelRunner)
        runner.ledger = SimpleNamespace(owners={})
        runner.resources = SimpleNamespace(
            worker=FakeWorker(),
            cache=FakeCache(),
            prefill_host_slot=lambda slot: SimpleNamespace(fields={}),
        )
        runner._wait_for_in_flight_decodes = lambda: None
        runner._wait_for_in_flight_prefills = lambda: None

        prepared = SimpleNamespace(
            buffer_slot=0,
            requests=(("req-warm", 0, 0, [1, 2, 3], 256, {"c2a": (0,), "c1a": (0,)}),),
            prefix_hits={"req-warm": 128},
        )
        pending = runner.dispatch_prepared_prefill(SimpleNamespace(), SimpleNamespace(), prepared)

        def run_reclaim():
            try:
                runner.reclaim_prepared_prefill(pending)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def run_decode_dispatch():
            try:
                assert reclaim_done.wait(timeout=2.0)
                runner.dispatch_prepared_decode(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t_reclaim = threading.Thread(target=run_reclaim)
        t_decode = threading.Thread(target=run_decode_dispatch)
        t_reclaim.start()
        t_decode.start()
        t_reclaim.join(timeout=5.0)
        t_decode.join(timeout=5.0)
        assert not t_reclaim.is_alive() and not t_decode.is_alive()
        assert errors == []
        assert copy_calls == 24
    finally:
        for name, fn in orig_methods.items():
            setattr(V41ModelRunner, name, fn)


def test_dispatch_prepared_decode_preserves_dirty_slots_on_pre_submit_error():
    from threading import Condition, RLock
    from types import MappingProxyType

    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkResourceLayout,
        allocate_dspark_host_resources,
    )
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner, V41PreparedDecode
    from pypto_serving.model.deepseek_v41.resident_resources import (
        ResidentDSparkBuffers,
        V41ResidentResources,
    )
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger

    layout = DSparkResourceLayout(
        dp_size=4, max_batch_per_dp=4, max_seq_len=256, vocab_size=32, draft_tokens=5,
    )
    host = allocate_dspark_host_resources(layout, pipeline_slots=2)
    buffers = ResidentDSparkBuffers.__new__(ResidentDSparkBuffers)
    buffers.host = host
    buffers._dirty_slots = set()
    buffers.initialize_slot(0, 0, generation=1, prompt_length=8, anchor_token=101, position_limit=256)
    assert buffers._dirty_slots == {(0, 0)}

    res = V41ResidentResources.__new__(V41ResidentResources)
    res.failed = False
    res.dspark_param_names = {
        "decode": ("slot_ids", "generations", "init_slot_mask", "init_state_tokens", "init_state_meta"),
    }
    res.dspark_host_resources = host
    res.dspark_buffers = buffers

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner.num_pages = 16
    runner.runtime = SimpleNamespace(num_speculative_tokens=5, max_seq_len=256)
    runner._draft_tokens = 5
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_prefills = 0
    runner._committed_upper_bounds = {}
    runner._deferred_resets = []
    runner.resources = res
    runner.ledger = RequestLedger(max_requests=4, max_seq_len=256, partitions=1, sliding_groups=("window",))

    prepared = V41PreparedDecode(
        buffer_slot=0,
        request_ids=("missing-req",),
        requests=(("missing-req", 0, 8, 101, {"window": (0,)}),),
        planned_drafts=MappingProxyType({"missing-req": (0, 0, 0, 0, 0)}),
        request_ranks=(0,),
        request_rows=(0,),
        bound_args=("mock",),
        optimistic=False,
    )
    with pytest.raises(Exception):
        runner.dispatch_prepared_decode(SimpleNamespace(), SimpleNamespace(), prepared)
    # Dirty slot must remain queued because dispatch failed before device submission.
    assert buffers._dirty_slots == {(0, 0)}


def test_prepare_decode_waits_for_pending_prefill_finalization():
    import threading
    from threading import Condition, RLock

    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.closed = False
    runner.num_pages = 16
    runner.runtime = SimpleNamespace(num_speculative_tokens=5, max_seq_len=256)
    runner._draft_tokens = 5
    runner._lock = RLock()
    runner._decode_cond = Condition(runner._lock)
    runner._prefill_cond = Condition(runner._lock)
    runner._in_flight_decodes = 0
    runner._in_flight_prefills = 0
    runner._in_flight_decode_slots = set()
    runner._pending_prefill_finalizations = {"r1"}
    runner._pd_prefill_role = False
    runner.ledger = SimpleNamespace(owners={})
    runner.resources = SimpleNamespace(initialize_dspark_prefill=lambda *a: None)

    unblocked = threading.Event()
    errors = []

    def waiter():
        try:
            with runner._prefill_cond:
                while (
                    not runner.failed
                    and not runner.closed
                    and "r1" in runner._pending_prefill_finalizations
                ):
                    runner._prefill_cond.wait(timeout=2.0)
            unblocked.set()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=waiter)
    t.start()
    assert not unblocked.wait(timeout=0.05)
    runner.finalize_prefill(["r1"], [42])
    assert unblocked.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert errors == []
    assert runner._pending_prefill_finalizations == set()


def test_sync_dspark_lowering_abi_accepts_slot_init_fields():
    from pypto_serving.model.deepseek_v41.dspark_resources import (
        DSparkLoweredInputs,
        DSparkResourceLayout,
        V41DSparkLoweringProvider,
        allocate_dspark_host_resources,
    )

    layout = DSparkResourceLayout(
        dp_size=4, max_batch_per_dp=4, max_seq_len=256, vocab_size=32, draft_tokens=5,
    )
    host = allocate_dspark_host_resources(layout, pipeline_slots=1)
    provider = V41DSparkLoweringProvider(
        host,
        decode_param_names=("slot_ids", "generations", "init_slot_mask", "init_state_tokens", "init_state_meta"),
        target_param_names=(),
    )
    lowered = SimpleNamespace(
        workspace={},
        target_model={
            "window_cache_pool": None,
            "compressed_cache_pool": None,
            "index_cache_pool": None,
            "index_cache_scale_pool": None,
            "state_cache_pool": None,
            "attention_num_tokens": None,
            "embedding_weight": None,
            "moe_num_tokens": None,
        },
        draft_model={},
        markov_model={},
    )
    # _validate_compiled_abis must accept init_slot_mask/init_state_tokens/init_state_meta.
    provider._validate_compiled_abis(lowered)
    assert DSparkLoweredInputs is not None


def test_auto_hbm_budget_falls_back_cleanly_while_explicit_budget_raises():
    from pypto_serving.model.deepseek_v41.cache_pools import resolve_history_cache_blocks

    # Automatic budget smaller than one max-length sequence falls back to legacy slot sizing.
    fallback = resolve_history_cache_blocks(
        slots=4,
        history_max_seq_blocks=16,
        c2a_sources=3,
        c1a_sources=1,
        compressed_cache_bytes=512,
        index_dim=128,
        index_cache_group=32,
        kv_memory_budget_bytes=1024,
        explicit_kv_budget=False,
    )
    assert fallback == 64

    # Explicit budget smaller than one max-length sequence remains a hard ValueError.
    with pytest.raises(ValueError, match="cannot fit one max-length sequence"):
        resolve_history_cache_blocks(
            slots=4,
            history_max_seq_blocks=16,
            c2a_sources=3,
            c1a_sources=1,
            compressed_cache_bytes=512,
            index_dim=128,
            index_cache_group=32,
            kv_memory_budget_bytes=1024,
            explicit_kv_budget=True,
        )


def test_validate_page_tables_trust_int_pages_reuses_prev_row_and_checks_small_tail():
    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=32)
    initial = validate_page_tables(
        [{"window": [0, 1], "c2a": [2, 3], "c1a": [4, 5]}],
        [0],
        [256],
        groups,
        defer_ownership=True,
    )
    prev_row = initial[0]

    # Identical list contents reuse the exact prev_row object when trust_int_pages=True.
    same = validate_page_tables(
        [{"window": [0, 1], "c2a": [2, 3], "c1a": [4, 5]}],
        [0],
        [256],
        groups,
        defer_ownership=True,
        previous_pages=initial,
        trust_int_pages=True,
    )
    assert same[0] is prev_row

    # Small tail append (<= 4 pages) rejects aliasing against prev_ids and within tail.
    with pytest.raises(ValueError, match="must not alias its own cache pages"):
        validate_page_tables(
            [{"window": [0, 1, 9], "c2a": [2, 3, 2], "c1a": [4, 5, 6]}],
            [0],
            [384],
            groups,
            defer_ownership=True,
            previous_pages=initial,
            trust_int_pages=True,
        )
    with pytest.raises(ValueError, match="must not alias its own cache pages"):
        validate_page_tables(
            [{"window": [0, 1, 9], "c2a": [2, 3, 7, 7], "c1a": [4, 5, 6, 8]}],
            [0],
            [512],
            groups,
            defer_ownership=True,
            previous_pages=initial,
            trust_int_pages=True,
        )

    # Strict mode (trust_int_pages=False) still rejects bools equal to ints in prefix.
    with pytest.raises(ValueError, match="nonnegative integers"):
        validate_page_tables(
            [{"window": [False, True], "c2a": [2, 3], "c1a": [4, 5]}],
            [0],
            [256],
            groups,
            defer_ownership=True,
            previous_pages=initial,
            trust_int_pages=False,
        )


def test_submit_dspark_decode_uses_worker_bind_tensors_when_available():
    class FakeWorker:
        def __init__(self):
            self.bind_calls = []
            self.submit_calls = []
            self.run_calls = []

        def bind_tensors(self, compiled, *tensors):
            token = ("BINDING", len(self.bind_calls), tensors)
            self.bind_calls.append((compiled, tensors))
            return token

        def submit(self, compiled, *args, config=None):
            self.submit_calls.append((compiled, args, config))
            return "HANDLE"

        def run(self, compiled, *args, config=None):
            self.run_calls.append((compiled, args, config))

    param_infos = (
        SimpleNamespace(name="t0", shape=(4,)),
        SimpleNamespace(name="s0", shape=None),
        SimpleNamespace(name="t1", shape=(2, 2)),
    )
    compiled = SimpleNamespace(_get_metadata=lambda: (param_infos, None, None))
    worker = FakeWorker()
    res = V41ResidentResources.__new__(V41ResidentResources)
    res.__dict__.update(
        worker=worker,
        closed=False,
        failed=False,
        dspark_programs={"decode": SimpleNamespace(compiled=compiled)},
        dspark_param_names={"decode": ("t0", "s0", "t1")},
        run_config=None,
        dspark_host_resources=object(),
        dspark_buffers=None,
        dspark_weights=object(),
        dspark_embedding=object(),
        dspark_cache=object(),
    )
    res._record_first_dispatch = lambda _: None
    bound_args = ("TENSOR0", 42, "TENSOR1")

    assert res.submit_dspark_decode(bound_args) == "HANDLE"
    assert res.submit_dspark_decode(bound_args) == "HANDLE"
    res.run_dspark_decode_bound(bound_args)

    assert len(worker.bind_calls) == 1
    assert worker.bind_calls[0] == (compiled, ("TENSOR0", "TENSOR1"))
    expected_binding = ("BINDING", 0, ("TENSOR0", "TENSOR1"))
    assert len(worker.submit_calls) == 2
    assert worker.submit_calls[0][1] == (expected_binding, 42)
    assert worker.submit_calls[1][1] == (expected_binding, 42)
    assert len(worker.run_calls) == 1
    assert worker.run_calls[0][1] == (expected_binding, 42)


def test_resolve_prepared_decode_plan_reuses_rebased_page_proxies():
    from types import MappingProxyType
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner

    groups = _make_v41_groups(dp_size=1, max_reqs=2, blocks=16)
    ledger = RequestLedger(max_requests=2, max_seq_len=1024, partitions=1, sliding_groups=("window",))
    s0 = ledger.begin_prefill([
        ("r0", 0, 0, [1] * 128, 128, {"window": [0], "c2a": [1], "c1a": [2]}),
    ])
    ledger.commit(s0)
    # Simulate predecessor commit with accepted_count < K+1 (committed length=130, upper bound=134).
    d0 = ledger.begin_decode(
        [("r0", 0, 128, 5, {"window": [0, 3], "c2a": [1, 4], "c1a": [2, 5]})],
        drafts={"r0": (0, 0, 0, 0, 0)},
        max_in_flight=2,
        optimistic=True,
    )
    ledger.commit(d0, accepted_counts=[2])  # length=130
    ledger.owners["r0"].anchor_token = 5

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.runtime = SimpleNamespace(num_speculative_tokens=5)
    runner.bindings = SimpleNamespace(cache_groups=groups)
    runner._committed_upper_bounds = {"r0": 134}

    pages = MappingProxyType({"window": (0, 3), "c2a": (1, 4), "c1a": (2, 5)})
    prepared = SimpleNamespace(
        buffer_slot=0,
        requests=(("r0", 0, 134, 7, pages),),
        planned_drafts={"r0": (0, 0, 0, 0, 0)},
        predecessor_upper_bounds={"r0": 134},
    )

    rebased_reqs, rebased_drafts = runner._resolve_prepared_decode_plan(ledger, prepared, optimistic=True)
    assert rebased_reqs[0][2] == 130  # rebased from optimistic 134 to committed 130
    assert rebased_reqs[0][4] is pages
    assert rebased_drafts["r0"] == (0, 0, 0, 0, 0)
