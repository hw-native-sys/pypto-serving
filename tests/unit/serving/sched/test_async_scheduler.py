# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import pytest

from pypto_serving.config.types import (
    KVCacheGroupSpec,
    KVCacheSpec,
    PREFILL_CHUNK_SIZE_CHOICES,
    RuntimeConfig,
)
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestStatus,
    ScheduledRequest,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
)


def test_scheduler_rejects_speculative_depth_larger_than_token_budget():
    with pytest.raises(ValueError, match="one decode token"):
        SchedulerConfig(max_num_scheduled_tokens=4, num_speculative_tokens=4)


@pytest.mark.parametrize("options", [
    {"prefill_chunk_alignment": 0}, {"prefill_chunk_alignment": True},
    {"prefill_chunk_alignment": 1.5},
])
def test_scheduler_rejects_invalid_prefill_chunk_alignment(options):
    with pytest.raises(ValueError, match="prefill.*alignment"):
        SchedulerConfig(max_seq_len=512, **options)


@pytest.mark.parametrize("context", [8, 15, 16])
def test_aligned_prefill_accepts_a_smaller_complete_context(context):
    runtime = RuntimeConfig(max_seq_len=context, max_num_batched_tokens=context,
                            max_prefill_tokens_per_request=context, prefill_chunk_alignment=16)
    scheduler = _prefill_scheduler(max_seq_len=runtime.max_seq_len, max_num_scheduled_tokens=context,
                                   long_prefill_token_threshold=context, prefill_chunk_alignment=16)
    scheduler.add_request(Request("small", list(range(context - 1)), max_new_tokens=1))
    output = scheduler.schedule()
    assert [(item.num_computed_tokens, item.num_new_tokens) for item in output.scheduled_requests] == [(0, context - 1)]


@pytest.mark.parametrize("async_mode", [False, True])
def test_aligned_prefill_defers_ongoing_work_but_uses_arbitrary_terminal_tails(async_mode):
    scheduler = _prefill_scheduler(
        num_blocks=64, max_num_scheduled_tokens=128, long_prefill_token_threshold=32,
        prefill_chunk_alignment=16, max_seq_len=512, async_scheduling=async_mode,
    )
    lengths = {"short": 17, "a": 401, "b": 402, "c": 415, "deferred": 339, "tail": 7}
    for name, length in lengths.items():
        scheduler.add_request(Request(name, list(range(length)), max_new_tokens=1))
    chunks = {name: [] for name in lengths}
    for step in range(100):
        if not scheduler.has_work():
            break
        # Stable per-request recurrence boundaries must survive batch reordering.
        scheduler.running.reverse()
        output = scheduler.schedule()
        assert output.scheduled_requests
        assert output.num_prefill_tokens <= 128
        if step == 0:
            assert [(item.request.request_id, item.num_new_tokens) for item in output.scheduled_requests] == [
                ("short", 17), ("a", 32), ("b", 32), ("c", 32), ("tail", 7),
            ]
            assert [request.request_id for request in scheduler.waiting] == ["deferred"]
        sampled = {}
        for item in output.scheduled_requests:
            start, length = item.num_computed_tokens, item.num_new_tokens
            chunks[item.request.request_id].append((start, length))
            assert start % 16 == 0
            if start + length < item.request.num_prompt_tokens:
                assert length % 16 == 0
            else:
                sampled[item.request.request_id] = [9]
        if async_mode:
            scheduler.advance_after_schedule(output)
        scheduler.update_from_output(output, sampled)
    else:
        pytest.fail("aligned prefill stalled")
    assert not scheduler.has_work()
    assert chunks["a"][-1][1] % 16 == 1
    assert chunks["b"][-1][1] % 16 == 2
    assert chunks["c"][-1][1] % 16 == 15
    assert all(sum(length for _, length in rows) == lengths[name] for name, rows in chunks.items())


@pytest.mark.parametrize("alignment,expected", [(1, [(0, 31), (31, 18)]),
                                               (16, [(0, 16), (16, 16), (32, 17)])])
def test_prefill_alignment_preserves_final_tail_and_single_token_decode(alignment, expected):
    scheduler = _prefill_scheduler(max_num_scheduled_tokens=128, long_prefill_token_threshold=31,
                                   prefill_chunk_alignment=alignment)
    request = Request("request", list(range(49)), max_new_tokens=2)
    scheduler.add_request(request)
    chunks = []
    while request.is_prefill:
        output = scheduler.schedule()
        item, = output.scheduled_requests
        chunks.append((item.num_computed_tokens, item.num_new_tokens))
        terminal = item.num_computed_tokens + item.num_new_tokens == request.num_prompt_tokens
        scheduler.update_from_output(output, {"request": [9]} if terminal else {})
    assert chunks == expected
    decode = scheduler.schedule()
    item, = decode.scheduled_requests
    assert not item.is_prefill and item.num_new_tokens == 1


@pytest.mark.parametrize("chunk_size", PREFILL_CHUNK_SIZE_CHOICES)
def test_scheduler_accepts_model_prefill_chunk_size_choices(chunk_size):
    config = SchedulerConfig(
        long_prefill_token_threshold=chunk_size,
        prefill_chunk_size_choices=PREFILL_CHUNK_SIZE_CHOICES,
    )

    assert config.long_prefill_token_threshold == chunk_size


@pytest.mark.parametrize(
    "chunk_size",
    [128, 3072, 8193],
)
def test_scheduler_rejects_unsupported_model_prefill_chunk_size(chunk_size):
    with pytest.raises(
        ValueError,
        match="long_prefill_token_threshold must be one of",
    ):
        SchedulerConfig(
            long_prefill_token_threshold=chunk_size,
            prefill_chunk_size_choices=PREFILL_CHUNK_SIZE_CHOICES,
        )

def test_scheduler_speculative_output_counts_only_tokens_retained_before_eos():
    manager = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=False), manager)
    request = Request(
        request_id="speculative",
        prompt_token_ids=[1],
        max_new_tokens=4,
        eos_token_id=7,
        num_computed_tokens=1,
        status=RequestStatus.RUNNING,
    )
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request
    scheduled = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request=request, num_new_tokens=1, is_prefill=False)]
    )

    outputs = scheduler.update_from_output(scheduled, {request.request_id: [7, 8]})

    assert request.output_token_ids == [7]
    assert request.num_computed_tokens == 2
    assert request.status is RequestStatus.FINISHED_EOS
    assert [(output.new_token_id, output.finished) for output in outputs] == [(7, True)]


def test_prefix_cache_metrics_count_cacheable_and_hit_tokens_once():
    manager = KvCacheManager(num_blocks=16, block_size=2, enable_prefix_cache=True)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=True), manager)
    cold = Request(
        request_id="cold",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=1,
    )
    scheduler.add_request(cold)

    cold_output = scheduler.schedule()
    assert cold_output.prefix_cache_queries == 4
    assert cold_output.prefix_cache_hits == 0
    scheduler.update_from_output(cold_output, {"cold": 9})

    warm = Request(
        request_id="warm",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=1,
    )
    scheduler.add_request(warm)
    warm_output = scheduler.schedule()

    assert warm_output.prefix_cache_queries == 4
    # The last prompt block is recomputed to produce the first output token.
    assert warm_output.prefix_cache_hits == 2


def _running_decode_request(req_id="r", prompt=(1, 2), first_output=99):
    """A RUNNING request that finished prefill and has one decoded token, i.e.
    ready to schedule its next decode step (num_new_tokens_needed == 1)."""
    return Request(
        request_id=req_id,
        prompt_token_ids=list(prompt),
        max_new_tokens=8,
        num_computed_tokens=len(prompt),
        output_token_ids=[first_output],
        status=RequestStatus.RUNNING,
    )


def _prefill_scheduler(*, num_blocks=8, block_size=128, prefix_cache=False, **config):
    manager = KvCacheManager(num_blocks=num_blocks, block_size=block_size, enable_prefix_cache=prefix_cache)
    return Scheduler(SchedulerConfig(enable_prefix_cache=prefix_cache, **config), manager)


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_prefill_admission_covers_time_to_queue_excluding_hash(monkeypatch, prefix_cache):
    from pypto_serving.observability import pd_diag

    scheduler = _prefill_scheduler(prefix_cache=prefix_cache)
    request = Request("req", [1, 2, 3], max_new_tokens=1)
    records = []
    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    monkeypatch.setattr(pd_diag, "_emit", records.append)
    start = pd_diag.now_ns()
    with pd_diag.request_scope(request.request_id, admission_ns=start):
        scheduler.add_request(request)

    ordered = sorted(records, key=lambda record: record["start_ns"])
    assert [record["span"] for record in ordered] == (
        ["add_request", "hash", "add_request"] if prefix_cache else ["add_request"]
    )
    assert ordered[0]["start_ns"] == start
    assert all(a["end_ns"] == b["start_ns"] for a, b in zip(ordered, ordered[1:]))
    assert ordered[-1]["end_ns"] == request.diag_queue_enter_ns


def test_preemption_refreshes_diag_queue_entry_for_standalone_trace(monkeypatch):
    from pypto_serving.observability import pd_diag

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    monkeypatch.setenv(pd_diag._TRACE_ROLE, "mixed")
    pd_diag.refresh()
    scheduler = _prefill_scheduler(
        num_blocks=8, block_size=1, max_num_scheduled_tokens=2,
        max_prefill_tokens_per_request=2, max_seq_len=16,
    )
    victim = Request(
        "replay", [1, 2], max_new_tokens=3, status=RequestStatus.RUNNING,
        num_computed_tokens=3, output_token_ids=[7, 8],
    )
    victim.diag_queue_enter_ns = None
    scheduler.running = [victim]
    scheduler.requests = {victim.request_id: victim}
    result = scheduler._preempt_lowest_priority(
        Request("other", [1], 1), set(), {}, SchedulerOutput()
    )
    assert result is not None
    assert victim.status is RequestStatus.PREEMPTED
    assert victim.diag_queue_enter_ns is not None


def test_lookup_span_covers_selector_and_excludes_claim(monkeypatch):
    from pypto_serving.observability import pd_diag

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    pd_diag.refresh()
    manager = KvCacheManager(block_size=1, enable_prefix_cache=True)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="test",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=1, page_size_bytes=1),
                max_blocks_per_seq=4,
                num_blocks=16,
            ),
        ),
        max_batch_size=2,
    )
    tokens = [1, 2, 3, 4]
    hashes = manager.compute_group_block_hashes(tokens)
    manager.ensure_group_blocks("seed", 4, partition=0)
    manager.cache_group_blocks("seed", hashes, 4, {})
    manager.release_all_group_requests("seed")
    with pd_diag.schedule_parts(True) as parts:
        blocks, hit, _ = manager.acquire_group_prefix_blocks("req", hashes, max_cache_hit_tokens=4)
    assert hit == 4 and blocks
    assert [name for name, _, _ in parts] == ["lookup"]

    empty = KvCacheManager(block_size=1, enable_prefix_cache=False)
    with pd_diag.schedule_parts(True) as early:
        assert empty.select_group_prefix_blocks({}, max_cache_hit_tokens=4) == ({}, 0, None)
    assert [name for name, _, _ in early] == ["lookup"]


def _grouped_scheduler(
    *,
    num_blocks=64,
    block_size=1,
    max_blocks_per_seq=16,
    **config,
):
    manager = KvCacheManager(block_size=block_size, enable_prefix_cache=False)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="test",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=block_size, page_size_bytes=1),
                max_blocks_per_seq=max_blocks_per_seq,
                num_blocks=num_blocks,
            ),
        ),
        max_batch_size=4,
    )
    scheduler_config = {
        "max_num_running_reqs": 4,
        "max_num_scheduled_tokens": 4,
        "long_prefill_token_threshold": 2,
        "max_prefill_tokens_per_request": 2,
        "max_seq_len": 16,
        "enable_prefix_cache": False,
        "requires_homogeneous_prefill_decode": True,
    }
    scheduler_config.update(config)
    return Scheduler(SchedulerConfig(**scheduler_config), manager)


def _scheduled_phase(output):
    assert output.scheduled_requests
    phases = {item.is_prefill for item in output.scheduled_requests}
    assert len(phases) == 1
    return "prefill" if phases.pop() else "decode"


@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
def test_short_tail_keeps_next_owners_full_prefill_chunk_intact(preserve, async_mode):
    scheduler = _grouped_scheduler(
        async_scheduling=async_mode, preserve_prefill_chunks=preserve,
        max_num_scheduled_tokens=2048, max_prefill_tokens_per_request=2048,
        long_prefill_token_threshold=2048, max_seq_len=4096,
        block_size=128, max_blocks_per_seq=32, num_blocks=128,
    )
    for name, length in (("first", 2049), ("second", 2051)):
        scheduler.add_request(Request(name, list(range(length)), max_new_tokens=1))
    waves = []
    for _ in range(8):
        output = scheduler.schedule()
        if output.is_empty:
            break
        waves.append([(s.request.request_id, s.num_computed_tokens, s.num_new_tokens)
                      for s in output.scheduled_requests])
        scheduler.advance_after_schedule(output)
        tokens = {s.request.request_id: [100] for s in output.scheduled_requests
                  if s.num_computed_tokens + s.num_new_tokens >= s.request.num_prompt_tokens}
        scheduler.update_from_output(output, tokens)
    assert not scheduler.has_work()
    if preserve:
        assert waves == [[("first", 0, 2048)], [("first", 2048, 1)],
                         [("second", 0, 2048)], [("second", 2048, 3)]]
    else:
        assert waves == [[("first", 0, 2048)], [("first", 2048, 1), ("second", 0, 2047)],
                         [("second", 2047, 4)]]


def test_prefill_chunk_preservation_allows_short_spans_and_running_owner_progress():
    scheduler = _prefill_scheduler(preserve_prefill_chunks=True,
                                   max_num_scheduled_tokens=8, max_prefill_tokens_per_request=8)
    long = Request("long", list(range(24)), max_new_tokens=1,
                   num_computed_tokens=8, status=RequestStatus.RUNNING)
    short = Request("short", [1, 2, 3], max_new_tokens=1, status=RequestStatus.RUNNING)
    assert scheduler._limit_scheduled_tokens(long, 7) == 0
    assert scheduler._limit_scheduled_tokens(long, 8) == 8
    assert scheduler._limit_scheduled_tokens(short, 7) == 3
    # A configured chunk ceiling larger than the step budget must not starve.
    scheduler.config.max_prefill_tokens_per_request = 16
    assert scheduler._limit_scheduled_tokens(long, 8) == 8


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("max_new_tokens", [1, 4])
def test_older_prefill_reply_preserves_terminal_chunks_output_reservation(grouped, max_new_tokens):
    factory = _grouped_scheduler if grouped else _prefill_scheduler
    scheduler = factory(async_scheduling=True, max_num_scheduled_tokens=2,
                        max_prefill_tokens_per_request=2)
    request = Request("chunked", [1, 2, 3, 4, 5, 6], max_new_tokens=max_new_tokens)
    scheduler.add_request(request)
    pending = []
    for _ in range(3):
        output = scheduler.schedule()
        assert len(output.scheduled_requests) == 1
        scheduler.advance_after_schedule(output)
        pending.append(output)
    assert request.num_computed_tokens == 6
    assert request.num_output_placeholders == 1

    for output in pending[:-1]:
        assert scheduler.update_from_output(output, {}) == []
        assert request.num_output_placeholders == 1
        assert request.num_computed_tokens == 6
        assert request.output_token_ids == []
    if max_new_tokens == 1:
        assert scheduler.schedule().is_empty
    scheduler.update_from_output(pending[-1], {request.request_id: [100]})
    assert request.num_output_placeholders == 0
    assert request.output_token_ids == [100]
    assert request.num_computed_tokens == 6
    assert request.status is (RequestStatus.FINISHED_LENGTH if max_new_tokens == 1
                              else RequestStatus.RUNNING)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("prompt_len,max_new_tokens", [(1, 1), (5, 1), (5, 2), (5, 8)])
def test_pipeline_schedules_only_the_requested_outputs(async_mode, prompt_len, max_new_tokens):
    scheduler = _prefill_scheduler(
        async_scheduling=async_mode, max_num_scheduled_tokens=2,
        long_prefill_token_threshold=2,
    )
    request = Request("bounded", list(range(prompt_len)), max_new_tokens=max_new_tokens)
    scheduler.add_request(request)
    pending = []
    depth = 2 if async_mode else 1
    sampled_tokens = []
    scheduled_steps = 0
    for _ in range(64):
        dispatched = False
        if len(pending) < depth and scheduler.has_work():
            output = scheduler.schedule()
            if not output.is_empty:
                scheduled_steps += 1
                scheduler.advance_after_schedule(output)
                pending.append(output)
                dispatched = True
        if pending and (len(pending) >= depth or not dispatched):
            output = pending.pop(0)
            item = output.scheduled_requests[0]
            tokens = {}
            if not item.is_prefill or item.num_computed_tokens + item.num_new_tokens >= prompt_len:
                token = 100 + len(sampled_tokens)
                sampled_tokens.append(token)
                tokens[request.request_id] = token
            scheduler.update_from_output(output, tokens)
        if not pending and not scheduler.has_work():
            break
    else:
        pytest.fail("Pipeline did not drain after reaching the output limit")

    assert sampled_tokens == request.output_token_ids == list(range(100, 100 + max_new_tokens))
    assert scheduled_steps == (prompt_len + 1) // 2 + max_new_tokens - 1
    assert request.status is RequestStatus.FINISHED_LENGTH
    assert request.num_output_placeholders == 0


def test_pending_length_limit_keeps_other_decode_requests_pipelined():
    scheduler = _prefill_scheduler(async_scheduling=True)
    short = _running_decode_request("short")
    short.max_new_tokens = 2
    long = _running_decode_request("long")
    scheduler.running = [short, long]
    scheduler.requests = {r.request_id: r for r in scheduler.running}

    first = scheduler.schedule()
    scheduler.advance_after_schedule(first)
    second = scheduler.schedule()
    assert [s.request.request_id for s in second.scheduled_requests] == ["long"]
    scheduler.advance_after_schedule(second)
    scheduler.update_from_output(first, {"short": 100, "long": 100})
    scheduler.update_from_output(second, {"long": 101})

    assert short.status is RequestStatus.FINISHED_LENGTH
    assert short.output_token_ids == [99, 100]
    assert long.output_token_ids == [99, 100, 101]
    assert long.num_output_placeholders == 0


def test_pending_length_limit_does_not_select_an_empty_decode_phase():
    scheduler = _grouped_scheduler(async_scheduling=True)
    short = Request("short", [1, 2], max_new_tokens=1)
    scheduler.add_request(short)
    terminal = scheduler.schedule()
    scheduler.advance_after_schedule(terminal)
    scheduler.add_request(Request("waiting", [3, 4], max_new_tokens=1))

    next_output = scheduler.schedule()
    assert _scheduled_phase(next_output) == "prefill"
    assert [s.request.request_id for s in next_output.scheduled_requests] == ["waiting"]
    scheduler.update_from_output(terminal, {"short": 100})
    assert short.status is RequestStatus.FINISHED_LENGTH


def test_speculative_shortfall_reconciles_with_lookahead_at_length_limit():
    scheduler = _mtp_scheduler(async_mode=True)
    request = _mtp_request()
    request.max_new_tokens = 3
    scheduler.running = [request]
    scheduler.requests = {request.request_id: request}

    first = scheduler.schedule()
    scheduler.advance_after_schedule(first)
    second = scheduler.schedule()
    assert not second.is_empty
    scheduler.advance_after_schedule(second)

    scheduler.update_from_output(first, {request.request_id: [100]})
    assert scheduler.schedule().is_empty
    scheduler.update_from_output(second, {request.request_id: [101, 102]})
    assert request.output_token_ids == [99, 100, 101]
    assert request.num_output_placeholders == 0
    assert request.status is RequestStatus.FINISHED_LENGTH


@pytest.mark.parametrize("termination", ["eos", "abort"])
def test_pending_length_limit_allows_termination_and_cache_release(termination):
    scheduler = _prefill_scheduler(async_scheduling=True)
    request = Request("bounded", [1, 2], max_new_tokens=2, eos_token_id=100)
    scheduler.add_request(request)
    free_before = scheduler.kv_cache_manager.num_free_blocks
    prefill = scheduler.schedule()
    scheduler.advance_after_schedule(prefill)
    decode = scheduler.schedule()
    scheduler.advance_after_schedule(decode)
    assert scheduler.schedule().is_empty

    if termination == "abort":
        scheduler.abort_request(request.request_id)
    scheduler.update_from_output(prefill, {request.request_id: 100})
    assert scheduler.update_from_output(decode, {request.request_id: 101}) == []
    assert request.status is (
        RequestStatus.FINISHED_ABORTED if termination == "abort" else RequestStatus.FINISHED_EOS
    )
    assert request.output_token_ids == ([] if termination == "abort" else [100])
    assert scheduler.kv_cache_manager.num_free_blocks == free_before
    assert not scheduler.has_work()


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("preserve_prefill_chunks", [False, True])
def test_grouped_cache_round_robins_prefill_and_decode_steps(async_scheduling, preserve_prefill_chunks):
    scheduler = _grouped_scheduler(async_scheduling=async_scheduling,
                                   preserve_prefill_chunks=preserve_prefill_chunks)
    prefill = Request(
        request_id="prefill",
        prompt_token_ids=list(range(6)),
        max_new_tokens=1,
        status=RequestStatus.RUNNING,
    )
    decode = _running_decode_request(req_id="decode")
    scheduler.running = [prefill, decode]
    scheduler.requests = {request.request_id: request for request in scheduler.running}

    phases = []
    prefill_offsets = []
    decode_offsets = []
    pending = []
    for token_id in range(4):
        output = scheduler.schedule()
        phase = _scheduled_phase(output)
        phases.append(phase)
        offsets = [item.num_computed_tokens for item in output.scheduled_requests]
        if phase == "prefill":
            prefill_offsets.extend(offsets)
        else:
            decode_offsets.extend(offsets)
        if async_scheduling:
            scheduler.advance_after_schedule(output)
        pending.append((output, {} if phase == "prefill" else {"decode": [200 + token_id]}))
        if not async_scheduling or len(pending) == 2:
            for pending_output, tokens in pending:
                scheduler.update_from_output(pending_output, tokens)
            pending.clear()

    assert phases == ["decode", "prefill", "decode", "prefill"]
    assert prefill_offsets == [0, 2]
    assert decode_offsets == [2, 3]
    assert decode.num_output_placeholders == 0


def test_grouped_cache_can_mix_phases_without_a_homogeneous_kernel_contract():
    scheduler = _grouped_scheduler(requires_homogeneous_prefill_decode=False)
    prefill = Request(
        request_id="prefill",
        prompt_token_ids=list(range(6)),
        max_new_tokens=1,
        status=RequestStatus.RUNNING,
    )
    decode = _running_decode_request(req_id="decode")
    scheduler.running = [prefill, decode]
    scheduler.requests = {request.request_id: request for request in scheduler.running}

    output = scheduler.schedule()

    assert {item.is_prefill for item in output.scheduled_requests} == {False, True}


@pytest.mark.parametrize("async_mode", [False, True])
def test_qwen38_preserves_full_prefill_budget_beside_decode(async_mode):
    # Qwen3.8's serving config derives this from the kernel contract; the
    # scheduler only sees the resolved flag.
    scheduler = _grouped_scheduler(
        block_size=128, max_blocks_per_seq=32, max_num_running_reqs=2,
        max_num_scheduled_tokens=2048, long_prefill_token_threshold=2048,
        max_prefill_tokens_per_request=2048, max_seq_len=4096,
        requires_homogeneous_prefill_decode=True,
        async_scheduling=async_mode,
    )
    prefill = Request(
        request_id="prefill", prompt_token_ids=[1] * 2048, max_new_tokens=8,
        status=RequestStatus.RUNNING,
    )
    decode = _running_decode_request(req_id="decode")
    scheduler.running = [decode, prefill]
    scheduler.requests = {request.request_id: request for request in scheduler.running}

    first = scheduler.schedule()
    assert [(item.is_prefill, item.num_new_tokens) for item in first.scheduled_requests] == [(False, 1)]
    if async_mode:
        scheduler.advance_after_schedule(first)
    scheduler.update_from_output(first, {"decode": [200]})
    second = scheduler.schedule()
    assert [(item.is_prefill, item.num_new_tokens) for item in second.scheduled_requests] == [(True, 2048)]
    if async_mode:
        scheduler.advance_after_schedule(second)
    scheduler.update_from_output(second, {"prefill": [201]})
    third = scheduler.schedule()
    assert all(not item.is_prefill for item in third.scheduled_requests)
    assert {item.request.request_id for item in third.scheduled_requests} == {"decode", "prefill"}


def test_grouped_cache_terminal_barrier_allows_waiting_prefill():
    scheduler = _grouped_scheduler(
        async_scheduling=True,
        num_speculative_tokens=1,
    )
    running = Request(
        request_id="terminal",
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
        num_computed_tokens=2,
        num_output_placeholders=1,
        terminal_prefill_in_flight=True,
        status=RequestStatus.RUNNING,
    )
    scheduler.running.append(running)
    scheduler.requests[running.request_id] = running
    prefill = Request("prefill", list(range(6)), max_new_tokens=1)
    scheduler.add_request(prefill)

    prefill_step = scheduler.schedule()

    assert _scheduled_phase(prefill_step) == "prefill"
    assert [item.request.request_id for item in prefill_step.scheduled_requests] == ["prefill"]
    assert not scheduler.waiting
    assert prefill in scheduler.running


def test_grouped_cache_empty_prefill_attempt_does_not_starve_decode():
    scheduler = _grouped_scheduler(
        num_blocks=1,
        block_size=4,
        max_blocks_per_seq=1,
        max_seq_len=4,
    )
    decode = Request(
        request_id="decode",
        prompt_token_ids=[1],
        max_new_tokens=4,
        num_computed_tokens=1,
        output_token_ids=[9],
        status=RequestStatus.RUNNING,
    )
    scheduler.running.append(decode)
    scheduler.requests[decode.request_id] = decode
    scheduler.add_request(Request("prefill", [3, 4], max_new_tokens=1))

    first_decode = scheduler.schedule()
    scheduler.update_from_output(first_decode, {"decode": [10]})
    # When the prefill turn cannot allocate any waiting request, it falls back
    # to scheduling runnable decode in the same step instead of emitting an idle bubble.
    fallback_decode = scheduler.schedule()
    scheduler.update_from_output(fallback_decode, {"decode": [11]})
    second_decode = scheduler.schedule()

    assert _scheduled_phase(first_decode) == "decode"
    assert _scheduled_phase(fallback_decode) == "decode"
    assert _scheduled_phase(second_decode) == "decode"
    assert [r.request_id for r in scheduler.waiting] == ["prefill"]


def test_scheduler_does_not_readmit_an_async_preemption_in_the_same_step():
    scheduler = _prefill_scheduler(
        num_blocks=3,
        block_size=1,
        max_num_running_reqs=4,
        max_num_scheduled_tokens=4,
        long_prefill_token_threshold=2,
        max_prefill_tokens_per_request=2,
        max_seq_len=16,
        async_scheduling=True,
    )
    decode = _running_decode_request(req_id="decode")
    scheduler.running = [decode]
    scheduler.requests = {decode.request_id: decode}

    decode_step = scheduler.schedule()
    scheduler.advance_after_schedule(decode_step)
    prefill = Request("prefill", [1], max_new_tokens=1, status=RequestStatus.RUNNING)
    scheduler.running.insert(0, prefill)
    scheduler.requests[prefill.request_id] = prefill
    prefill_step = scheduler.schedule()
    scheduler.advance_after_schedule(prefill_step)

    assert [item.request.request_id for item in decode_step.scheduled_requests] == ["decode"]
    assert [item.request.request_id for item in prefill_step.scheduled_requests] == ["prefill"]
    assert [request.request_id for request in prefill_step.preempted_requests] == ["decode"]
    assert decode.status is RequestStatus.PREEMPTED
    assert [request.request_id for request in scheduler.waiting] == ["decode"]

    scheduler.update_from_output(decode_step, {"decode": [10]})
    assert decode.output_token_ids == [99]

    scheduler.update_from_output(prefill_step, {"prefill": [20]})
    restarted = scheduler.schedule()
    assert [item.request.request_id for item in restarted.scheduled_requests] == ["decode"]
    assert restarted.scheduled_requests[0].is_prefill
    assert restarted.scheduled_requests[0].num_computed_tokens == 0


@pytest.mark.parametrize("speculative", [0, 7])
def test_replay_chunk_reclaim_preserves_the_later_terminal_placeholder(speculative):
    scheduler = _prefill_scheduler(
        num_blocks=32, block_size=2, max_num_scheduled_tokens=16,
        long_prefill_token_threshold=2, async_scheduling=True,
        num_speculative_tokens=speculative, supports_chunked_prefill_with_speculation=True,
    )
    request = Request("replay", [1, 2], max_new_tokens=6,
                      output_token_ids=[3, 4], num_replay_tokens=2)
    scheduler.add_request(request)
    first = scheduler.schedule()
    scheduler.advance_after_schedule(first)
    assert request.num_output_placeholders == 0
    terminal = scheduler.schedule()
    scheduler.advance_after_schedule(terminal)
    assert request.num_output_placeholders == 1
    assert scheduler.update_from_output(first, {}) == []
    assert request.num_output_placeholders == 1
    assert request.output_token_ids == [3, 4]
    emitted = scheduler.update_from_output(terminal, {"replay": [5]})
    assert [output.new_token_id for output in emitted] == [5]
    assert request.num_output_placeholders == 0
    assert request.output_token_ids == [3, 4, 5]


def _scheduled_tuple(item):
    return item.request.request_id, item.num_computed_tokens, item.num_new_tokens


def _drain_prefills(scheduler):
    waves = []
    first_waiting = []
    while scheduler.has_work():
        output = scheduler.schedule()
        assert output.scheduled_requests
        if not waves:
            first_waiting = [request.request_id for request in scheduler.waiting]
        waves.append([_scheduled_tuple(item) for item in output.scheduled_requests])
        sampled = {
            item.request.request_id: [7]
            for item in output.scheduled_requests
            if item.num_computed_tokens + item.num_new_tokens >= item.request.num_prompt_tokens
        }
        scheduler.update_from_output(output, sampled)
    return waves, first_waiting


def _assert_prefill_rejected(prompt_len, match, *, budget=512, **config):
    scheduler = _prefill_scheduler(
        max_num_scheduled_tokens=budget,
        max_prefill_tokens_per_request=128,
        max_seq_len=512,
        **config,
    )
    with pytest.raises(ValueError, match=match):
        scheduler.add_request(Request("too-long", list(range(prompt_len)), max_new_tokens=1))


def _scheduled_prefill_chunks(
    prompt_len: int,
    *,
    max_scheduled_tokens: int = 512,
    threshold: int = 2048,
    model_limit: int | None = 128,
    num_speculative_tokens: int = 1,
) -> list[tuple[int, int]]:
    max_seq_len = max(512, prompt_len + 1)
    scheduler = _prefill_scheduler(
        num_blocks=(max_seq_len + 127) // 128,
        max_num_scheduled_tokens=max_scheduled_tokens,
        long_prefill_token_threshold=threshold,
        max_prefill_tokens_per_request=model_limit,
        max_seq_len=max_seq_len,
        num_speculative_tokens=num_speculative_tokens,
        supports_chunked_prefill_with_speculation=True,
    )
    request = Request("chunked", list(range(prompt_len)), max_new_tokens=1, temperature=0.0)
    scheduler.add_request(request)
    waves, _ = _drain_prefills(scheduler)
    assert all(len(wave) == 1 for wave in waves)
    return [(wave[0][1], wave[0][2]) for wave in waves]


_DYNAMIC_PREFILL_OPTIONS = {"max_scheduled_tokens": 8192, "threshold": 8192, "model_limit": 8192}
_DYNAMIC_AR_PREFILL_OPTIONS = _DYNAMIC_PREFILL_OPTIONS | {"num_speculative_tokens": 0}


@pytest.mark.parametrize(
    ("prompt_len", "options", "expected"),
    [
        (127, {}, [(0, 127)]),
        (128, {}, [(0, 128)]),
        (129, {}, [(0, 128), (128, 1)]),
        (257, {}, [(0, 128), (128, 128), (256, 1)]),
        (129, {"threshold": 64}, [(0, 64), (64, 64), (128, 1)]),
        (129, {"model_limit": None, "num_speculative_tokens": 0}, [(0, 129)]),
        (257, _DYNAMIC_AR_PREFILL_OPTIONS, [(0, 257)]),
        (
            2177,
            _DYNAMIC_AR_PREFILL_OPTIONS | {"threshold": 1024},
            [(0, 1024), (1024, 1024), (2048, 129)],
        ),
        (
            8192,
            _DYNAMIC_AR_PREFILL_OPTIONS | {"threshold": 4096},
            [(0, 4096), (4096, 4096)],
        ),
        (
            8192,
            _DYNAMIC_AR_PREFILL_OPTIONS | {"max_scheduled_tokens": 4096},
            [(0, 4096), (4096, 4096)],
        ),
        (8192, _DYNAMIC_AR_PREFILL_OPTIONS, [(0, 8192)]),
        (8191, _DYNAMIC_PREFILL_OPTIONS, [(0, 8191)]),
        (8192, _DYNAMIC_PREFILL_OPTIONS, [(0, 8192)]),
        (8193, _DYNAMIC_PREFILL_OPTIONS, [(0, 8192), (8192, 1)]),
    ],
)
def test_scheduler_prefill_chunking_modes(prompt_len, options, expected):
    assert _scheduled_prefill_chunks(prompt_len, **options) == expected


@pytest.mark.parametrize(("budget", "prompt_len", "expected_limit"), [(512, 129, 128), (64, 80, 64)])
def test_scheduler_rejects_no_chunk_prefill_over_effective_limit(budget, prompt_len, expected_limit):
    _assert_prefill_rejected(
        prompt_len,
        f"single-dispatch prefill limit {expected_limit}",
        budget=budget,
        enable_chunk_prefill=False,
    )


def test_scheduler_rejects_multi_chunk_prefill_when_speculation_is_unsupported():
    _assert_prefill_rejected(
        129,
        "not supported with speculative decoding",
        num_speculative_tokens=1,
        supports_chunked_prefill_with_speculation=False,
    )


def test_single_dispatch_limit_counts_only_uncached_prompt_suffix():
    scheduler = _prefill_scheduler(
        num_blocks=8,
        block_size=2,
        prefix_cache=True,
        max_num_scheduled_tokens=4,
        max_prefill_tokens_per_request=4,
        max_seq_len=8,
        enable_chunk_prefill=False,
    )
    manager = scheduler.kv_cache_manager
    cached_block = manager.allocate_blocks(1)[0]
    manager.cache_block(cached_block, manager.compute_block_hashes([1, 2])[0])
    manager.release(cached_block)

    accepted = Request("accepted", [1, 2, 3, 4, 5, 6], max_new_tokens=1)
    scheduler.add_request(accepted)
    accepted_output = scheduler.schedule()

    assert [_scheduled_tuple(item) for item in accepted_output.scheduled_requests] == [
        ("accepted", 2, 4)
    ]
    scheduler.abort_request(accepted.request_id)

    rejected = Request("rejected", [1, 2, 3, 4, 5, 6, 7], max_new_tokens=1)
    scheduler.add_request(rejected)
    rejected_output = scheduler.schedule()

    assert rejected_output.is_empty
    assert "uncached prompt length 5" in rejected_output.rejected_requests[rejected.request_id]
    assert rejected.request_id not in scheduler.requests
    assert cached_block.ref_cnt == 0


@pytest.mark.parametrize(
    ("config_overrides", "expected_waves", "expected_first_waiting"),
    [
        pytest.param(
            {"num_speculative_tokens": 1, "supports_chunked_prefill_with_speculation": False},
            [[("first", 0, 80)], [("second", 0, 80)]],
            ["second"],
            id="speculation-requires-single-dispatch",
        ),
        pytest.param(
            {"enable_chunk_prefill": False, "long_prefill_token_threshold": 32},
            [[("first", 0, 80)], [("second", 0, 80)]],
            ["second"],
            id="chunk-prefill-disabled",
        ),
        pytest.param(
            {},
            [[("first", 0, 80), ("second", 0, 48)], [("second", 48, 32)]],
            [],
            id="chunk-prefill-enabled",
        ),
    ],
)
def test_scheduler_residual_budget_respects_single_dispatch_mode(
    config_overrides, expected_waves, expected_first_waiting
):
    scheduler = _prefill_scheduler(
        max_num_scheduled_tokens=128,
        max_prefill_tokens_per_request=128,
        max_seq_len=256,
        **config_overrides,
    )
    for request_id in ("first", "second"):
        scheduler.add_request(Request(request_id, list(range(80)), max_new_tokens=1, temperature=0.0))
    waves, first_waiting = _drain_prefills(scheduler)
    assert first_waiting == expected_first_waiting
    assert waves == expected_waves


def test_scheduler_releases_prefix_hit_when_no_chunk_prefill_is_deferred():
    scheduler = _prefill_scheduler(
        num_blocks=16,
        block_size=2,
        prefix_cache=True,
        max_num_scheduled_tokens=4,
        max_prefill_tokens_per_request=4,
        max_seq_len=8,
        enable_chunk_prefill=False,
    )
    manager = scheduler.kv_cache_manager
    cached_prompt = [1, 2, 3, 4]
    cached_block = manager.allocate_blocks(1)[0]
    manager.cache_block(cached_block, manager.compute_block_hashes(cached_prompt)[0])
    manager.release(cached_block)
    initial_free_blocks = manager.num_free_blocks

    first = Request("first", [9, 8, 7], max_new_tokens=1)
    deferred = Request("deferred", cached_prompt, max_new_tokens=1)
    scheduler.add_request(first)
    scheduler.add_request(deferred)

    first_output = scheduler.schedule()

    assert [_scheduled_tuple(item) for item in first_output.scheduled_requests] == [("first", 0, 3)]
    assert cached_block.ref_cnt == 0
    assert deferred.cached_block_ids == []
    assert deferred.num_computed_tokens == 0
    assert deferred.num_blocks_cached == 0

    scheduler.update_from_output(first_output, {"first": [7]})
    deferred_output = scheduler.schedule()

    assert [_scheduled_tuple(item) for item in deferred_output.scheduled_requests] == [("deferred", 2, 2)]

    scheduler.update_from_output(deferred_output, {"deferred": [7]})

    assert cached_block.ref_cnt == 0
    assert manager.num_free_blocks == initial_free_blocks


def test_async_reconciliation_matches_sync_end_state():
    """Driving N decode steps through the async path (schedule -> advance ->
    update_from_output) yields the same request state as the sync path."""

    def run(async_mode: bool):
        manager = KvCacheManager(num_blocks=16, block_size=2, enable_prefix_cache=False)
        scheduler = Scheduler(
            SchedulerConfig(enable_prefix_cache=False, async_scheduling=async_mode),
            manager,
        )
        request = _running_decode_request()
        scheduler.running.append(request)
        scheduler.requests[request.request_id] = request

        collected = []
        for step_token in (10, 11, 12):
            out = scheduler.schedule()
            if not out.scheduled_requests:
                break
            if async_mode:
                scheduler.advance_after_schedule(out)
            outs = scheduler.update_from_output(out, {request.request_id: [step_token]})
            collected.extend(o.new_token_id for o in outs if o.new_token_id is not None)
        return request.output_token_ids, request.num_computed_tokens, collected

    sync_out, sync_comp, sync_tokens = run(async_mode=False)
    async_out, async_comp, async_tokens = run(async_mode=True)

    assert async_out == sync_out == [99, 10, 11, 12]
    assert async_comp == sync_comp
    assert async_tokens == sync_tokens == [10, 11, 12]


def _mtp_scheduler(async_mode: bool, *, num_speculative_tokens: int = 1):
    """Scheduler configured like an MTP (speculative) decoder."""
    manager = KvCacheManager(num_blocks=32, block_size=2, enable_prefix_cache=False)
    return Scheduler(
        SchedulerConfig(
            enable_prefix_cache=False,
            async_scheduling=async_mode,
            num_speculative_tokens=num_speculative_tokens,
        ),
        manager,
    )


def test_async_max_tokens_counts_inflight_output_before_scheduling():
    scheduler = _prefill_scheduler(async_scheduling=True)
    request = _running_decode_request()
    request.max_new_tokens = 2
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    final_decode = scheduler.schedule()
    assert len(final_decode.scheduled_requests) == 1
    scheduler.advance_after_schedule(final_decode)
    assert len(request.output_token_ids) == 1
    assert request.num_output_placeholders == 1

    # The in-flight decode will produce the second and final output token.
    # Do not dispatch another decode while waiting for that result.
    assert scheduler.schedule().is_empty

    scheduler.update_from_output(final_decode, {request.request_id: 100})
    assert request.output_token_ids == [99, 100]
    assert request.status is RequestStatus.FINISHED_LENGTH


def _mtp_request():
    """A greedy (temperature 0) decode-ready request — MTP only runs greedy."""
    request = _running_decode_request()
    request.temperature = 0.0
    return request


def test_async_mtp_reserves_max_tokens_per_step():
    """A speculative step can emit 1+num_speculative_tokens, so the optimistic
    advance must reserve that upper bound (block allocation already did)."""
    scheduler = _mtp_scheduler(async_mode=True, num_speculative_tokens=1)
    request = _mtp_request()
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    out = scheduler.schedule()
    assert out.scheduled_requests
    scheduler.advance_after_schedule(out)

    # Upper bound reserved: 1 base + 1 speculative.
    assert request.num_output_placeholders == 2
    # computed advanced by num_new_tokens (1) + the extra speculative slot (1).
    assert request.num_computed_tokens == 4


def test_async_mtp_max_tokens_keeps_lookahead_when_drafts_may_reject():
    scheduler = _mtp_scheduler(async_mode=True, num_speculative_tokens=3)
    request = _mtp_request()
    request.max_new_tokens = 5
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    first = scheduler.schedule()
    scheduler.advance_after_schedule(first)
    assert request.num_output_placeholders == 4

    # Only the base token is guaranteed. Keep the pipeline full because all
    # three speculative tokens may be rejected, leaving three tokens to go.
    lookahead = scheduler.schedule()
    assert len(lookahead.scheduled_requests) == 1


def test_async_mtp_max_tokens_discards_accepted_lookahead_after_finish():
    scheduler = _mtp_scheduler(async_mode=True, num_speculative_tokens=3)
    request = _mtp_request()
    request.max_new_tokens = 5
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    first = scheduler.schedule()
    scheduler.advance_after_schedule(first)
    lookahead = scheduler.schedule()
    assert len(lookahead.scheduled_requests) == 1
    scheduler.advance_after_schedule(lookahead)

    # All three drafts are accepted, so the first step reaches max_new_tokens.
    scheduler.update_from_output(first, {request.request_id: [10, 11, 12, 13]})
    assert request.output_token_ids == [99, 10, 11, 12, 13]
    assert request.status is RequestStatus.FINISHED_LENGTH

    # The throughput-oriented lookahead was already dispatched. Its output is
    # stale and must not be delivered after the request has finished.
    outputs = scheduler.update_from_output(lookahead, {request.request_id: [14]})
    assert outputs == []
    assert request.output_token_ids == [99, 10, 11, 12, 13]


def test_async_mtp_matches_sync_when_all_tokens_accepted():
    """Both MTP tokens accepted: async end-state must equal the sync path."""

    def run(async_mode: bool):
        scheduler = _mtp_scheduler(async_mode)
        request = _mtp_request()
        scheduler.running.append(request)
        scheduler.requests[request.request_id] = request
        collected = []
        for pair in ([10, 11], [12, 13]):
            out = scheduler.schedule()
            if not out.scheduled_requests:
                break
            if async_mode:
                scheduler.advance_after_schedule(out)
            outs = scheduler.update_from_output(out, {request.request_id: pair})
            collected.extend(o.new_token_id for o in outs if o.new_token_id is not None)
        return request.output_token_ids, request.num_computed_tokens, collected, request

    sync_out, sync_comp, sync_tok, _ = run(False)
    async_out, async_comp, async_tok, async_req = run(True)

    assert async_out == sync_out == [99, 10, 11, 12, 13]
    assert async_comp == sync_comp
    assert async_tok == sync_tok
    assert async_req.num_output_placeholders == 0  # fully released


def test_async_mtp_subtracts_shortfall_on_rejection():
    """When the speculative token is REJECTED (only 1 token returned), the
    optimistically-advanced position must be given back so async == sync."""

    def run(async_mode: bool):
        scheduler = _mtp_scheduler(async_mode)
        request = _mtp_request()
        scheduler.running.append(request)
        scheduler.requests[request.request_id] = request
        for tok in ([10], [11]):  # 1 token per step = draft rejected
            out = scheduler.schedule()
            if not out.scheduled_requests:
                break
            if async_mode:
                scheduler.advance_after_schedule(out)
            scheduler.update_from_output(out, {request.request_id: tok})
        return request.output_token_ids, request.num_computed_tokens, request

    sync_out, sync_comp, _ = run(False)
    async_out, async_comp, async_req = run(True)

    assert async_out == sync_out == [99, 10, 11]
    # The rejected speculative slot was reclaimed — no permanent desync.
    assert async_comp == sync_comp
    assert async_req.num_output_placeholders == 0


def test_async_completing_prefill_keeps_its_computed_tokens():
    """A prefill chunk's own KV work must never be reverted by the shortfall.

    Regression: the shortfall reclaimed `reserved - retained`, which for a
    completing prefill chunk that returned no token clawed back the chunk's own
    num_new_tokens. The chunk was then re-scheduled and prefilled twice, and the
    model sampled the same token twice (seen on device as duplicated tokens with
    chunked prefill).
    """
    for returned_tokens in ([], [100]):
        manager = KvCacheManager(num_blocks=64, block_size=2, enable_prefix_cache=False)
        scheduler = Scheduler(
            SchedulerConfig(
                enable_prefix_cache=False,
                async_scheduling=True,
                long_prefill_token_threshold=2,
                enable_chunk_prefill=True,
            ),
            manager,
        )
        # 4 of 5 prompt tokens already computed: this chunk completes the prompt.
        request = Request(
            request_id="r",
            prompt_token_ids=[1, 2, 3, 4, 5],
            max_new_tokens=4,
            num_computed_tokens=4,
            temperature=0.0,
            status=RequestStatus.RUNNING,
        )
        scheduler.running.append(request)
        scheduler.requests[request.request_id] = request

        out = scheduler.schedule()
        assert out.scheduled_requests and out.scheduled_requests[0].is_prefill
        scheduler.advance_after_schedule(out)
        assert request.num_computed_tokens == 5  # prompt fully computed

        payload = {request.request_id: returned_tokens} if returned_tokens else {}
        scheduler.update_from_output(out, payload)

        # The chunk's KV work is retained either way — never reverted to 4.
        assert request.num_computed_tokens == 5, (
            f"completing prefill reverted its own computed tokens (returned_tokens={returned_tokens})"
        )
        assert request.num_output_placeholders == 0
        # And it is NOT re-scheduled as prefill again.
        again = scheduler.schedule()
        if again.scheduled_requests:
            assert not again.scheduled_requests[0].is_prefill


def test_async_terminal_prefill_blocks_first_decode_until_confirmed():
    manager = KvCacheManager(num_blocks=16, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(
        SchedulerConfig(
            enable_prefix_cache=False,
            async_scheduling=True,
            num_speculative_tokens=1,
        ),
        manager,
    )
    request = Request(
        request_id="r",
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
    )
    scheduler.add_request(request)

    terminal_prefill = scheduler.schedule()
    assert terminal_prefill.scheduled_requests[0].is_prefill
    scheduler.advance_after_schedule(terminal_prefill)

    assert request.terminal_prefill_in_flight
    assert scheduler.schedule().is_empty

    scheduler.update_from_output(terminal_prefill, {request.request_id: [10]})

    assert not request.terminal_prefill_in_flight
    first_decode = scheduler.schedule()
    assert len(first_decode.scheduled_requests) == 1
    assert not first_decode.scheduled_requests[0].is_prefill


def test_async_terminal_prefill_barrier_does_not_block_ready_requests():
    manager = KvCacheManager(num_blocks=16, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(
        SchedulerConfig(
            enable_prefix_cache=False,
            async_scheduling=True,
            num_speculative_tokens=1,
        ),
        manager,
    )
    pending = _running_decode_request(req_id="pending")
    pending.terminal_prefill_in_flight = True
    ready = _running_decode_request(req_id="ready")
    scheduler.running.extend((pending, ready))
    scheduler.requests.update({request.request_id: request for request in scheduler.running})

    output = scheduler.schedule()

    assert [scheduled.request.request_id for scheduled in output.scheduled_requests] == ["ready"]


def test_async_mtp_shortfall_on_eos_mid_pair():
    """EOS in the first of two returned tokens: the second is dropped (as in the
    sync path) and its optimistic position reclaimed."""
    scheduler = _mtp_scheduler(async_mode=True)
    request = _mtp_request()
    request.eos_token_id = 7
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    out = scheduler.schedule()
    scheduler.advance_after_schedule(out)
    assert request.num_output_placeholders == 2

    # Worker returns [EOS, extra]: only EOS is retained.
    scheduler.update_from_output(out, {request.request_id: [7, 8]})

    assert request.output_token_ids == [99, 7]  # 8 dropped after EOS
    assert request.status is RequestStatus.FINISHED_EOS
    assert request.num_output_placeholders == 0


def test_async_discards_stale_result_for_preempted_request():
    """A request preempted while its step is in flight must NOT have that step's
    result applied: preemption reset its computed/placeholder state, so appending
    the stale token would corrupt bookkeeping and emit a spurious output."""
    manager = KvCacheManager(num_blocks=8, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=False, async_scheduling=True), manager)
    request = _running_decode_request()
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request

    out = scheduler.schedule()
    scheduler.advance_after_schedule(out)  # step N in flight

    # Preemption (as _preempt_lowest_priority does) resets state and marks the
    # request PREEMPTED before step N's result returns.
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0
    request.num_output_placeholders = 0

    outputs = scheduler.update_from_output(out, {request.request_id: [42]})

    # Stale token discarded: no output emitted, state untouched by reconcile.
    assert outputs == []
    assert request.output_token_ids == [99]  # unchanged (42 not appended)
    assert request.num_computed_tokens == 0  # reset preserved
    assert request.num_output_placeholders == 0


def test_async_defers_prefix_cache_publish_until_confirmed():
    """Prefix-cache blocks must be published only after the worker confirms the
    step, not optimistically at dispatch — otherwise a failed step leaves hashes
    for uncomputed KV that a later same-prompt request could hit."""
    manager = KvCacheManager(num_blocks=16, block_size=2, enable_prefix_cache=True)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=True, async_scheduling=True), manager)
    # Fresh prompt long enough to complete >=1 cache block on prefill.
    prompt = [5, 6, 7, 8]
    request = Request(
        request_id="p",
        prompt_token_ids=prompt,
        max_new_tokens=4,
        status=RequestStatus.WAITING,
    )
    scheduler.add_request(request)

    out = scheduler.schedule()
    assert out.scheduled_requests and out.scheduled_requests[0].is_prefill
    scheduler.advance_after_schedule(out)

    # advance_after_schedule advanced computed tokens but must NOT have published
    # any prefix-cache blocks yet.
    assert scheduler.kv_cache_manager.get_computed_blocks(prompt) == []
    assert request.num_blocks_cached == 0

    # After the worker confirms, blocks are published.
    scheduler.update_from_output(out, {request.request_id: [42]})
    assert request.num_blocks_cached >= 1


@pytest.mark.parametrize("victim_first", [True, False])
def test_decode_preemption_refunds_only_a_scheduled_slot(victim_first):
    scheduler = _grouped_scheduler(
        block_size=2, num_blocks=4, max_blocks_per_seq=4, max_decode_requests_per_partition=2,
    )
    cache = scheduler.kv_cache_manager
    # Only "old" needs a new page. Rotation can put the youngest victim before it.
    for arrival, rid in enumerate(("old", "next", "last", "young")):
        prompt = [1, 2] if rid == "old" else [1]
        req = Request(rid, prompt, max_new_tokens=4, arrival_time=arrival,
                      status=RequestStatus.RUNNING, num_computed_tokens=len(prompt), output_token_ids=[3])
        req.cache_partition = 0
        req.allocated_group_block_ids = cache.ensure_group_blocks(rid, len(prompt), partition=0)
        scheduler.requests[rid] = req
        scheduler.running.append(req)
    if victim_first:
        scheduler.running.insert(0, scheduler.running.pop())

    output = scheduler.schedule()
    assert [r.request_id for r in output.preempted_requests] == ["young"]
    assert [s.request.request_id for s in output.scheduled_requests] == ["old", "next"]
    assert output.num_decode_tokens == 2


def test_grouped_cache_preemption_removes_victim_from_running_queue():
    manager = KvCacheManager(block_size=1, enable_prefix_cache=False)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="test",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=1, page_size_bytes=1),
                max_blocks_per_seq=3,
                num_blocks=3,
            ),
        ),
        max_batch_size=2,
    )
    scheduler = Scheduler(
        SchedulerConfig(
            max_num_scheduled_tokens=4,
            enable_prefix_cache=False,
            num_speculative_tokens=1,
        ),
        manager,
    )
    requests = [
        Request(
            request_id=request_id,
            prompt_token_ids=[1],
            max_new_tokens=5,
            arrival_time=arrival_time,
            status=RequestStatus.RUNNING,
            num_computed_tokens=1,
            output_token_ids=[2],
            temperature=0.0,
        )
        for request_id, arrival_time in (("older", 1.0), ("newer", 2.0))
    ]
    for request in requests:
        request.allocated_group_block_ids = manager.ensure_group_blocks(request.request_id, 1)
        request.cache_partition = 0
        scheduler.requests[request.request_id] = request
    scheduler.running = requests

    output = scheduler.schedule()

    assert [request.request_id for request in output.preempted_requests] == ["newer"]
    assert [request.request_id for request in scheduler.running] == ["older"]
    assert [request.request_id for request in scheduler.waiting] == ["newer"]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_preempted_request_replays_emitted_tokens_before_sampling_again(async_scheduling):
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore

    scheduler = _prefill_scheduler(
        num_blocks=8,
        block_size=1,
        max_num_running_reqs=1,
        max_num_scheduled_tokens=2,
        long_prefill_token_threshold=2,
        max_seq_len=16,
        async_scheduling=async_scheduling,
    )
    request = Request(
        "replay", [1, 2], max_new_tokens=3, status=RequestStatus.RUNNING,
        num_computed_tokens=3, output_token_ids=[7, 8],
    )
    scheduler.running = [request]
    scheduler.requests = {request.request_id: request}
    assert scheduler._preempt_lowest_priority(Request("other", [1], 1), set(), {}, SchedulerOutput())

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = {request.request_id}
    first = scheduler.schedule()
    first_cmd = core._build_step_command(first, finished_ids=[request.request_id])
    assert first_cmd.new_requests[0].prompt_token_ids == []
    assert first_cmd.new_requests[0].prompt_length == 4
    assert first_cmd.new_requests[0].initial_output_tokens == 2
    assert first_cmd.prefill_requests[0].chunk_tokens == [1, 2]
    assert request.num_prompt_tokens == 2

    if async_scheduling:
        scheduler.advance_after_schedule(first)
        second = scheduler.schedule()
        scheduler.advance_after_schedule(second)
        assert scheduler.update_from_output(first, {}) == []
        assert request.num_output_placeholders == 1
    else:
        assert scheduler.update_from_output(first, {}) == []
        second = scheduler.schedule()
    second_cmd = core._build_step_command(second, finished_ids=[])
    assert not second_cmd.new_requests
    assert second_cmd.prefill_requests[0].chunk_tokens == [7, 8]
    assert second_cmd.prefill_requests[0].num_computed_tokens == 2

    outputs = scheduler.update_from_output(second, {request.request_id: 9})
    assert [(item.new_token_id, item.finished) for item in outputs] == [(9, True)]
    assert request.output_token_ids == [7, 8, 9]
    assert request.num_output_placeholders == 0


@pytest.mark.parametrize(
    "config_overrides",
    [
        {},
        {"enable_chunk_prefill": False},
        {"num_speculative_tokens": 1, "supports_chunked_prefill_with_speculation": False},
    ],
    ids=["chunked", "single-dispatch", "speculative-single-dispatch"],
)
@pytest.mark.parametrize("committed_count", [2, 3])
def test_preemption_preserves_requests_that_cannot_replay(config_overrides, committed_count):
    scheduler = _prefill_scheduler(
        num_blocks=16, block_size=1, max_num_scheduled_tokens=4,
        max_prefill_tokens_per_request=4, max_seq_len=16, **config_overrides,
    )
    request = Request("replay", [1, 2], max_new_tokens=8, temperature=0.0)
    scheduler.add_request(request)
    for token in range(7, 7 + committed_count):
        step = scheduler.schedule()
        assert step.scheduled_requests
        scheduler.update_from_output(step, {request.request_id: [token]})

    blocks = list(request.allocated_block_ids)
    free_blocks = scheduler.kv_cache_manager.num_free_blocks
    result = scheduler._preempt_lowest_priority(
        Request("other", [3], 1), set(), {}, SchedulerOutput(),
    )

    if not config_overrides or len(request.all_token_ids) <= 4:
        assert result is not None and result["request"] is request
        assert request.status is RequestStatus.PREEMPTED
    else:
        assert result is None
        assert request.status is RequestStatus.RUNNING
        assert request.allocated_block_ids == blocks
        assert scheduler.kv_cache_manager.num_free_blocks == free_blocks


def test_preemption_eligibility_does_not_depend_on_evictable_prefix_cache():
    scheduler = _prefill_scheduler(
        num_blocks=8, block_size=2, prefix_cache=True,
        max_num_scheduled_tokens=4, max_prefill_tokens_per_request=4,
        max_seq_len=16, enable_chunk_prefill=False,
    )
    manager = scheduler.kv_cache_manager
    cached = manager.allocate_blocks(1)[0]
    manager.cache_block(cached, manager.compute_block_hashes([1, 2])[0])
    manager.release(cached)
    request = Request("replay", [1, 2, 3, 4, 5, 6], max_new_tokens=8)
    scheduler.add_request(request)
    step = scheduler.schedule()
    assert step.scheduled_requests[0].num_computed_tokens == 2
    scheduler.update_from_output(step, {request.request_id: [7]})
    blocks = (list(request.cached_block_ids), list(request.allocated_block_ids))

    result = scheduler._preempt_lowest_priority(
        Request("other", [8], 1), set(), {}, SchedulerOutput(),
    )

    assert result is None
    assert request.status is RequestStatus.RUNNING
    assert (request.cached_block_ids, request.allocated_block_ids) == blocks


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "config_overrides",
    [
        {"enable_chunk_prefill": False},
        {"num_speculative_tokens": 1, "supports_chunked_prefill_with_speculation": False},
    ],
    ids=["single-dispatch", "speculative-single-dispatch"],
)
def test_unreplayable_request_waits_for_inflight_then_resolves_stall(config_overrides, async_scheduling):
    scheduler = _prefill_scheduler(
        num_blocks=4 + config_overrides.get("num_speculative_tokens", 0), block_size=1,
        max_num_scheduled_tokens=4, max_prefill_tokens_per_request=4, max_seq_len=16,
        async_scheduling=async_scheduling, **config_overrides,
    )
    request = Request("replay", [1, 2], max_new_tokens=8, temperature=0.0)
    scheduler.add_request(request)
    for token in (7, 8, 9):
        step = scheduler.schedule()
        assert step.scheduled_requests
        if async_scheduling:
            scheduler.advance_after_schedule(step)
        scheduler.update_from_output(step, {request.request_id: [token]})
    assert request.output_token_ids == [7, 8, 9]
    assert scheduler.kv_cache_manager.num_free_blocks == 0
    scheduler.add_request(Request("waiter", [3], max_new_tokens=1))

    request.num_output_placeholders = 1
    pending = scheduler.schedule()
    assert pending.is_empty and not pending.rejected_requests
    assert not pending.preempted_requests
    request.num_output_placeholders = 0
    deferred = scheduler.schedule(allow_reject_stalled=False)
    assert deferred.is_empty and not deferred.rejected_requests

    resolved = scheduler.schedule()
    assert "replay" in resolved.rejected_requests
    assert "single-dispatch" in resolved.rejected_requests["replay"]
    assert request.status is RequestStatus.FINISHED_ABORTED
    assert "replay" not in scheduler.requests
    assert [item.request.request_id for item in resolved.scheduled_requests] == ["waiter"]


def test_constrained_request_is_not_recomputed_without_grammar_replay():
    manager = KvCacheManager(num_blocks=4, block_size=1, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=False), manager)
    protected = Request(
        "protected", [1], max_new_tokens=5, status=RequestStatus.RUNNING,
        constraint_spec=ConstraintSpec(
            provider_id="xgrammar", format_id="deepseek_v4",
            tools=({"type": "function", "function": {"name": "shell"}},),
            tool_choice="required", reasoning=False,
        ),
    )
    unprotected = Request("plain", [2], max_new_tokens=5, status=RequestStatus.RUNNING)
    exclude = Request("new", [3], max_new_tokens=5)
    scheduler.running = [protected]
    assert scheduler._preempt_lowest_priority(exclude, set(), {}, SchedulerOutput()) is None
    assert protected.status is RequestStatus.RUNNING

    scheduler.running.append(unprotected)
    result = scheduler._preempt_lowest_priority(exclude, set(), {}, SchedulerOutput())
    assert result is not None and result["request"] is unprotected
    assert protected.status is RequestStatus.RUNNING


def test_constrained_request_waits_for_inflight_work_then_rejects_if_no_progress():
    manager = KvCacheManager(num_blocks=1, block_size=1, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=False), manager)
    protected = Request(
        "protected", [1], max_new_tokens=4,
        constraint_spec=ConstraintSpec(
            provider_id="xgrammar", format_id="deepseek_v4",
            tools=({"type": "function", "function": {"name": "shell"}},),
            tool_choice="required", reasoning=False,
        ),
    )
    scheduler.add_request(protected)
    first = scheduler.schedule()
    scheduler.update_from_output(first, {"protected": [9]})
    waiter = Request("waiter", [2], max_new_tokens=1)
    scheduler.add_request(waiter)

    protected.num_output_placeholders = 1
    blocked = scheduler.schedule()
    assert blocked.is_empty
    assert not blocked.preempted_requests
    assert not blocked.rejected_requests
    assert protected.status is RequestStatus.RUNNING
    assert [request.request_id for request in scheduler.waiting] == ["waiter"]

    protected.num_output_placeholders = 0
    in_flight = scheduler.schedule(allow_reject_stalled=False)
    assert in_flight.is_empty
    assert not in_flight.rejected_requests
    assert protected.status is RequestStatus.RUNNING

    admitted = scheduler.schedule()
    assert "cannot allocate KV blocks" in admitted.rejected_requests["protected"]
    assert protected.status is RequestStatus.FINISHED_ABORTED
    assert "protected" not in scheduler.requests
    assert [item.request.request_id for item in admitted.scheduled_requests] == ["waiter"]


def test_grouped_cache_capacity_scales_from_device_reported_primary_pool():
    manager = KvCacheManager(block_size=1, enable_prefix_cache=False)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="primary",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=1, page_size_bytes=4),
                max_blocks_per_seq=3,
            ),
            KVCacheGroupSpec(
                name="compressed",
                layer_indices=(1,),
                spec=KVCacheSpec(block_size=1, page_size_bytes=2),
                max_blocks_per_seq=2,
            ),
        ),
        max_batch_size=8,
        primary_num_blocks=6,
    )

    assert manager.group_num_blocks("primary") == 6
    assert manager.group_num_blocks("compressed") == 4


def test_eagle_group_reuses_every_page_with_a_known_boundary_token():
    manager = KvCacheManager(block_size=2, enable_prefix_cache=True)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="eagle",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=2, page_size_bytes=1),
                max_blocks_per_seq=4,
                num_blocks=4,
                is_eagle_group=True,
            ),
        ),
        max_batch_size=1,
    )
    prompt = [1, 2, 3, 4, 5]
    hashes = manager.compute_group_block_hashes(prompt)
    manager.ensure_group_blocks("warm", len(prompt), partition=0)
    published = manager.cache_group_blocks("warm", hashes, len(prompt), {})
    manager.release_all_group_requests("warm")

    blocks, hit_tokens, partition = manager.acquire_group_prefix_blocks(
        "hit",
        hashes,
        max_cache_hit_tokens=len(prompt) - 1,
    )

    assert published == {"eagle": 2}
    assert hit_tokens == 4
    assert partition == 0
    assert len(blocks["eagle"]) == 2


def test_grouped_prefix_hit_falls_back_to_an_idle_partition_when_suffix_does_not_fit():
    manager = KvCacheManager(block_size=2, enable_prefix_cache=True)
    manager.init_groups(
        (
            KVCacheGroupSpec(
                name="test",
                layer_indices=(0,),
                spec=KVCacheSpec(block_size=2, page_size_bytes=1),
                max_blocks_per_seq=2,
                num_blocks=2,
                num_partitions=2,
            ),
        ),
        max_batch_size=2,
    )
    prompt = [1, 2, 3, 4]
    hashes = manager.compute_group_block_hashes(prompt)
    manager.ensure_group_blocks("warm", 2, partition=0)
    manager.cache_group_blocks("warm", hashes, 2, {})
    manager.release_all_group_requests("warm")
    manager.ensure_group_blocks("partition-0-blocker", 2, partition=0)
    _, probe_hit_tokens, probe_partition = manager.acquire_group_prefix_blocks(
        "probe",
        hashes,
        max_cache_hit_tokens=len(prompt) - 1,
    )
    assert probe_hit_tokens == 2
    assert probe_partition == 0
    manager.release_all_group_requests("probe")

    scheduler = Scheduler(
        SchedulerConfig(
            max_num_scheduled_tokens=4,
            max_seq_len=16,
            enable_prefix_cache=True,
        ),
        manager,
    )
    request = Request(
        request_id="fallback",
        prompt_token_ids=prompt,
        max_new_tokens=1,
    )
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert len(output.scheduled_requests) == 1
    assert output.scheduled_requests[0].num_computed_tokens == 0
    assert output.scheduled_requests[0].num_new_tokens == len(prompt)
    assert request.cache_partition == 1
    assert output.prefix_cache_hits == 0


@pytest.mark.parametrize("busy, spare", [(False, True), (True, True), (True, False)])
def test_pd_prefill_uses_idle_partition_when_short_prefix_partition_is_busy(busy, spare):
    from pypto_serving.pd.scheduler import PrefillScheduler

    cache = KvCacheManager(block_size=2, enable_prefix_cache=True)
    cache.init_groups((KVCacheGroupSpec(
        name="kv", layer_indices=(0,), spec=KVCacheSpec(block_size=2, page_size_bytes=1),
        max_blocks_per_seq=8, num_blocks=12, num_partitions=2,
    ),), max_batch_size=2)
    prompt = [1, 2, 3, 4, 5, 6]
    hashes = cache.compute_group_block_hashes(prompt)
    cache.ensure_group_blocks("warm", 2, partition=0)
    cache.cache_group_blocks("warm", hashes, 2, {})
    cache.release_all_group_requests("warm")
    scheduler = PrefillScheduler(config=SchedulerConfig(
        max_num_scheduled_tokens=8, max_prefill_tokens_per_request=4, async_scheduling=True,
        max_seq_len=16, enable_prefix_cache=True,
    ), kv_cache_manager=cache)
    if busy:
        continuing = Request("continuing", list(range(10, 22)), max_new_tokens=1)
        scheduler.add_request(continuing)
        first = scheduler.schedule()
        assert first.scheduled_requests[0].cache_partition == 0
        scheduler.advance_after_schedule(first)
    if not spare:
        cache.ensure_group_blocks("held-1", 16, partition=1)
        cache.ensure_group_blocks("held-2", 8, partition=1)
    scheduler.add_request(Request("replay", prompt, max_new_tokens=1))
    output = scheduler.schedule()
    scheduled = [item for item in output.scheduled_requests if item.request.request_id == "replay"]
    if spare:
        replay, = scheduled
        assert (replay.cache_partition, replay.num_computed_tokens) == ((1, 0) if busy else (0, 2))
    else:
        assert not scheduled and cache.group_request_partition("replay") is None
        scheduler.advance_after_schedule(output)
        scheduler.prepare_after_dispatch()
        assert not scheduled and not scheduler.waiting
        assert scheduler.num_waiting_reqs == 1
        assert cache.group_request_partition("replay") == 0
    assert output.prefix_cache_hits == (0 if busy else 2)
    assert cache.select_group_prefix_blocks(hashes, max_cache_hit_tokens=4, partition=0)[1] == 2


def test_grouped_prefix_metrics_count_reused_tokens():
    manager = KvCacheManager(block_size=2, enable_prefix_cache=True)
    manager.init_groups((KVCacheGroupSpec(
        name="primary", layer_indices=(0,),
        spec=KVCacheSpec(block_size=2, page_size_bytes=1),
        max_blocks_per_seq=4, num_blocks=8,
    ),), max_batch_size=1)
    prompt = [1, 2, 3, 4, 5]
    hashes = manager.compute_group_block_hashes(prompt)
    manager.ensure_group_blocks("warm", len(prompt), partition=0)
    manager.cache_group_blocks("warm", hashes, len(prompt), {})
    manager.release_all_group_requests("warm")
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=True), manager)
    scheduler.add_request(Request("hit", prompt, max_new_tokens=2))
    output = scheduler.schedule()
    assert output.prefix_cache_queries == 4
    assert output.prefix_cache_hits == 4
    assert output.prefix_cache_query_tokens == 5


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_scheduler_stops_on_secondary_model_eos(ignore_eos):
    manager = KvCacheManager(num_blocks=4, block_size=2, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(enable_prefix_cache=False), manager)
    request = Request(request_id="multi-eos", prompt_token_ids=[1], max_new_tokens=4,
                      eos_token_id=7, eos_token_ids=(7, 9), num_computed_tokens=1,
                      status=RequestStatus.RUNNING, ignore_eos=ignore_eos)
    scheduler.running.append(request)
    scheduler.requests[request.request_id] = request
    scheduled = SchedulerOutput(
        scheduled_requests=[ScheduledRequest(request=request, num_new_tokens=1, is_prefill=False)]
    )
    outputs = scheduler.update_from_output(scheduled, {request.request_id: 9})
    assert request.status is (RequestStatus.RUNNING if ignore_eos else RequestStatus.FINISHED_EOS)
    assert outputs[0].finished is (not ignore_eos)
