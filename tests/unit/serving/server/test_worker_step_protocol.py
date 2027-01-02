# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import logging
import signal
import threading
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.serving.engine.async_engine import (
    ReplicaEngineCore,
)
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestStatus,
    ScheduledRequest,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
)
from pypto_serving.serving.server import serving_worker
from pypto_serving.serving.server.ipc import (
    WORKER_INIT_FAILED,
    ControlCommand,
    DecodeRequest,
    NewRequestData,
    PrefillRequest,
    ReleaseResult,
    StepCommand,
    StepResult,
    ShutdownCommand,
    decode_command,
    decode_control_result,
    decode_result,
    encode_command,
)
from pypto_serving.config.types import DecodeResult, StaleDecodeMetadata
from pypto_serving.serving.server.serving_worker import WorkerProcess

from ..device_sampling_fakes import _FixedSampler, _ImmediateEosExecutor, _model


def test_step_command_preserves_grouped_cache_metadata_on_preempted_restart():
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = {"req"}
    request = Request(
        request_id="req",
        prompt_token_ids=[1, 2],
        max_new_tokens=4,
        output_token_ids=[7, 8],
        num_replay_tokens=2,
        status=RequestStatus.RUNNING,
    )
    scheduled = ScheduledRequest(
        request=request,
        num_new_tokens=2,
        is_prefill=True,
        block_ids_by_group={"ori": [3, 4], "state": [5]},
        cache_partition=2,
        read_block_ids_by_group={"state": {1023: 19, 1024: 7}},
    )
    output = SchedulerOutput(scheduled_requests=[scheduled])

    command = core._build_step_command(output, finished_ids=["req"])
    decoded = decode_command(encode_command(command))

    assert [item.request_id for item in decoded.new_requests] == ["req"]
    assert decoded.finished_request_ids == ["req"]
    assert decoded.new_requests[0].prompt_token_ids == []
    assert decoded.new_requests[0].prompt_length == 4
    assert decoded.new_requests[0].initial_output_tokens == 2
    assert decoded.prefill_requests[0].block_ids_by_group == {
        "ori": [3, 4],
        "state": [5],
    }
    assert decoded.prefill_requests[0].cache_partition == 2
    assert decoded.prefill_requests[0].read_block_ids_by_group == {"state": {1023: 19, 1024: 7}}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_worker_replays_committed_context_without_resampling_intermediate_chunks(async_scheduling):
    manager = KvCacheManager(num_blocks=8, block_size=1, enable_prefix_cache=False)
    scheduler = Scheduler(SchedulerConfig(
        enable_prefix_cache=False, max_num_running_reqs=1,
        max_num_scheduled_tokens=2, max_prefill_tokens_per_request=2,
        long_prefill_token_threshold=2, max_seq_len=16,
        async_scheduling=async_scheduling,
    ), manager)
    released = []

    class ReplayExecutor(_ImmediateEosExecutor):
        def release_finished_requests(self, request_ids):
            released.extend(request_ids)

    model = _model(max_batch_size=1, page_size=1, eos_token_id=0)
    executor = ReplayExecutor(manager)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.output_queue = Queue()
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor
    worker.sampler = _FixedSampler(token_id=7)
    worker.model_record = SimpleNamespace(config=model.config, runtime_model=model)
    worker._req_cache = {}
    worker._last_tokens = {}
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = set()
    request = Request("replay", [1, 2], max_new_tokens=3, min_tokens=2, eos_token_id=0)
    scheduler.add_request(request)

    initial = scheduler.schedule()
    initial_cmd = core._build_step_command(initial, finished_ids=[])
    if async_scheduling:
        scheduler.advance_after_schedule(initial)
    initial_result = worker._run_step_command(decode_command(encode_command(initial_cmd)), None)
    assert initial_result.error is None
    scheduler.update_from_output(initial, initial_result.new_tokens)
    assert request.output_token_ids == [7]

    if async_scheduling:
        stale = scheduler.schedule()
        stale_cmd = core._build_step_command(stale, finished_ids=[])
        scheduler.advance_after_schedule(stale)
        worker.sampler.token_id = 8
        stale_result = worker._run_step_command(stale_cmd, None)
        assert stale_result.error is None and stale_result.new_tokens == {"replay": [8]}
        assert worker._stop_token_mask("replay") is None
    victim = scheduler._preempt_lowest_priority(Request("other", [3], 1), set(), {}, SchedulerOutput())
    assert victim is not None and victim["request"] is request
    if async_scheduling:
        assert scheduler.update_from_output(stale, stale_result.new_tokens) == []
    assert request.output_token_ids == [7]

    first = scheduler.schedule()
    first_cmd = core._build_step_command(first, finished_ids=["replay"])
    if async_scheduling:
        scheduler.advance_after_schedule(first)
        terminal = scheduler.schedule()
        scheduler.advance_after_schedule(terminal)
    first_result = worker._run_step_command(decode_command(encode_command(first_cmd)), None)
    assert first_result.error is None and first_result.new_tokens == {}
    assert released == ["replay"]
    assert worker._req_cache["replay"].prompt_token_ids == []
    assert worker._req_cache["replay"].prompt_length == 3
    assert worker._accepted_output_lengths["replay"] == 1
    assert worker._last_tokens == {}
    assert worker._sampling_params("replay").forbidden_token_ids == (0,)
    assert worker.sampler.sample_calls == (2 if async_scheduling else 1)
    assert executor.finalized_prefills == [(["replay"], [7])]
    assert scheduler.update_from_output(first, first_result.new_tokens) == []

    if not async_scheduling:
        terminal = scheduler.schedule()
    terminal_cmd = core._build_step_command(terminal, finished_ids=[])
    assert not terminal_cmd.new_requests
    assert terminal_cmd.prefill_requests[0].chunk_tokens == [7]
    if async_scheduling:
        assert request.num_output_placeholders == 1
    worker.sampler.token_id = 9
    terminal_result = worker._run_step_command(decode_command(encode_command(terminal_cmd)), None)
    assert terminal_result.error is None and terminal_result.new_tokens == {"replay": [9]}
    resumed = scheduler.update_from_output(terminal, terminal_result.new_tokens)

    assert [(item.new_token_id, item.finished) for item in resumed] == [(9, False)]
    assert request.output_token_ids == [7, 9]
    assert request.num_output_placeholders == 0
    assert worker._accepted_output_lengths["replay"] == 2
    assert worker._stop_token_mask("replay") is None
    assert executor.prefill_batches[-1].stop_token_masks["replay"].remaining_tokens == 1
    assert executor.finalized_prefills == [(["replay"], [7]), (["replay"], [9])]

    final = scheduler.schedule()
    final_cmd = core._build_step_command(final, finished_ids=[])
    if async_scheduling:
        scheduler.advance_after_schedule(final)
    worker.sampler.token_id = 10
    final_result = worker._run_step_command(decode_command(encode_command(final_cmd)), None)
    assert final_result.error is None and final_result.new_tokens == {"replay": [10]}
    resumed = scheduler.update_from_output(final, final_result.new_tokens)
    assert [(item.new_token_id, item.finished) for item in resumed] == [(10, True)]
    assert request.output_token_ids == [7, 9, 10]
    assert request.num_output_placeholders == 0
    assert worker._accepted_output_lengths["replay"] == 3


def test_partitioned_prefill_chunks_keep_cache_partitions_unique():
    requests = [
        PrefillRequest(
            request_id=request_id,
            chunk_tokens=[1],
            num_computed_tokens=0,
            block_ids=[],
            cache_partition=partition,
        )
        for request_id, partition in (("a", 0), ("b", 0), ("c", 1))
    ]

    chunks = WorkerProcess._partitioned_prefill_chunks(requests, max_batch=2)

    assert [[request.request_id for request in chunk] for chunk in chunks] == [
        ["a", "c"],
        ["b"],
    ]


def test_partitioned_prefill_chunks_pack_with_request_and_token_limits():
    requests = [
        PrefillRequest(str(index), list(range(length)), 0, [], cache_partition=partition)
        for index, (partition, length) in enumerate(((0, 5), (0, 7), (1, 8), (0, 3), (1, 2)))
    ]
    chunks = WorkerProcess._partitioned_prefill_chunks(
        requests, max_batch=4, max_requests_per_partition=2, max_tokens_per_partition=10,
    )
    assert [[request.request_id for request in chunk] for chunk in chunks] == [
        ["0", "2", "3", "4"], ["1"],
    ]
    chunks = WorkerProcess._partitioned_prefill_chunks(
        requests, max_batch=3, max_requests_per_partition=2, max_tokens_per_partition=20,
    )
    assert [[request.request_id for request in chunk] for chunk in chunks] == [
        ["0", "1", "2"], ["3", "4"],
    ]


def test_partitioned_prefill_chunks_reject_oversized_request():
    request = PrefillRequest("large", [1] * 11, 0, [], cache_partition=0)
    with pytest.raises(ValueError, match="partition token budget"):
        WorkerProcess._partitioned_prefill_chunks(
            [request], max_batch=4, max_requests_per_partition=2, max_tokens_per_partition=10,
        )


def test_worker_uses_executor_packed_prefill_limits():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.model_record = SimpleNamespace(runtime_model=object())
    worker.executor = SimpleNamespace(
        max_prefill_batch_size=8,
        max_prefill_requests_per_partition=2,
        max_prefill_tokens_per_partition=16,
    )
    dispatched = []
    worker._batch_prefill = lambda chunk, model, tokens: dispatched.append(chunk)
    requests = [
        PrefillRequest(str(index), [1] * 8, 0, [], cache_partition=index % 4)
        for index in range(8)
    ]
    worker._execute_step(StepCommand(
        new_requests=[], prefill_requests=requests, decode_requests=[], finished_request_ids=[],
    ))
    assert dispatched == [requests]


def test_worker_releases_preempted_state_before_same_command_reregistration():
    released: list[str] = []
    results: list[bytes] = []
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace(release_finished_requests=released.extend)
    # __new__ bypasses __init__, which is what normally provides sampler.
    worker.sampler = None
    worker._req_cache = {
        "req": NewRequestData("req", [0], 0.0, 1.0, None),
    }
    worker._last_tokens = {}
    worker.output_queue = SimpleNamespace(put=results.append)
    worker._execute_step = lambda _cmd: StepResult(new_tokens={})
    replacement = NewRequestData("req", [1, 2], 0.0, 1.0, None)
    command = StepCommand(
        new_requests=[replacement],
        prefill_requests=[],
        decode_requests=[],
        finished_request_ids=["req"],
    )

    worker._handle_step_command(command)

    assert released == ["req"]
    assert worker._req_cache["req"] == replacement
    assert [type(decode_result(result)) for result in results] == [ReleaseResult, StepResult]


def test_reregistration_resets_last_token_and_sampler_state():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(release_finished_requests=lambda _: None)
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None)}
    worker._last_tokens = {"req": [7]}
    released = []
    worker.sampler = SimpleNamespace(release_requests=released.extend)
    replacement = NewRequestData("req", [2], 0.0, 1.0, None)
    worker._apply_command_lifecycle(StepCommand([replacement], [], [], []))
    assert "req" not in worker._last_tokens
    assert released == ["req"]


def test_resumed_registration_preserves_retained_seeded_sampler_state():
    from pypto_serving.config.types import SamplingParams
    from pypto_serving.model.common.executor.sampler import Sampler

    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(release_finished_requests=lambda _: None)
    worker._req_cache = {"req": NewRequestData("req", [1], 0.8, 1.0, None, seed=41)}
    worker._last_tokens = {"req": [7]}
    worker.sampler = Sampler()
    control = Sampler()
    logits = torch.tensor([0.5, 1.5, 0.7, -0.2, 0.8])
    params = SamplingParams(temperature=0.8, top_p=1.0, seed=41)
    for _ in range(3):
        assert worker.sampler.sample(logits, params, "req") == control.sample(logits, params, "req")
    state = worker.sampler._generators["req"][2].get_state().clone()
    replacement = NewRequestData("req", [1, 2, 3, 4], 0.8, 1.0, None, seed=41, initial_output_tokens=3)
    worker._apply_command_lifecycle(StepCommand([replacement], [], [], []))
    assert torch.equal(worker.sampler._generators["req"][2].get_state(), state)
    assert worker.sampler.sample(logits, params, "req") == control.sample(logits, params, "req")


@pytest.mark.parametrize("request_id", ["req", "fresh"])
def test_only_reregistration_waits_for_older_output_policy_commit(request_id):
    model = _model(max_batch_size=1, eos_token_id=0)
    reclaim_entered, release_reclaim, published = (threading.Event() for _ in range(3))
    temperatures = []

    class Cache(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if value.temperature == 1.0:
                published.set()

    class Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = True
        supports_device_decode_embedding = True
        supports_device_sampling = False
        device_topk_sampling_k = 0

        def prepare_decode(self, _model, _batch, *, buffer_slot):
            return buffer_slot

        def prepared_decode_requires_token(self, _prepared):
            return False

        def dispatch_prepared_decode(self, *_args):
            return object()

        def reclaim_prepared_decode(self, _pending):
            reclaim_entered.set()
            assert release_reclaim.wait(5)
            return DecodeResult(hidden_states=None, logits=torch.ones(1, 2))

    def sample(_logits, params, _request_id):
        temperatures.append(params.temperature)
        return 11

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = Queue(), Queue()
    worker.profile_output_queue = None
    worker.executor = Executor()
    worker.model_record = SimpleNamespace(runtime_model=model)
    worker.sampler = SimpleNamespace(sample=sample)
    worker._req_cache = Cache(req=NewRequestData("req", [1], 0.0, 1.0, None))
    worker._last_tokens = {"req": [10]}
    thread = threading.Thread(target=worker.busy_loop)
    thread.start()
    try:
        worker.input_queue.put(encode_command(StepCommand([], [], [DecodeRequest("req", 10, 2, [])], [], 1)))
        assert reclaim_entered.wait(5)
        replacement = NewRequestData(request_id, [2], 1.0, 1.0, None)
        finished = ["req"] if request_id == "req" else []
        worker.input_queue.put(encode_command(StepCommand([replacement], [], [], finished, 2)))
        if finished:
            assert not published.wait(0.1), "new policy published before older output committed"
        else:
            assert published.wait(2), "fresh registration blocked behind unrelated output"
        release_reclaim.set()
        first = decode_result(worker.output_queue.get(timeout=5))
        second = decode_result(worker.output_queue.get(timeout=5))
        assert first.error is None and second.error is None
        assert temperatures == [0.0]
        assert worker._req_cache[request_id].temperature == 1.0
    finally:
        release_reclaim.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(5)
        assert not thread.is_alive()


def test_early_sampling_policy_conservatively_falls_back_before_lifecycle_registration():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(supports_device_sampling=True)
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None, min_tokens=2, eos_token_id=0)}
    worker._accepted_output_lengths = {}
    worker._sampling_capabilities = serving_worker._DEFAULT_SAMPLING_CAPABILITIES
    request = DecodeRequest("req", -1, 3, [])
    assert worker._needs_host_stop_token_mask([request], "decode")
    assert not worker._allow_device_sampled_ids([request], phase="decode")
    worker._accepted_output_lengths["req"] = 0
    assert worker._needs_host_stop_token_mask([request], "decode")
    worker._accepted_output_lengths["req"] = 2
    assert not worker._needs_host_stop_token_mask([request], "decode")


def test_reregistered_policy_invalidates_old_accepted_length_before_preparation():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = Queue(), Queue()
    worker.profile_output_queue = None
    worker.executor = SimpleNamespace(
        supports_async_decode_prepare=True, supports_async_decode_reclaim=False,
        supports_device_decode_embedding=True, supports_device_sampling=True,
    )
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None)}
    worker._last_tokens = {"req": [7]}
    worker._accepted_output_lengths = {"req": 5}
    prepared = []

    def prepare(_command, *, buffer_slot=None):
        assert "req" not in worker._accepted_output_lengths
        assert worker._needs_host_stop_token_mask([DecodeRequest("req", -1, 2, [])], "decode")
        prepared.append(True)
        return None

    worker._prepare_step_command = prepare
    worker._execute_step = lambda cmd, **_: StepResult(new_tokens={}, step_id=cmd.step_id)
    thread = threading.Thread(target=worker.busy_loop)
    thread.start()
    try:
        replacement = NewRequestData("req", [2], 0.0, 1.0, None, min_tokens=2, eos_token_id=0)
        worker.input_queue.put(encode_command(StepCommand([replacement], [], [], [], 1)))
        result = decode_result(worker.output_queue.get(timeout=5))
        assert result.error is None and prepared == [True]
        assert worker._accepted_output_lengths["req"] == 0
    finally:
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(5)
        assert not thread.is_alive()



def test_worker_release_does_not_remove_a_later_same_id_registration():
    released: list[str] = []
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace(release_finished_requests=released.extend)
    old = NewRequestData("req", [0], 0.0, 1.0, None)
    replacement = NewRequestData("req", [1], 0.0, 1.0, None)
    worker._req_cache = {"req": replacement}
    worker._last_tokens = {"req": [7]}

    worker._release_finished_request_state(
        ["req"],
        expected_cache_entries={"req": old},
    )

    assert released == ["req"]
    # The release snapshot predates the first registration of this ID.
    assert worker._release_finished_request_state(["req", "reserved"], expected_cache_entries={}) == [
        "req", "reserved",
    ]
    assert released == ["req", "reserved"]
    assert worker._req_cache["req"] is replacement
    assert worker._last_tokens["req"] == [7]


def test_constrained_worker_error_releases_matcher_and_next_request_is_healthy(monkeypatch):
    states = []
    released = []

    class State:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Provider:
        def __init__(self, tokenizer, model_vocab_size):
            assert model_vocab_size == 129280

        def compile(self, spec):
            state = State()
            states.append(state)
            return state

    monkeypatch.setattr(serving_worker, "XGrammarProvider", Provider)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.output_queue = Queue()
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace(release_finished_requests=released.extend)
    worker.sampler = SimpleNamespace(release_requests=lambda ids: None)
    worker.model_record = SimpleNamespace(tokenizer=object(), config=SimpleNamespace(vocab_size=129280))
    worker._req_cache = {}
    worker._last_tokens = {}
    worker._constraint_states = {}
    worker._xgrammar_provider = None
    spec = ConstraintSpec(
        provider_id="xgrammar", format_id="deepseek_v4",
        tools=({"type": "function", "function": {"name": "shell"}},),
        tool_choice="required", reasoning=False,
    )

    def command(request_id, *, finished=()):
        return StepCommand(
            new_requests=[NewRequestData(request_id, [1], 0.0, 1.0, None,
                                         constraint_spec=spec.to_wire())] if request_id else [],
            prefill_requests=[], decode_requests=[], finished_request_ids=list(finished),
        )

    def fail(_cmd, prepared_decode=None):
        raise ValueError("invalid generated token")

    worker._execute_step = fail
    assert worker._run_step_command(command("failed"), None).error == "invalid generated token"
    assert "failed" in worker._constraint_states
    worker._execute_step = lambda cmd, prepared_decode=None: StepResult(new_tokens={})
    assert worker._run_step_command(command(None, finished=("failed",)), None).error is None
    assert states[0].closed
    assert "failed" not in worker._constraint_states
    assert "failed" not in worker._req_cache
    assert released == ["failed"]

    assert worker._run_step_command(command("next"), None).error is None
    assert "next" in worker._constraint_states
    assert not states[1].closed


def test_serving_worker_packs_variable_length_prefill_chunks():
    model = _model(max_batch_size=2, eos_token_id=0)
    manager = KvCacheManager()
    executor = _ImmediateEosExecutor(manager)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor
    worker.sampler = _FixedSampler(token_id=0)
    worker.model_record = SimpleNamespace(config=model.config)
    worker._req_cache = {
        "long": NewRequestData(
            request_id="long",
            prompt_token_ids=[1, 2, 3, 4],
            temperature=0.0,
            top_p=1.0,
            top_k=None,
        ),
        "short": NewRequestData(
            request_id="short",
            prompt_token_ids=[5],
            temperature=0.0,
            top_p=1.0,
            top_k=None,
        ),
    }
    scheduled = [
        PrefillRequest(
            request_id="long",
            chunk_tokens=[2, 3, 4],
            num_computed_tokens=1,
            block_ids=[0],
        ),
        PrefillRequest(
            request_id="short",
            chunk_tokens=[5],
            num_computed_tokens=0,
            block_ids=[1],
        ),
    ]
    new_tokens: dict[str, list[int]] = {}

    worker._batch_prefill(scheduled, model, new_tokens)

    assert new_tokens == {"long": [0], "short": [0]}
    assert len(executor.prefill_batches) == 1
    prefill_batch = executor.prefill_batches[0]
    assert prefill_batch.token_ids.ndim == 1
    assert prefill_batch.token_ids.tolist() == [2, 3, 4, 5]
    assert prefill_batch.seq_lens == [4, 1]
    assert prefill_batch.chunk_lens == [3, 1]
    assert prefill_batch.chunk_offsets == [0, 3]
    assert prefill_batch.chunk_starts == [1, 0]
    assert prefill_batch.token_ids.numel() == sum(prefill_batch.chunk_lens)
    assert prefill_batch.input_embeddings is not None
    assert prefill_batch.input_embeddings.shape == (4, model.config.hidden_size)
    assert executor.embedding_lookup_shapes == [(4,)]
    assert executor.finalized_prefills == [(["long", "short"], [0, 0])]


def test_worker_close_releases_executor_once():
    executor = SimpleNamespace(close_calls=0)

    def close():
        executor.close_calls += 1

    executor.close = close
    worker = serving_worker.WorkerProcess.__new__(serving_worker.WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor

    worker.close()
    worker.close()

    assert executor.close_calls == 1
    assert worker.executor is None


@pytest.mark.parametrize("constrained,persistent_device_token", [(False, True), (True, True), (False, False)])
def test_worker_prepares_next_decode_while_prior_device_step_runs(constrained, persistent_device_token):
    """MRV2 cadence: prepare and reclaim overlap the FIFO device lane."""
    model = _model(max_batch_size=1, eos_token_id=0)
    first_running = threading.Event()
    allow_first_finish = threading.Event()
    second_prepared = threading.Event()
    third_prepared = threading.Event()
    second_dispatched = threading.Event()
    first_reclaim_running = threading.Event()
    allow_first_reclaim = threading.Event()
    calls: list[tuple[str, int]] = []
    released: list[str] = []
    committed = []

    class Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = True
        supports_device_decode_embedding = True
        supports_device_sampling = True
        device_topk_sampling_k = 0
        device_token = 10

        @staticmethod
        def prepared_decode_requires_token(_prepared):
            return not persistent_device_token

        @staticmethod
        def prepare_decode(_model, batch, *, buffer_slot):
            calls.append(("prepare", buffer_slot))
            prepare_count = len([call for call in calls if call[0] == "prepare"])
            if prepare_count == 2:
                second_prepared.set()
            elif prepare_count == 3:
                third_prepared.set()
            # Step N+1 may carry an optimistically resolved old host token.  The
            # simulated persistent device state below is authoritative.
            return SimpleNamespace(slot=buffer_slot)

        @classmethod
        def dispatch_prepared_decode(cls, _model, _batch, prepared):
            calls.append(("execute", prepared.slot))
            if not persistent_device_token:
                assert _batch.token_ids.tolist() == [[cls.device_token]]
            if constrained:
                # Planning the next mask can only see actually committed output.
                assert committed == list(range(11, cls.device_token + 1))
                assert "req" in _batch.constraint_states
            if len([call for call in calls if call[0] == "execute"]) == 1:
                first_running.set()
                assert allow_first_finish.wait(timeout=5)
            else:
                second_dispatched.set()
            cls.device_token += 1
            return SimpleNamespace(slot=prepared.slot, token=cls.device_token)

        @staticmethod
        def reclaim_prepared_decode(pending):
            calls.append(("reclaim", pending.slot))
            if pending.slot == 1:
                first_reclaim_running.set()
                assert allow_first_reclaim.wait(timeout=5)
            return DecodeResult(
                hidden_states=None,
                logits=None,
                accepted_token_ids=[[pending.token]],
            )

        @staticmethod
        def release_finished_requests(request_ids):
            released.extend(request_ids)

    input_queue: Queue = Queue()
    output_queue: Queue = Queue()
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue = input_queue
    worker.output_queue = output_queue
    worker.profile_output_queue = None
    worker.executor = Executor()
    worker.sampler = _FixedSampler(token_id=0)
    worker.model_record = SimpleNamespace(runtime_model=model)
    worker._req_cache = {
        "req": NewRequestData("req", [1], 0.0, 1.0, None),
        "old": NewRequestData("old", [2], 0.0, 1.0, None),
    }
    worker._last_tokens = {"req": [10]}
    if constrained:
        worker._req_cache["req"].constraint_spec = {"provider_id": "xgrammar"}
        worker._constraint_states = {"req": SimpleNamespace(accept=committed.extend)}

    first = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("req", 10, 2, [])],
        finished_request_ids=[],
        step_id=1,
    )
    second = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("req", -1, 3, [])],
        finished_request_ids=["old"],
        step_id=2,
    )
    third = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("req", -1, 4, [])],
        finished_request_ids=[],
        step_id=3,
    )
    thread = threading.Thread(target=worker.busy_loop)
    thread.start()
    input_queue.put(encode_command(first))
    assert first_running.wait(timeout=5)
    input_queue.put(encode_command(second))
    assert second_prepared.wait(timeout=5)
    # N+1 was prepared while N was still blocked on the simulated device.
    assert not allow_first_finish.is_set()
    # Lifecycle deltas remain on the FIFO execution lane; async preparation
    # must not release a preempted/finished slot while prior device work runs.
    assert released == []
    allow_first_finish.set()

    # Persistent-token dispatch can overlap reclaim. Host-token dispatch waits
    # until reclaim publishes the token that late binding needs.
    assert first_reclaim_running.wait(timeout=5)
    if constrained or not persistent_device_token:
        assert not second_dispatched.wait(timeout=0.1)
    else:
        assert second_dispatched.wait(timeout=5)
    input_queue.put(encode_command(third))
    # Step N+2 maps back to N's slot and must not prepare until reclaim has
    # finished reading that slot's captured outputs.
    assert not third_prepared.wait(timeout=0.1)
    if constrained:
        assert output_queue.empty()
    else:
        assert decode_result(output_queue.get(timeout=5)) == ReleaseResult(["old"], 2)
    allow_first_reclaim.set()
    assert third_prepared.wait(timeout=5)
    assert second_dispatched.wait(timeout=5)

    results = [decode_result(output_queue.get(timeout=5)) for _ in range(3 + int(constrained))]
    assert [value for value in results if isinstance(value, ReleaseResult)] == (
        [ReleaseResult(["old"], 2)] if constrained else []
    )
    first_result, second_result, third_result = [value for value in results if isinstance(value, StepResult)]
    input_queue.put(encode_command(ShutdownCommand()))
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert first_result.new_tokens == {"req": [11]}
    # The optimistic host placeholder may still be stale here; persistent
    # device state supplies the authoritative token to N+1.
    assert second_result.new_tokens == {"req": [12]}
    assert third_result.new_tokens == {"req": [13]}
    assert released == ["old"]
    if constrained:
        assert committed == [11, 12, 13]
    assert calls.index(("prepare", 0)) < calls.index(("execute", 0))
    assert calls.index(("execute", 0)) < calls.index(("reclaim", 0))


def test_worker_does_not_prepare_prefill_asynchronously():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    command = StepCommand(
        new_requests=[],
        prefill_requests=[PrefillRequest("req", [1], 0, [])],
        decode_requests=[],
        finished_request_ids=[],
        step_id=1,
    )

    assert worker._prepare_step_command(command) is None


def test_constrained_dispatch_binds_live_state_after_early_prepare():
    from pypto_serving.config.types import DecodeBatch

    worker = WorkerProcess.__new__(WorkerProcess)

    worker._services = None

    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace(prepared_decode_requires_token=lambda _: False)
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None, constraint_spec={"active": True})}
    live_state = object()
    worker._constraint_states = {"req": live_state}
    batch = DecodeBatch(
        request_ids=["req"], token_ids=torch.tensor([[0]]), hidden_states=None,
        seq_lens=torch.tensor([2]), constraint_states={},
    )
    prepared = SimpleNamespace(batch=batch, prepared=object())
    scheduled = (DecodeRequest("req", -1, 2, []),)
    bound = worker._late_bind_prepared_decode_batch(prepared, scheduled)
    assert bound.constraint_states == {"req": live_state}
    assert batch.constraint_states == {}
    worker._constraint_states.clear()
    with pytest.raises(RuntimeError, match="not registered"):
        worker._late_bind_prepared_decode_batch(prepared, scheduled)


def test_host_token_fallback_waits_for_the_required_output_commit():
    from pypto_serving.config.types import DecodeBatch
    from pypto_serving.serving.server.ipc import PLACEHOLDER_TOKEN

    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(prepared_decode_requires_token=lambda _: True)
    worker.model_record = SimpleNamespace(runtime_model=SimpleNamespace(runtime=SimpleNamespace(device="cpu")))
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None)}
    worker._last_tokens = {"req": [7]}
    worker._pending_decode_condition = threading.Condition()
    worker._pending_decode_request_counts = {"req": 1}
    worker._stop_token_mask = lambda _: None
    batch = DecodeBatch(request_ids=["req"], token_ids=torch.tensor([[0]]), hidden_states=None,
                        seq_lens=torch.tensor([2]))
    prepared = SimpleNamespace(batch=batch, prepared=object())
    scheduled = (DecodeRequest("req", PLACEHOLDER_TOKEN, 2, []),)
    entered, completed = threading.Event(), threading.Event()
    results, errors = [], []

    def bind():
        entered.set()
        try:
            results.append(worker._late_bind_prepared_decode_batch(prepared, scheduled))
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    thread = threading.Thread(target=bind)
    thread.start()
    try:
        assert entered.wait(2)
        assert not completed.wait(0.05), "fallback consumed the stale Host token"
        worker._last_tokens["req"] = [11]
        worker._finish_pending_decode_reclaims(scheduled)
        assert completed.wait(2)
        assert not errors
        assert results[0].token_ids.item() == 11
    finally:
        with worker._pending_decode_condition:
            worker._pending_decode_request_counts.clear()
            worker._pending_decode_condition.notify_all()
        thread.join(2)


def test_worker_does_not_prepare_host_embedding_decode_asynchronously():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace(supports_device_decode_embedding=False)
    command = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("req", -1, 2, [])],
        finished_request_ids=[],
        step_id=1,
    )

    assert worker._prepare_step_command(command) is None


def test_worker_prepares_device_embedding_metadata_then_resolves_real_token():
    class MetadataExecutor(_ImmediateEosExecutor):
        supports_async_decode_prepare = True
        supports_device_decode_embedding = True

        def prepare_decode(self, model, batch, *, buffer_slot):
            assert batch.hidden_states is None
            assert not self.embedding_lookup_shapes
            return SimpleNamespace(buffer_slot=buffer_slot)

    model = _model(max_batch_size=1)
    model.embed_tokens.copy_(torch.arange(model.embed_tokens.numel()).reshape_as(model.embed_tokens))
    executor = MetadataExecutor(KvCacheManager())
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = executor
    worker.model_record = SimpleNamespace(runtime_model=model)
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None)}
    worker._last_tokens = {}
    worker._pending_decode_condition = threading.Condition()
    worker._pending_decode_request_counts = {}
    command = StepCommand(
        new_requests=[], prefill_requests=[],
        decode_requests=[DecodeRequest("req", -1, 2, [0])],
        finished_request_ids=[], step_id=1,
    )

    assert executor.supports_device_decode_embedding
    prepared = worker._prepare_step_command(command, buffer_slot=1)
    assert prepared.prepared.buffer_slot == 1
    assert prepared.batch.token_ids.tolist() == [[0]]
    assert prepared.batch.hidden_states is None and not executor.embedding_lookup_shapes

    worker._last_tokens["req"] = [11]
    bound = worker._late_bind_prepared_decode_batch(prepared, tuple(command.decode_requests))
    assert bound.token_ids.tolist() == [[11]]
    assert prepared.batch.token_ids.tolist() == [[0]]
    assert bound.hidden_states is None and not executor.embedding_lookup_shapes

    resolved = worker._make_decode_batch(
        command.decode_requests, model, resolve_tokens=True,
        allow_device_greedy_sampling=False, allow_device_topk_sampling=False,
    )
    assert resolved.token_ids.tolist() == [[11]]
    assert resolved.hidden_states is None
    assert not executor.embedding_lookup_shapes


def test_decode_prepare_defers_stop_policy_until_fifo_registration():
    class MetadataExecutor(_ImmediateEosExecutor):
        supports_async_decode_prepare = True
        supports_device_decode_embedding = True

        def prepare_decode(self, model, batch, *, buffer_slot):
            return SimpleNamespace(buffer_slot=buffer_slot)

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = MetadataExecutor(KvCacheManager())
    worker.model_record = SimpleNamespace(runtime_model=_model(max_batch_size=1))
    registration = NewRequestData("req", [1], 0.0, 1.0, None, eos_token_id=0, min_tokens=2)
    # The receive lane publishes metadata before the device lane applies lifecycle.
    worker._req_cache = {"req": registration}
    worker._last_tokens = {}
    worker._accepted_output_lengths = {}
    command = StepCommand(
        new_requests=[], prefill_requests=[],
        decode_requests=[DecodeRequest("req", -1, 2, [0])],
        finished_request_ids=[], step_id=2,
    )
    assert worker._prepare_step_command(command) is None
    with pytest.raises(RuntimeError, match="accepted output length is not registered"):
        worker._sampling_params("req")

    worker._apply_command_lifecycle(StepCommand(
        new_requests=[registration], prefill_requests=[], decode_requests=[],
        finished_request_ids=[], step_id=1,
    ))
    assert worker._sampling_params("req").forbidden_token_ids == (0,)
    assert worker._prepare_step_command(command) is None
    worker._accept_output_tokens("req", 2)
    prepared = worker._prepare_step_command(command)
    assert prepared is not None and prepared.prepared.buffer_slot == 0
    assert worker._sampling_params("req").forbidden_token_ids == ()


def test_worker_routes_decode_failures_through_device_fifo():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker._apply_command_lifecycle = lambda _cmd, _entries: None
    worker._can_split_decode_output = lambda _cmd, _prepared: False
    worker._execute_step = lambda cmd, prepared_decode=None: StepResult(step_id=cmd.step_id)
    work_queue: Queue = Queue()
    output_work_queue: Queue = Queue()
    command = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[],
        finished_request_ids=[],
        step_id=7,
    )
    work_queue.put((command, None, {}))
    work_queue.put(
        (
            serving_worker._DecodeCommandFailure(
                StepResult(new_tokens={}, error="malformed")
            ),
            None,
            {},
        )
    )
    work_queue.put((ShutdownCommand(), None, {}))

    worker._device_execution_loop(work_queue, output_work_queue)

    first = output_work_queue.get_nowait()
    second = output_work_queue.get_nowait()
    assert isinstance(first, serving_worker._CompletedStepOutput)
    assert first.result.step_id == 7
    assert isinstance(second, serving_worker._CompletedStepOutput)
    assert second.result.error == "malformed"
    assert isinstance(output_work_queue.get_nowait(), ShutdownCommand)


def test_pd_host_reservation_bypasses_the_output_reclaim_lane():
    from pypto_serving.pd.worker import Services

    worker = WorkerProcess.__new__(WorkerProcess)
    transfer = SimpleNamespace(start_progress=lambda: None, handle=lambda operation, _: operation.encode())
    worker._services = Services((SimpleNamespace(transfer=transfer),), None)
    worker.profile_output_queue = Queue()
    commands = Queue()
    commands.put((ControlCommand(1, "reserve_state"), None, {}))
    commands.put((ShutdownCommand(), None, {}))

    def publish(output):
        assert isinstance(output, ShutdownCommand), "reservation must not wait on an output barrier"

    worker._device_execution_loop(commands, SimpleNamespace(put=publish))
    reply = decode_control_result(worker.profile_output_queue.get_nowait())
    assert (reply.command_id, reply.payload, reply.error) == (1, b"reserve_state", None)


def test_worker_reclaims_device_accepted_tokens_after_request_cache_release():
    """A stale fused result is self-contained and must not reread request config."""
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = SimpleNamespace()
    worker._req_cache = {}
    new_tokens = {}

    worker._consume_decode_result(
        [DecodeRequest("released", -1, 3, [])],
        DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[7, 8]]),
        new_tokens,
    )

    assert new_tokens == {"released": [7, 8]}


@pytest.mark.parametrize("failure_phase", [None, "init", "busy_loop"])
@pytest.mark.parametrize("log_level, expected_level", [
    ("", logging.WARNING), (" debug ", logging.DEBUG), ("invalid", logging.WARNING),
])
def test_worker_entry_always_closes_worker(monkeypatch, caplog, failure_phase, log_level, expected_level):
    calls = SimpleNamespace(close=0, ready=0)
    monkeypatch.setenv("PYPTO_SIMPLER_LOG_LEVEL", log_level)
    monkeypatch.setattr(logging, "basicConfig", lambda **_kwargs: None)
    for name in ("simpler_setup", "pypto", "simpler"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.NOTSET)

    class FakeWorker:
        def __init__(self, config, input_queue, output_queue, profile_output_queue=None, services_factory=None):
            self.executor = SimpleNamespace(cache_group_sizes=lambda _model: {})

        def init_device_and_model(self):
            assert logging.getLogger("simpler").level == expected_level
            if failure_phase == "init":
                raise RuntimeError("device allocation failed")
            return 7

        def busy_loop(self):
            if failure_phase == "busy_loop":
                raise RuntimeError("worker failed")

        def close(self):
            calls.close += 1

    monkeypatch.setattr(serving_worker, "WorkerProcess", FakeWorker)
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    ready_event = SimpleNamespace(set=lambda: setattr(calls, "ready", calls.ready + 1))
    cache_capacity = [0]
    startup_errors = []

    serving_worker._worker_entry(
        SimpleNamespace(model_id="model", resolve_runtime_config=lambda: SimpleNamespace(kv_cache_groups=())),
        SimpleNamespace(),
        SimpleNamespace(put=startup_errors.append),
        ready_event,
        cache_capacity,
    )

    if failure_phase == "init":
        assert cache_capacity == [WORKER_INIT_FAILED]
        assert startup_errors == ["RuntimeError: device allocation failed"]
    else:
        assert cache_capacity == [7]
        assert startup_errors == []
    assert calls.ready == 1
    assert calls.close == 1
    if log_level == "invalid":
        assert "Invalid PYPTO_SIMPLER_LOG_LEVEL" in caplog.text


def test_mixed_decode_does_not_overwrite_prepared_next_step():
    prefill_running = threading.Event()
    next_prepared = threading.Event()
    shared_rows = [{}, {}]

    class Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = False
        supports_device_decode_embedding = True
        supports_device_sampling = True
        device_topk_sampling_k = 0
        max_prefill_batch_size = None

        @staticmethod
        def prepare_decode(_model, batch, *, buffer_slot):
            # Prepared descriptors alias staging storage, as in the NPU runner.
            rows = shared_rows[buffer_slot]
            rows.clear()
            rows.update({request_id: [11] for request_id in batch.request_ids})
            if "victim" in rows:
                next_prepared.set()
            return rows

        @staticmethod
        def run_prepared_decode(_model, batch, rows):
            return DecodeResult(
                hidden_states=None, logits=None,
                accepted_token_ids=[rows[request_id] for request_id in batch.request_ids],
            )

        def run_decode(self, model, batch):
            # The old mixed-command fallback stages into slot zero.
            return self.run_prepared_decode(model, batch, self.prepare_decode(model, batch, buffer_slot=0))

    def prefill(_scheduled, _model, _tokens):
        prefill_running.set()
        assert next_prepared.wait(timeout=5)

    worker = WorkerProcess.__new__(WorkerProcess)

    worker._services = None

    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = Queue(), Queue()
    worker.profile_output_queue = None
    worker.executor = Executor()
    worker.sampler = _FixedSampler(token_id=0)
    worker.model_record = SimpleNamespace(runtime_model=_model(max_batch_size=2, eos_token_id=0))
    worker._req_cache = {
        request_id: NewRequestData(request_id, [1], 0.0, 1.0, None)
        for request_id in ("anchor", "victim")
    }
    worker._last_tokens = {}
    worker._batch_prefill = prefill
    mixed = StepCommand(
        new_requests=[], prefill_requests=[PrefillRequest("prefill", [1], 0, [])],
        decode_requests=[DecodeRequest("anchor", 10, 2, [])],
        finished_request_ids=[], step_id=47,
    )
    following = StepCommand(
        new_requests=[], prefill_requests=[],
        decode_requests=[DecodeRequest("anchor", 11, 3, []), DecodeRequest("victim", 10, 2, [])],
        finished_request_ids=[], step_id=48,
    )
    thread = threading.Thread(target=worker.busy_loop, daemon=True)
    thread.start()
    try:
        worker.input_queue.put(encode_command(mixed))
        assert prefill_running.wait(timeout=5)
        worker.input_queue.put(encode_command(following))
        for expected in ({"anchor": [11]}, {"anchor": [11], "victim": [11]}):
            result = decode_result(worker.output_queue.get(timeout=5))
            assert result.error is None
            assert result.new_tokens == expected
    finally:
        next_prepared.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_async_prefill_fallback_waits_before_preparing_next_slot_zero():
    """Synchronous prefill fallback on slot 0 must finish before prepare touches slot 0."""
    import time
    from pypto_serving.config.types import PrefillResult

    fallback_active = False
    race_detected = False

    class Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = False
        supports_async_prefill_reclaim = True
        supports_async_terminal_prefill = False
        supports_device_embedding = True
        supports_device_decode_embedding = False
        supports_device_sampling = True
        device_topk_sampling_k = 0
        max_prefill_batch_size = None

        @staticmethod
        def prepare_prefill(_model, batch, *, buffer_slot):
            nonlocal race_detected
            if buffer_slot == 1:
                return None  # Trigger synchronous fallback on device lane.
            if fallback_active:
                race_detected = True
            return {"slot": buffer_slot, "ids": list(batch.request_ids)}

        @staticmethod
        def run_prefill_in_slot(_model, batch, *, buffer_slot=0, prepared=None):
            nonlocal fallback_active
            if prepared is None:
                fallback_active = True
                time.sleep(0.05)
                fallback_active = False
            return PrefillResult(
                last_hidden=None,
                logits=torch.zeros((len(batch.request_ids), 16)),
                sampled_token_ids=torch.full((len(batch.request_ids),), 11, dtype=torch.int64),
            )

        @staticmethod
        def finalize_prefill(*_args, **_kwargs):
            return None

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = Queue(), Queue()
    worker.profile_output_queue = None
    worker.executor = Executor()
    worker.sampler = _FixedSampler(token_id=11)
    worker.model_record = SimpleNamespace(runtime_model=_model(max_batch_size=2, eos_token_id=0))
    worker._req_cache = {
        "p1": NewRequestData("p1", [1], 0.0, 1.0, None),
        "p2": NewRequestData("p2", [2], 0.0, 1.0, None),
    }
    worker._last_tokens = {}
    step1 = StepCommand(
        new_requests=[], prefill_requests=[PrefillRequest("p1", [1], 0, [])],
        decode_requests=[], finished_request_ids=[], step_id=1,
    )
    step2 = StepCommand(
        new_requests=[], prefill_requests=[PrefillRequest("p2", [2], 0, [])],
        decode_requests=[], finished_request_ids=[], step_id=2,
    )
    thread = threading.Thread(target=worker.busy_loop, daemon=True)
    thread.start()
    try:
        worker.input_queue.put(encode_command(step1))
        worker.input_queue.put(encode_command(step2))
        for expected in ({"p1": [11]}, {"p2": [11]}):
            result = decode_result(worker.output_queue.get(timeout=5))
            assert result.error is None
            assert result.new_tokens == expected
    finally:
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert not race_detected


@pytest.mark.parametrize('stage', ['setup', 'start', 'success'])
def test_worker_start_notification_does_not_authorize_uncreated_owners(monkeypatch, stage):
    from pypto_serving.serving.server import serving_worker
    events = []
    def queue():
        if stage == 'setup':
            raise ValueError('before process creation')
        return object()
    def start():
        events.append('start')
        if stage == 'start':
            raise ValueError('start attempted, outcome unknown')
    process = SimpleNamespace(start=start)
    context = SimpleNamespace(Queue=queue, Event=object, Array=lambda *args: [0], Process=lambda **kwargs: process)
    monkeypatch.setattr(serving_worker.mp, 'get_context', lambda _: context)
    config = SimpleNamespace(resolve_runtime_config=lambda: SimpleNamespace(kv_cache_groups=()))
    if stage == 'success':
        serving_worker.spawn_worker(config, on_starting=lambda: events.append('starting'))
    else:
        with pytest.raises(ValueError):
            serving_worker.spawn_worker(config, on_starting=lambda: events.append('starting'))
    assert events == ([] if stage == 'setup' else ['starting', 'start'])


def test_sync_prepared_worker_waits_for_committed_tokens_and_slot_release(monkeypatch):
    running, finish, second_prepared, third_prepared = (threading.Event() for _ in range(4))
    publishing, publish, third_acquire = (threading.Event() for _ in range(3))
    real_semaphore = threading.Semaphore

    class ObservedSemaphore(real_semaphore):
        acquisitions = 0

        def acquire(self, *args, **kwargs):
            ObservedSemaphore.acquisitions += 1
            if ObservedSemaphore.acquisitions == 3:
                third_acquire.set()
            return super().acquire(*args, **kwargs)

    monkeypatch.setattr(serving_worker.threading, "Semaphore", ObservedSemaphore)
    prepared_slots, bound_tokens = [], []

    class OutputQueue(Queue):
        def put(self, item):
            if not publishing.is_set():
                publishing.set()
                assert publish.wait(timeout=5)
            super().put(item)

    class Executor:
        supports_async_decode_prepare = True
        supports_async_decode_reclaim = False
        supports_device_decode_embedding = True
        supports_device_sampling = True
        device_topk_sampling_k = 0

        @staticmethod
        def prepare_decode(_model, batch, *, buffer_slot):
            prepared_slots.append(buffer_slot)
            assert batch.token_ids.item() == 0
            if len(prepared_slots) == 2:
                second_prepared.set()
            elif len(prepared_slots) == 3:
                third_prepared.set()
            return buffer_slot

        @staticmethod
        def run_prepared_decode(_model, batch, _prepared):
            token = batch.token_ids.item()
            bound_tokens.append(token)
            if len(bound_tokens) == 1:
                running.set()
                assert finish.wait(timeout=5)
            return DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[token + 1]])

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.input_queue, worker.output_queue = Queue(), OutputQueue()
    worker.profile_output_queue = None
    worker.executor = Executor()
    worker.sampler = _FixedSampler(token_id=0)
    worker.model_record = SimpleNamespace(runtime_model=_model(max_batch_size=1, eos_token_id=0))
    worker._req_cache = {"req": NewRequestData("req", [1], 0.0, 1.0, None)}
    worker._last_tokens = {"req": [99]}
    thread = threading.Thread(target=worker.busy_loop, daemon=True)
    thread.start()
    try:
        for step in range(1, 4):
            worker.input_queue.put(encode_command(StepCommand(
                new_requests=[], prefill_requests=[],
                decode_requests=[DecodeRequest("req", 10 if step == 1 else -1, step + 1, [])],
                finished_request_ids=[], step_id=step,
            )))
        assert running.wait(timeout=5) and second_prepared.wait(timeout=5)
        assert third_acquire.wait(timeout=5)
        assert not third_prepared.is_set()
        finish.set()
        assert publishing.wait(timeout=5)
        assert not third_prepared.is_set()
        publish.set()
        for expected in (11, 12, 13):
            result = decode_result(worker.output_queue.get(timeout=5))
            assert result.error is None
            assert result.new_tokens == {"req": [expected]}
        assert third_prepared.is_set()
        assert prepared_slots == [1, 0, 1]
        assert bound_tokens == [10, 11, 12]
    finally:
        finish.set()
        publish.set()
        worker.input_queue.put(encode_command(ShutdownCommand()))
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_stale_metadata_rebuild_preserves_slot_and_committed_token():
    model = _model(max_batch_size=1)
    registration = NewRequestData("req", [1], 0.0, 1.0, None)
    rebuilt = []

    class Executor:
        supports_device_decode_embedding = True
        supports_device_sampling = True
        device_topk_sampling_k = 0

        def prepare_decode(self, _model, batch, *, buffer_slot):
            assert buffer_slot == 1
            assert batch.prepared_step_id == 9
            assert batch.request_generations == (registration,)
            assert batch.token_ids.tolist() == [[12]]
            rebuilt.append(object())
            return rebuilt[-1]

        def run_prepared_decode(self, _model, batch, plan):
            if not rebuilt:
                raise StaleDecodeMetadata("page snapshot changed")
            assert plan is rebuilt[-1]
            return DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[13]])

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._batch_builder = worker._make_decode_batch
    worker.executor = Executor()
    worker._req_cache = {"req": registration}
    worker._last_tokens = {"req": [12]}
    worker._accepted_output_lengths = {"req": 1}
    worker._decode_metrics = None
    output = {}
    worker._batch_decode(
        [DecodeRequest("req", -1, 3, [0])], model, output,
        prepared_decode=serving_worker._PreparedDecodeWork(prepared=object(), buffer_slot=1),
        step_id=9,
    )
    assert output == {"req": [13]}
    assert len(rebuilt) == 1


def test_feedback_fatal_failure_marks_executor_unavailable_but_stale_is_retryable():
    from pypto_serving.config.types import ExecutorFatalError, StaleDecodeMetadata

    worker = WorkerProcess.__new__(WorkerProcess)
    stale = worker._step_failure(StaleDecodeMetadata("retry token binding"), 1)
    assert not stale.executor_fatal and getattr(worker, "_executor_fatal_error", None) is None
    fatal = worker._step_failure(ExecutorFatalError("uncertain device publication"), 2)
    assert fatal.executor_fatal and worker._executor_fatal_error == fatal.error


def test_feedback_reclaim_failure_reaches_worker_fatal_result():
    from pypto_serving.config.types import ExecutorFatalError

    worker = WorkerProcess.__new__(WorkerProcess)

    def fail(_pending):
        raise ExecutorFatalError("device completion is uncertain")

    worker.executor = SimpleNamespace(reclaim_prepared_decode=fail)
    work = SimpleNamespace(cmd=SimpleNamespace(step_id=23), pending=object())
    result = worker._reclaim_pending_decode(work)
    assert result.executor_fatal and result.step_id == 23
    assert worker._executor_fatal_error == result.error


def test_feedback_submit_failure_reaches_synchronous_worker_fatal_result():
    from pypto_serving.config.types import ExecutorFatalError

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._apply_command_lifecycle = lambda _cmd: None

    def fail(*_args, **_kwargs):
        raise ExecutorFatalError("uncertain device submission")

    worker._execute_step = fail
    result = worker._run_step_command(SimpleNamespace(step_id=24), None)
    assert result.executor_fatal and worker._executor_fatal_error == result.error


def test_direct_pipe_queue_roundtrip_and_fallback():
    import multiprocessing as mp
    import queue as std_queue

    ctx = mp.get_context("spawn")
    reader, writer, is_pipe = serving_worker._make_direct_pipe_pair(ctx)
    assert is_pipe is True
    try:
        assert reader.recv_fd() >= 0
        assert reader.empty() is True
        with pytest.raises(std_queue.Empty):
            reader.get_nowait()

        writer.put(b"hello-bytes")
        assert reader.empty() is False
        assert reader.get_nowait() == b"hello-bytes"

        writer.put({"step": 3, "tokens": [10, 20]})
        assert reader.get(timeout=1.0) == {"step": 3, "tokens": [10, 20]}

        with pytest.raises(RuntimeError):
            reader.put(b"nope")
        with pytest.raises(RuntimeError):
            writer.get_nowait()
    finally:
        reader.close()
        writer.close()

    fallback_ctx = SimpleNamespace(Queue=std_queue.Queue)
    fb_reader, fb_writer, fb_is_pipe = serving_worker._make_direct_pipe_pair(fallback_ctx)
    assert fb_is_pipe is False
    assert fb_reader is fb_writer


def test_resolve_step_page_tables_reuses_mapping_proxy_identity():
    from types import MappingProxyType

    worker = WorkerProcess.__new__(WorkerProcess)
    worker._req_page_tables = {}

    req0 = DecodeRequest(
        "r0", 1, 128, [], block_ids_by_group={"window": [0], "c2a": [1, 2]},
    )
    worker._resolve_step_page_tables(StepCommand([], [], [req0], []))
    first_proxy = req0.block_ids_by_group
    assert isinstance(first_proxy, MappingProxyType)
    assert dict(first_proxy) == {"window": (0,), "c2a": (1, 2)}

    # Empty delta must preserve exact MappingProxyType identity.
    req1 = DecodeRequest(
        "r0", 2, 130, [], block_ids_by_group={}, block_ids_delta_by_group={"window": [], "c2a": []},
    )
    worker._resolve_step_page_tables(StepCommand([], [], [req1], []))
    assert req1.block_ids_by_group is first_proxy

    # Appended block produces a new proxy with extended tuple.
    req2 = DecodeRequest(
        "r0", 3, 256, [], block_ids_by_group={}, block_ids_delta_by_group={"window": [3], "c2a": [4]},
    )
    worker._resolve_step_page_tables(StepCommand([], [], [req2], []))
    assert req2.block_ids_by_group is not first_proxy
    assert dict(req2.block_ids_by_group) == {"window": (0, 3), "c2a": (1, 2, 4)}

    # Finished request is evicted from page-table cache.
    worker._resolve_step_page_tables(StepCommand([], [], [], ["r0"]))
    assert "r0" not in worker._req_page_tables


def test_recv_output_raw_epoll_fast_path_and_wakeup():
    import asyncio
    import multiprocessing as mp
    import time

    ctx = mp.get_context("spawn")
    reader, writer, _ = serving_worker._make_direct_pipe_pair(ctx)

    async def run():
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._output_queue = reader

        # Immediate hit via get_nowait() without waiting on epoll.
        writer.put(b"fast")
        assert await core._recv_output_raw(1.0) == b"fast"

        # Asynchronous epoll wakeup when writer produces slightly later.
        def delayed_put():
            time.sleep(0.015)
            writer.put(b"woken")

        t = threading.Thread(target=delayed_put)
        t.start()
        try:
            assert await core._recv_output_raw(1.0) == b"woken"
        finally:
            t.join(timeout=2.0)

        # Fallback queue without recv_fd still works through to_thread.
        plain = Queue()
        plain.put(b"fallback")
        core._output_queue = plain
        assert await core._recv_output_raw(1.0) == b"fallback"

    try:
        asyncio.run(run())
    finally:
        reader.close()
        writer.close()


def test_direct_pipe_queue_nonblocking_overflow_and_bounded_timeout():
    import multiprocessing as mp
    import queue as std_queue
    import time

    ctx = mp.get_context("spawn")
    reader, writer, _ = serving_worker._make_direct_pipe_pair(ctx)
    payload = b"x" * 65536
    try:
        # Fill past the 1 MiB kernel pipe buffer without blocking the caller.
        t0 = time.monotonic()
        for i in range(24):
            writer.put(f"{i:04d}:".encode() + payload)
        assert time.monotonic() - t0 < 1.0

        # A bounded put while the pipe is full must time out quickly with queue.Full.
        t1 = time.monotonic()
        with pytest.raises(std_queue.Full):
            writer.put(b"shutdown", timeout=0.05)
        assert time.monotonic() - t1 < 0.5

        # Draining the reader recovers every overflowing frame in exact FIFO order.
        for i in range(24):
            got = reader.get(timeout=2.0)
            assert got == f"{i:04d}:".encode() + payload

        # Once drained, bounded put succeeds immediately.
        writer.put(b"shutdown", timeout=0.5)
        assert reader.get(timeout=1.0) == b"shutdown"
    finally:
        reader.close()
        writer.close()


def test_await_and_apply_oldest_handles_pipe_disconnect_cleanly():
    import asyncio
    from collections import deque

    class _EOFQueue:
        def get(self, timeout=None):
            raise EOFError("worker closed pipe")

    async def run():
        core = ReplicaEngineCore.__new__(ReplicaEngineCore)
        core._output_queue = _EOFQueue()
        core._step_timeout = 1.0
        core._discard_result_step_ids = set()
        core._initialization_steps = set()
        core._worker_free_ids_by_step = {1: ()}
        core._pending_free_ids = []
        core._executor_fatal_error = None
        req = SimpleNamespace(request_id="r-eof")
        sched_out = SimpleNamespace(scheduled_requests=[SimpleNamespace(request=req)])
        core._batch_queue = deque([(1, sched_out)])
        ctx = SimpleNamespace(queue=asyncio.Queue(), terminal_output_queued=False)
        core._request_contexts = {"r-eof": ctx}
        aborted = []
        core.scheduler = SimpleNamespace(
            requests={"r-eof": req},
            discard_scheduled_request=lambda _sr: None,
            abort_request=lambda rid: aborted.append(rid),
        )
        ok = await core._await_and_apply_oldest()
        assert ok is False
        assert core._executor_fatal_error is not None
        assert "r-eof" in aborted
        out = await asyncio.wait_for(ctx.queue.get(), timeout=1.0)
        assert out.finished is True and out.finish_reason == "error"

    asyncio.run(run())


def test_scheduler_resets_prompt_group_blocks_all_cached_on_preemption():
    from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
    from pypto_serving.serving.memory.kv_cache import KvCacheManager
    from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig

    groups = (
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=4, page_size_bytes=64),
            num_blocks=8,
            max_blocks_per_seq=4,
            num_partitions=1,
            max_requests_per_partition=2,
        ),
    )
    kv = KvCacheManager(block_size=4, num_blocks=8, enable_prefix_cache=True)
    kv.init_groups(groups, max_batch_size=2)
    sched = Scheduler(SchedulerConfig(max_num_running_reqs=2, max_seq_len=16), kv)
    req = Request("r-preempt", [1, 2, 3, 4], max_new_tokens=4)
    req.status = RequestStatus.RUNNING
    req.cache_partition = 0
    req.allocated_group_block_ids = {
        k: list(v) for k, v in kv.ensure_group_blocks("r-preempt", 4, partition=0).items()
    }
    req.num_group_blocks_cached = {"c2a": 1}
    req.prompt_group_blocks_all_cached = True
    sched._free_request_blocks(req)
    assert req.num_group_blocks_cached == {}
    assert req.prompt_group_blocks_all_cached is False


def test_worker_entry_restores_sigterm_default_handler():
    import inspect

    src = inspect.getsource(serving_worker._worker_entry)
    assert "signal.signal(signal.SIGTERM, signal.SIG_DFL)" in src
