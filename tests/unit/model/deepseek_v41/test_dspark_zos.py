# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for DeepSeek V4.1 DSpark Zero-Overhead Scheduling (ZOS) async decode pipeline."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    KVCacheGroupSpec,
    KVCacheSpec,
    ModelConfig,
    RuntimeConfig,
    RuntimeModel,
    SamplingParams,
)
from pypto_serving.model.deepseek_v41.dspark_resources import (
    _DECODE_PIPELINE_SLOTS,
    _STATE_ENGRAM_HISTORY_START,
    _STATE_ENGRAM_HISTORY_WIDTH,
    _STATE_HEADER_WIDTH,
    DSparkResourceLayout,
    allocate_dspark_host_resources,
)
from pypto_serving.model.deepseek_v41.dspark_runtime import DSparkStageRunner, V41DSparkRuntime
from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor
from pypto_serving.model.deepseek_v41.npu_runner import (
    V41ModelRunner,
    V41PendingDecode,
    V41PreparedDecode,
    V41ResidentResources,
)
from pypto_serving.model.deepseek_v41.task_args import RequestLedger, V41CacheGroups
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig
from pypto_serving.serving.server.ipc import (
    DecodeRequest,
    NewRequestData,
    ShutdownCommand,
    StepCommand,
    decode_result,
    encode_command,
)
from pypto_serving.serving.server.serving_worker import WorkerProcess


def _make_cache_groups(dp_size: int = 4, max_seq_len: int = 512, request_slots: int = 4):
    max_pages = (max_seq_len + 127) // 128
    window_pages = min(3, max_pages)
    return (
        KVCacheGroupSpec(
            "window", (0,), KVCacheSpec(128, 16), window_pages,
            num_blocks=window_pages * request_slots, num_partitions=dp_size,
            max_requests_per_partition=request_slots, sliding_window=128,
            prefix_cacheable=False,
        ),
        KVCacheGroupSpec(
            "c2a", (1,), KVCacheSpec(128, 16, 2), max_pages,
            num_blocks=max_pages * request_slots, num_partitions=dp_size,
            max_requests_per_partition=request_slots,
        ),
        KVCacheGroupSpec(
            "c1a", (2,), KVCacheSpec(128, 16), max_pages,
            num_blocks=max_pages * request_slots, num_partitions=dp_size,
            max_requests_per_partition=request_slots,
        ),
    )


def test_dspark_host_state_engram_history_init_and_reset():
    assert _STATE_HEADER_WIDTH == _STATE_ENGRAM_HISTORY_START + _STATE_ENGRAM_HISTORY_WIDTH == 9
    layout = DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=64)
    resources = allocate_dspark_host_resources(layout)

    # Initial header has -1 sentinels for engram history.
    assert resources.state.meta[0, 0, 6:9].tolist() == [-1, -1, -1]

    resources.state.initialize_slot(
        0, 1, generation=2, prompt_length=5, anchor_token=42, position_limit=512,
        engram_history=[11, 22, 33],
    )
    assert resources.state.meta[0, 1, 6:9].tolist() == [11, 22, 33]
    assert int(resources.state.tokens[0, 1, 0]) == 42

    resources.state.reset_slot(0, 1, generation=3)
    assert resources.state.meta[0, 1, 6:9].tolist() == [-1, -1, -1]
    assert int(resources.state.meta[0, 1, 0]) == 0

    with pytest.raises(ValueError, match="engram_history"):
        resources.state.initialize_slot(
            0, 1, generation=3, prompt_length=5, anchor_token=42, position_limit=512,
            engram_history=[1, 2],
        )


def test_dspark_ping_pong_slot_isolation():
    layout = DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=64)
    resources = allocate_dspark_host_resources(layout, pipeline_slots=_DECODE_PIPELINE_SLOTS)

    assert len(resources.decode_slots) == 2
    slot0 = resources.decode_slot(0)
    slot1 = resources.decode_slot(1)

    # All inherited tensors are shared memory.
    inherited = resources.inherited_host_tensors()
    inherited_ids = {id(t) for t in inherited}
    assert all(t.is_shared() for t in inherited)
    assert id(slot0.slot_ids) in inherited_ids
    assert id(slot1.slot_ids) in inherited_ids

    # Per-step Host I/O buffers are distinct across slots 0 and 1.
    assert slot0.slot_ids is not slot1.slot_ids
    assert slot0.generations is not slot1.generations
    for key in ("target_window", "target_c2a", "target_c1a", "draft"):
        assert slot0.cache_tables[key] is not slot1.cache_tables[key]
    for key in (
        "active_widths", "accepted_ids", "accepted_counts", "last_sampled",
        "state_block_table", "attention_num_tokens", "moe_num_tokens",
        "sampling_temperatures", "sampling_top_ks", "sampling_top_ps", "sampling_seeds",
    ):
        assert slot0.workspace[key] is not slot1.workspace[key]

    # Writing into slot 1 does not clobber slot 0.
    slot0.slot_ids[0, 0] = 3
    slot1.slot_ids[0, 0] = 7
    slot0.workspace["accepted_counts"][0, 0] = 2
    slot1.workspace["accepted_counts"][0, 0] = 5
    slot0.cache_tables["target_window"][0, 0, 0] = 10
    slot1.cache_tables["target_window"][0, 0, 0] = 20

    assert int(slot0.slot_ids[0, 0]) == 3
    assert int(slot1.slot_ids[0, 0]) == 7
    assert int(slot0.workspace["accepted_counts"][0, 0]) == 2
    assert int(slot1.workspace["accepted_counts"][0, 0]) == 5
    assert int(slot0.cache_tables["target_window"][0, 0, 0]) == 10
    assert int(slot1.cache_tables["target_window"][0, 0, 0]) == 20


def test_request_ledger_fifo_async_depth2_and_sliding_window_boundary():
    groups = _make_cache_groups(dp_size=1, max_seq_len=640, request_slots=2)
    cache = KvCacheManager(block_size=128, enable_prefix_cache=False)
    cache.init_groups(groups, max_batch_size=2)
    scheduler = Scheduler(
        SchedulerConfig(
            max_num_scheduled_tokens=512,
            max_prefill_tokens_per_request=512,
            max_seq_len=640,
            num_speculative_tokens=5,
            enable_prefix_cache=False,
            async_scheduling=True,
        ),
        cache,
    )
    ledger = RequestLedger(max_requests=2, max_seq_len=640, partitions=1, sliding_groups=("window",))

    # Prompt ends at 378 (page 2, offset 122), right before page 3 (384) which wraps 3 % 3 == 0.
    prompt = list(range(378))
    req_a = Request("a", prompt, max_new_tokens=32)
    req_b = Request("b", list(range(10)), max_new_tokens=32)
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    # Complete prefill for both requests.
    prefill_out = scheduler.schedule()
    scheduler.advance_after_schedule(prefill_out)
    prefill_step = ledger.begin_prefill([
        (
            item.request.request_id, item.cache_partition, item.num_computed_tokens,
            item.request.prompt_token_ids[item.num_computed_tokens:item.num_computed_tokens + item.num_new_tokens],
            len(item.request.prompt_token_ids), item.block_ids_by_group,
        )
        for item in prefill_out.scheduled_requests
    ])
    ledger.commit(prefill_step)
    scheduler.update_from_output(prefill_out, {"a": [100], "b": [200]})
    assert ledger.owners["a"].length == 378

    # Schedule decode step 1 (covers 378..383, page 2) and step 2 (optimistic 384..389, page 3 -> wraps slot 0).
    out1 = scheduler.schedule()
    scheduler.advance_after_schedule(out1)
    out2 = scheduler.schedule()
    scheduler.advance_after_schedule(out2)

    s1_a = next(s for s in out1.scheduled_requests if s.request.request_id == "a")
    s2_a = next(s for s in out2.scheduled_requests if s.request.request_id == "a")
    assert s1_a.num_computed_tokens == 378
    assert s2_a.num_computed_tokens == 384  # Optimistic +6 crossed 384 boundary.

    step1 = ledger.begin_decode(
        [("a", 0, s1_a.num_computed_tokens, 0, s1_a.block_ids_by_group)],
        drafts={"a": (0,) * 5},
        max_in_flight=2,
        optimistic=True,
    )
    step2 = ledger.begin_decode(
        [("a", 0, s2_a.num_computed_tokens, 0, s2_a.block_ids_by_group)],
        drafts={"a": (0,) * 5},
        max_in_flight=2,
        optimistic=True,
    )
    assert ledger.in_flight == (step1, step2)
    assert ledger.pending is step1

    # Depth-2 limit enforced.
    with pytest.raises(RuntimeError, match="already in flight"):
        ledger.begin_decode(
            [("a", 0, 390, 0, s2_a.block_ids_by_group)],
            drafts={"a": (0,) * 5},
            max_in_flight=2,
            optimistic=True,
        )

    # Releasing an in-flight request fails, but releasing an idle request ("b") succeeds.
    with pytest.raises(RuntimeError, match="cannot release an in-flight batch"):
        ledger.release(["a"], lambda _k, _o: None)
    released = []
    ledger.release(["b"], lambda key, _owner: released.append(key))
    assert released == ["b"]
    assert "b" not in ledger.owners

    # Out-of-order commit is rejected.
    with pytest.raises(ValueError, match="stale or foreign"):
        ledger.commit(step2, accepted_counts=[2])

    # FIFO commit advances owner.length by actual accepted counts (2 then 4), not optimistic +6.
    ledger.commit(step1, accepted_counts=[2])
    assert ledger.owners["a"].length == 380
    assert ledger.in_flight == (step2,)
    ledger.commit(step2, accepted_counts=[4])
    assert ledger.owners["a"].length == 384
    assert ledger.in_flight == ()


class _FakeHandle:
    def __init__(self, release_event: threading.Event, callback=None, error: BaseException | None = None):
        self._release = release_event
        self._callback = callback
        self._error = error

    def result(self):
        self._release.wait(timeout=5.0)
        if self._error is not None:
            raise self._error
        if self._callback is not None:
            self._callback()
        return None


class _FakeAsyncWorker:
    def __init__(self):
        self.submissions: list[tuple[object, tuple[object, ...]]] = []
        self.events: list[threading.Event] = []
        self.next_outputs: list[tuple[int, int, int, list[int], int]] = []
        self.next_error: BaseException | None = None

    def submit(self, compiled, *args, config=None):
        self.submissions.append((compiled, args))
        event = threading.Event()
        self.events.append(event)
        err = self.next_error
        self.next_error = None
        output_spec = self.next_outputs.pop(0) if self.next_outputs else None

        def _write_outputs():
            if output_spec is None:
                return
            # Positional args match param_names:
            # (slot_ids, generations, accepted_counts, accepted_ids, last_sampled, active_widths, ...)
            rank, row, width, tokens, last = output_spec
            args[2][rank, row] = len(tokens)
            args[3][rank, row, :len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
            args[4][rank, row] = last
            args[5][rank, row] = width

        return _FakeHandle(event, callback=_write_outputs, error=err)

    def run(self, compiled, *args, config=None):
        handle = self.submit(compiled, *args, config=config)
        self.events[-1].set()
        handle.result()


def _make_fake_v41_runner_and_executor(dp_size: int = 4, max_seq_len: int = 512):
    groups = _make_cache_groups(dp_size=dp_size, max_seq_len=max_seq_len, request_slots=4)
    layout = DSparkResourceLayout(dp_size=dp_size, max_seq_len=max_seq_len, vocab_size=64)
    host_resources = allocate_dspark_host_resources(layout, pipeline_slots=2)
    worker = _FakeAsyncWorker()

    res = object.__new__(V41ResidentResources)
    res.closed = False
    res.failed = False
    res.worker = worker
    res.run_config = None
    res.dspark_host_resources = host_resources
    res.dspark_buffers = None
    res.dspark_weights = SimpleNamespace(tensors={}, full=lambda name: None)
    res.dspark_embedding = SimpleNamespace(tensor=torch.zeros((1,)))
    res.dspark_cache = SimpleNamespace(window_cache=torch.zeros((1,)))
    res.final = SimpleNamespace(norm_weight=torch.zeros((1,)), head_weight=torch.zeros((1,)))
    res.engram_host = None
    res.engram = None
    res.weights = None
    res.decode_host = None
    res._weight_param_names = ()
    res.cache = SimpleNamespace(
        plan=SimpleNamespace(family_groups=V41CacheGroups("window", "c2a", "c1a")),
    )
    res.dspark = V41DSparkRuntime(DSparkStageRunner(res.dispatch_dspark), max_seq_len=max_seq_len)
    res.dspark_programs = {"decode": SimpleNamespace(compiled="fake_dspark_decode")}
    res.dspark_param_names = {
        "decode": (
            "slot_ids", "generations",
            "accepted_counts", "accepted_ids", "last_sampled", "active_widths",
            "target_window_table", "target_c2a_table", "target_c1a_table", "draft_table",
            "state_block_table", "attention_num_tokens", "moe_num_tokens",
            "sampling_temperatures", "sampling_top_ks", "sampling_top_ps", "sampling_seeds",
        )
    }
    res._dspark_generations = {}
    res._dspark_decode_arg_cache = {}
    res._dspark_decode_arg_cache_key = None
    res._first_dispatches = set()
    res.ledger = None
    res.release_request = lambda key: res.dspark.release_request(key)
    res._build_dspark_target_model = lambda resources, *, slot_buffers=None: {
        "embedding_weight": res.dspark_embedding.tensor,
        "attention_num_tokens": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["attention_num_tokens"],
        "moe_num_tokens": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["moe_num_tokens"],
        "state_block_table": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["state_block_table"],
    }

    runtime = RuntimeConfig(
        page_size=128, max_seq_len=max_seq_len, max_batch_size=dp_size * 4,
        chip_runtime="host_build_graph", num_speculative_tokens=5,
        kv_cache_groups=groups,
    )
    bindings = SimpleNamespace(
        cache_groups=groups,
        wait=lambda _r: None,
        close=lambda _r: None,
        reset_request=lambda _r, _k, _o: None,
    )
    runner = object.__new__(V41ModelRunner)
    runner.plan = SimpleNamespace(placement=SimpleNamespace(dp_size=dp_size, ep_size=dp_size, tp_size=1))
    runner.bindings = bindings
    runner.runtime = runtime
    runner.resources = res
    runner.num_pages = 16
    runner.closed = False
    runner.failed = False
    runner.ledger = RequestLedger(
        max_requests=4, max_seq_len=max_seq_len, partitions=dp_size, sliding_groups=("window",),
    )
    res.ledger = runner.ledger
    runner._lock = threading.RLock()
    runner._decode_cond = threading.Condition(runner._lock)
    runner._in_flight_decodes = 0
    runner._in_flight_decode_slots = set()
    runner._plans = None

    executor = DeepSeekV41PyptoExecutor(device_ids=tuple(range(dp_size)))
    executor.runners["v41"] = runner

    model_cfg = ModelConfig(
        model_id="v41", architecture="DeepseekV41ForCausalLM", vocab_size=64,
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=max_seq_len, rms_norm_eps=1e-5, rope_theta=10000.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, torch_dtype="bfloat16",
    )
    runtime_model = RuntimeModel(
        config=model_cfg, runtime=runtime,
        embed_tokens=torch.empty((0, 16), dtype=torch.bfloat16),
        final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
        lm_head=torch.empty((0, 16), dtype=torch.bfloat16),
        extra={"family": "deepseek_v41"},
    )
    return executor, runner, res, worker, runtime_model


def test_v41_zos_three_stage_pipeline_overlap_and_cached_args():
    executor, runner, res, worker, model = _make_fake_v41_runner_and_executor()

    assert executor.supports_device_decode_embedding is True
    assert executor.supports_async_decode_prepare is True
    assert executor.supports_async_decode_reclaim is True

    # Prefill request "r1" of length 4 -> anchor=4, anchor_token=10.
    pages = {"window": [0], "c2a": [0], "c1a": [0]}
    prefill = runner.ledger.begin_prefill([("r1", 0, 0, [1, 2, 3, 4], 4, pages)])
    runner.ledger.commit(prefill)
    runner.finalize_prefill(["r1"], [10])

    # Step 1: prepare (slot 0) + dispatch (async, does not block).
    batch1 = DecodeBatch(
        request_ids=["r1"],
        token_ids=torch.tensor([[0]], dtype=torch.long),  # placeholder token
        hidden_states=None,
        seq_lens=torch.tensor([5], dtype=torch.int32),  # anchor=4 -> seq_len=5
        sampling_params=[SamplingParams(temperature=0.7, top_p=0.9, top_k=32, seed=7)],
        block_ids_by_group=[pages],
        cache_partitions=[0],
    )
    worker.next_outputs.append((0, 0, 6, [11, 12], 12))
    prep1 = executor.prepare_decode(model, batch1, buffer_slot=0)
    assert isinstance(prep1, V41PreparedDecode)
    assert executor.prepared_decode_requires_token(prep1) is False
    # Stochastic sampling params staged across all 6 rows of request 0.
    slot0_ws = res.dspark_host_resources.decode_slot(0).workspace
    assert torch.allclose(slot0_ws["sampling_temperatures"][0, :6], torch.full((6,), 0.7))
    assert slot0_ws["sampling_top_ks"][0, :6].tolist() == [32] * 6

    pending1 = executor.dispatch_prepared_decode(model, batch1, prep1)
    assert isinstance(pending1, V41PendingDecode)
    assert runner._in_flight_decodes == 1

    # While step 1 is STILL in-flight, prepare (slot 1) + dispatch step 2 with optimistic seq_len (+6).
    batch2 = DecodeBatch(
        request_ids=["r1"],
        token_ids=torch.tensor([[0]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([11], dtype=torch.int32),  # optimistic anchor=10 (4+6)
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids_by_group=[pages],
        cache_partitions=[0],
    )
    worker.next_outputs.append((0, 0, 6, [13, 14, 15], 15))
    prep2 = executor.prepare_decode(model, batch2, buffer_slot=1)
    pending2 = executor.dispatch_prepared_decode(model, batch2, prep2)
    assert runner._in_flight_decodes == 2
    assert len(worker.submissions) == 2

    # Slot 0 and slot 1 submissions bound distinct Host I/O buffers.
    assert worker.submissions[0][1][0] is not worker.submissions[1][1][0]

    # Complete step 1 on reclaim thread, then step 2.
    worker.events[0].set()
    res1 = executor.reclaim_prepared_decode(pending1)
    assert res1.accepted_token_ids == [[11, 12]]
    assert runner.ledger.owners["r1"].length == 6  # 4 + 2 (actual, not optimistic)
    assert res.dspark.states.get("r1").anchor == 6
    assert res.dspark.states.get("r1").anchor_token == 12

    worker.events[1].set()
    res2 = executor.reclaim_prepared_decode(pending2)
    assert res2.accepted_token_ids == [[13, 14, 15]]
    assert runner.ledger.owners["r1"].length == 9  # 6 + 3
    assert res.dspark.states.get("r1").anchor == 9
    assert res.dspark.states.get("r1").anchor_token == 15
    assert runner._in_flight_decodes == 0

    # Argument tuple is cached per buffer_slot on subsequent steps.
    batch3 = DecodeBatch(
        request_ids=["r1"],
        token_ids=torch.tensor([[0]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([10], dtype=torch.int32),
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids_by_group=[pages],
        cache_partitions=[0],
    )
    prep3 = executor.prepare_decode(model, batch3, buffer_slot=0)
    assert prep3.bound_args is prep1.bound_args


@dataclass
class _StubPending:
    step_id: int
    buffer_slot: int
    request_ids: tuple[str, ...]
    fail: bool = False


class _StubV41ZosExecutor:
    """Minimal V4.1 DSpark ZOS executor for exercising WorkerProcess._pipelined_busy_loop."""

    supports_device_sampling = True
    supports_device_greedy_sampling = True
    device_topk_sampling_k = 0
    supports_device_decode_embedding = True
    supports_async_decode_prepare = True
    supports_async_decode_reclaim = True

    def __init__(self):
        self.lookup_calls = 0
        self.prepared_slots: list[int] = []
        self.dispatched: list[int] = []
        self.reclaimed: list[int] = []
        self.released: list[tuple[str, ...]] = []
        self.fail_on_step: int | None = None
        self.in_flight = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()
        self.step_gate: dict[int, threading.Event] = {}

    def prepared_decode_requires_token(self, prepared) -> bool:
        return False

    def lookup_embeddings(self, model, token_ids):
        self.lookup_calls += 1
        return torch.zeros((len(token_ids), model.config.hidden_size), dtype=torch.bfloat16)

    def prepare_decode(self, model, batch, *, buffer_slot: int = 0):
        self.prepared_slots.append(buffer_slot)
        return SimpleNamespace(buffer_slot=buffer_slot, request_ids=tuple(batch.request_ids))

    def dispatch_prepared_decode(self, model, batch, prepared):
        with self._lock:
            self.in_flight += 1
            self.max_concurrent = max(self.max_concurrent, self.in_flight)
            step_num = len(self.dispatched) + 1
            self.dispatched.append(step_num)
        return _StubPending(
            step_id=step_num,
            buffer_slot=prepared.buffer_slot,
            request_ids=prepared.request_ids,
            fail=(self.fail_on_step == step_num),
        )

    def reclaim_prepared_decode(self, pending: _StubPending) -> DecodeResult:
        gate = self.step_gate.get(pending.step_id)
        if gate is not None:
            gate.wait(timeout=5.0)
        with self._lock:
            self.in_flight -= 1
            self.reclaimed.append(pending.step_id)
        if pending.fail:
            raise RuntimeError(f"injected decode failure at step {pending.step_id}")
        return DecodeResult(
            hidden_states=None,
            logits=None,
            accepted_token_ids=[[2] if pending.step_id == 2 else [11, 12] for _ in pending.request_ids],
            num_draft_tokens=[5 for _ in pending.request_ids],
        )

    def run_prepared_decode(self, model, batch, prepared) -> DecodeResult:
        pending = self.dispatch_prepared_decode(model, batch, prepared)
        return self.reclaim_prepared_decode(pending)

    def release_finished_requests(self, request_ids):
        self.released.append(tuple(request_ids))


def test_v41_zos_pipelined_worker_eos_preemption_error_shutdown():
    runtime = RuntimeConfig(
        page_size=128, max_seq_len=512, max_batch_size=4,
        chip_runtime="host_build_graph", num_speculative_tokens=5,
        kv_cache_groups=_make_cache_groups(dp_size=1, max_seq_len=512, request_slots=4),
    )
    model_cfg = ModelConfig(
        model_id="v41", architecture="DeepseekV41ForCausalLM", vocab_size=64,
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, head_dim=16,
        max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, torch_dtype="bfloat16",
    )
    runtime_model = RuntimeModel(
        config=model_cfg, runtime=runtime,
        embed_tokens=torch.empty((0, 16), dtype=torch.bfloat16),
        final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
        lm_head=torch.empty((0, 16), dtype=torch.bfloat16),
        extra={"family": "deepseek_v41"},
    )
    stub_exec = _StubV41ZosExecutor()
    gate1 = threading.Event()
    stub_exec.step_gate[1] = gate1
    stub_exec.fail_on_step = 3

    worker = object.__new__(WorkerProcess)
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.executor = stub_exec
    worker.model_record = SimpleNamespace(runtime_model=runtime_model)
    worker.input_queue = queue.Queue()
    worker.output_queue = queue.Queue()
    worker._req_cache = {
        "r1": NewRequestData("r1", prompt_token_ids=[1, 2, 3], temperature=0.0, top_p=1.0, top_k=0),
        "r2": NewRequestData("r2", prompt_token_ids=[4, 5, 6], temperature=0.0, top_p=1.0, top_k=0),
    }
    worker._last_tokens = {"r1": [10], "r2": [20]}
    worker._constraint_states = {}
    worker._accepted_output_lengths = {}
    worker._decode_metrics = None
    worker._batch_builder = worker._make_decode_batch

    loop_thread = threading.Thread(target=worker.busy_loop, daemon=True)
    loop_thread.start()

    pages = {"window": [0], "c2a": [0], "c1a": [0]}
    # Step 1 (slot 1) & Step 2 (slot 0): overlapped async decode with placeholder tokens.
    cmd1 = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("r1", last_token=-1, seq_len=4, block_ids=[0],
                                       block_ids_by_group=pages, cache_partition=0)],
        finished_request_ids=[],
        step_id=1,
    )
    cmd2 = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("r1", last_token=-1, seq_len=10, block_ids=[0],
                                       block_ids_by_group=pages, cache_partition=0)],
        finished_request_ids=[],
        step_id=2,
    )
    worker.input_queue.put(encode_command(cmd1))
    worker.input_queue.put(encode_command(cmd2))

    # Release gate1 once both steps have been dispatched concurrently.
    deadline = threading.Event()
    for _ in range(200):
        if len(stub_exec.dispatched) >= 2:
            break
        deadline.wait(0.01)
    assert stub_exec.max_concurrent == 2
    gate1.set()

    r1 = decode_result(worker.output_queue.get(timeout=5.0))
    r2 = decode_result(worker.output_queue.get(timeout=5.0))
    assert r1.error is None and r1.new_tokens == {"r1": [11, 12]}
    assert r2.error is None and r2.new_tokens == {"r1": [2]}  # EOS token
    assert stub_exec.lookup_calls == 0

    # Step 3: release finished "r1" (EOS/preemption) and decode "r2" which injects a device error.
    cmd3 = StepCommand(
        new_requests=[],
        prefill_requests=[],
        decode_requests=[DecodeRequest("r2", last_token=-1, seq_len=4, block_ids=[0],
                                       block_ids_by_group=pages, cache_partition=0)],
        finished_request_ids=["r1"],
        step_id=3,
    )
    worker.input_queue.put(encode_command(cmd3))
    rel = decode_result(worker.output_queue.get(timeout=5.0))
    assert getattr(rel, "request_ids", None) == ["r1"]
    r3 = decode_result(worker.output_queue.get(timeout=5.0))
    assert r3.error is not None and "injected decode failure" in r3.error
    assert ("r1",) in stub_exec.released

    # Clean shutdown after error (no leaked slot semaphores or hung threads).
    worker.input_queue.put(encode_command(ShutdownCommand()))
    loop_thread.join(timeout=5.0)
    assert not loop_thread.is_alive()
