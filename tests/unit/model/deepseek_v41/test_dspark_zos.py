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

import os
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


@pytest.mark.parametrize("k", range(1, 8))
def test_dspark_host_state_engram_history_init_and_reset(monkeypatch, k):
    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", str(k))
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

    # Per-step Host I/O buffers are distinct across slots 0 and 1, and slot 0
    # never aliases resident state or top-level cache tables mutated by reset_request().
    assert slot0.slot_ids is not slot1.slot_ids
    assert slot0.generations is not slot1.generations
    assert slot0.slot_ids is not resources.state.slot_ids
    assert slot0.generations is not resources.state.generations
    for key in ("target_window", "target_c2a", "target_c1a", "draft"):
        assert slot0.cache_tables[key] is not slot1.cache_tables[key]
        assert slot0.cache_tables[key] is not resources.cache_tables[key]
    for key in (
        "active_widths", "accepted_ids", "accepted_counts", "last_sampled",
        "state_block_table", "attention_num_tokens", "moe_num_tokens",
        "sampling_temperatures", "sampling_top_ps", "sampling_seeds",
    ):
        assert slot0.workspace[key] is not slot1.workspace[key]
        assert slot0.workspace[key] is not resources.decode_workspace[key]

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
            num_speculative_tokens=3,
            enable_prefix_cache=False,
            async_scheduling=True,
        ),
        cache,
    )
    ledger = RequestLedger(max_requests=2, max_seq_len=640, partitions=1, sliding_groups=("window",))

    # Prompt ends at 380 (page 2, offset 124), right before page 3 (384) which wraps 3 % 3 == 0.
    prompt = list(range(380))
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
    assert ledger.owners["a"].length == 380

    # Schedule decode step 1 (covers 380..383, page 2) and step 2 (optimistic 384..387, page 3 -> wraps slot 0).
    out1 = scheduler.schedule()
    scheduler.advance_after_schedule(out1)
    out2 = scheduler.schedule()
    scheduler.advance_after_schedule(out2)

    s1_a = next(s for s in out1.scheduled_requests if s.request.request_id == "a")
    s2_a = next(s for s in out2.scheduled_requests if s.request.request_id == "a")
    assert s1_a.num_computed_tokens == 380
    assert s2_a.num_computed_tokens == 384  # Optimistic +4 crossed 384 boundary.

    step1 = ledger.begin_decode(
        [("a", 0, s1_a.num_computed_tokens, 0, s1_a.block_ids_by_group)],
        drafts={"a": (0,) * 3},
        max_in_flight=2,
        optimistic=True,
    )
    step2 = ledger.begin_decode(
        [("a", 0, s2_a.num_computed_tokens, 0, s2_a.block_ids_by_group)],
        drafts={"a": (0,) * 3},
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

    # FIFO commit advances owner.length by actual accepted counts (2 then 4), not optimistic +4.
    ledger.commit(step1, accepted_counts=[2])
    assert ledger.owners["a"].length == 382
    assert ledger.in_flight == (step2,)
    ledger.commit(step2, accepted_counts=[4])
    assert ledger.owners["a"].length == 386
    assert ledger.in_flight == ()


class _FakeHandle:
    def __init__(self, release_event: threading.Event, callback=None, error: BaseException | None = None):
        self._release = release_event
        self._callback = callback
        self._error = error

    def result(self):
        if not self._release.wait(timeout=5.0):
            raise TimeoutError("timed out waiting for fake handle release gate")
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


def _make_fake_v41_runner_and_executor(dp_size: int = 4, max_seq_len: int = 512, *, k: int = 3):
    groups = _make_cache_groups(dp_size=dp_size, max_seq_len=max_seq_len, request_slots=4)
    layout = DSparkResourceLayout(dp_size=dp_size, max_seq_len=max_seq_len, vocab_size=128)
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
    res.dspark_programs = {"decode": SimpleNamespace(compiled="fake_dspark_decode")}
    res.dspark_param_names = {
        "decode": (
            "slot_ids", "generations",
            "accepted_counts", "accepted_ids", "last_sampled", "active_widths",
            "target_window_table", "target_c2a_table", "target_c1a_table", "draft_table",
            "state_block_table", "attention_num_tokens", "moe_num_tokens",
            "sampling_temperatures", "sampling_top_ps", "sampling_seeds",
            "mtp_token_ids_pool", "mtp_confidence_pool",
            "mtp_logprobs_index_pool", "mtp_logprobs_pool",
        )
    }
    res._dspark_decode_arg_cache = {}
    res._dspark_decode_arg_cache_key = None
    res._first_dispatches = set()
    res.ledger = None
    res._build_dspark_target_model = lambda resources, *, slot_buffers=None: {
        "embedding_weight": res.dspark_embedding.tensor,
        "attention_num_tokens": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["attention_num_tokens"],
        "moe_num_tokens": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["moe_num_tokens"],
        "state_block_table": (slot_buffers.workspace if slot_buffers else resources.decode_workspace)["state_block_table"],
    }

    runtime = RuntimeConfig(
        page_size=128, max_seq_len=max_seq_len, max_batch_size=dp_size * 4,
        chip_runtime="host_build_graph", num_speculative_tokens=k,
        kv_cache_groups=groups,
    )
    bindings = SimpleNamespace(
        cache_groups=groups,
        require=lambda _placement: None,
        wait=lambda _r: None,
        close=lambda _r: None,
        reset_request=lambda r, k, _o: None,
    )
    plan = SimpleNamespace(placement=SimpleNamespace(dp_size=dp_size, ep_size=dp_size, tp_size=1), layers=())
    runner = V41ModelRunner(plan, bindings, device_ids=range(dp_size), runtime=runtime)
    runner.resources = res
    runner.num_pages = 16
    runner.ledger = RequestLedger(
        max_requests=4, max_seq_len=max_seq_len, partitions=dp_size, sliding_groups=("window",),
    )
    res.ledger = runner.ledger

    executor = DeepSeekV41PyptoExecutor(device_ids=tuple(range(dp_size)))
    executor.runners["v41"] = runner

    model_cfg = ModelConfig(
        model_id="v41", architecture="DeepseekV41ForCausalLM", vocab_size=128,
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
    worker.next_outputs.append((0, 0, 4, [11, 12], 12))
    prep1 = executor.prepare_decode(model, batch1, buffer_slot=0)
    assert isinstance(prep1, V41PreparedDecode)
    assert executor.prepared_decode_requires_token(prep1) is False
    # Compact sampling params staged per request (shape [world, DECODE_BATCH]).
    slot0_ws = res.dspark_host_resources.decode_slot(0).workspace
    assert slot0_ws["sampling_temperatures"].shape == (4, 16)
    assert slot0_ws["sampling_seeds"].dtype == torch.int64
    assert torch.isclose(slot0_ws["sampling_temperatures"][0, 0], torch.tensor(0.7))
    assert torch.isclose(slot0_ws["sampling_temperatures"][0, 1], torch.tensor(1e-5))
    assert torch.isclose(slot0_ws["sampling_top_ps"][0, 0], torch.tensor(0.9))
    assert int(slot0_ws["sampling_seeds"][0, 0]) == 7

    pending1 = executor.dispatch_prepared_decode(model, batch1, prep1)
    assert isinstance(pending1, V41PendingDecode)
    assert runner._in_flight_decodes == 1

    # While step 1 is STILL in-flight, prepare (slot 1) + dispatch step 2 with optimistic seq_len (+4).
    batch2 = DecodeBatch(
        request_ids=["r1"],
        token_ids=torch.tensor([[0]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([9], dtype=torch.int32),  # optimistic anchor=8 (4+4)
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids_by_group=[pages],
        cache_partitions=[0],
    )
    worker.next_outputs.append((0, 0, 4, [13, 14, 15], 15))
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
    assert res.ledger.owners["r1"].length == 6
    assert res.ledger.owners["r1"].anchor_token == 12

    worker.events[1].set()
    res2 = executor.reclaim_prepared_decode(pending2)
    assert res2.accepted_token_ids == [[13, 14, 15]]
    assert runner.ledger.owners["r1"].length == 9  # 6 + 3
    assert res.ledger.owners["r1"].length == 9
    assert res.ledger.owners["r1"].anchor_token == 15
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

    def __init__(self, k: int):
        self.k = k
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
        if gate is not None and not gate.wait(timeout=5.0):
            raise TimeoutError(f"timed out waiting for stub reclaim gate at step {pending.step_id}")
        with self._lock:
            self.in_flight -= 1
            self.reclaimed.append(pending.step_id)
        if pending.fail:
            raise RuntimeError(f"injected decode failure at step {pending.step_id}")
        return DecodeResult(
            hidden_states=None,
            logits=None,
            accepted_token_ids=[[2] if pending.step_id == 2 else [11, 12] for _ in pending.request_ids],
            num_draft_tokens=[self.k for _ in pending.request_ids],
        )

    def run_prepared_decode(self, model, batch, prepared) -> DecodeResult:
        pending = self.dispatch_prepared_decode(model, batch, prepared)
        return self.reclaim_prepared_decode(pending)

    def release_finished_requests(self, request_ids):
        self.released.append(tuple(request_ids))


@pytest.mark.parametrize("k", range(1, 8))
def test_v41_zos_pipelined_worker_eos_preemption_error_shutdown(monkeypatch, k):
    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", str(k))
    runtime = RuntimeConfig(
        page_size=128, max_seq_len=512, max_batch_size=4,
        chip_runtime="host_build_graph", num_speculative_tokens=k,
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
    stub_exec = _StubV41ZosExecutor(k)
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
        decode_requests=[DecodeRequest("r1", last_token=-1, seq_len=4 + k + 1, block_ids=[0],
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
    assert r1.num_draft_tokens == r2.num_draft_tokens == {"r1": k}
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


def _make_zos_runner(*, max_seq_len: int = 512, prompt_len: int = 4, k: int = 3):
    _executor, runner, _res, worker, model = _make_fake_v41_runner_and_executor(
        dp_size=4, max_seq_len=max_seq_len, k=k,
    )
    num_pages = (prompt_len + 127) // 128
    pages = {
        "window": list(range(min(num_pages, 3))),
        "c2a": list(range(num_pages)),
        "c1a": list(range(num_pages)),
    }
    prefill = runner.ledger.begin_prefill([("a", 0, 0, [1] * prompt_len, prompt_len, pages)])
    runner.ledger.commit(prefill)
    runner.finalize_prefill(["a"], [10])
    return runner, model, worker


def _make_decode_batch(request_id: str, *, seq_len: int, pages: list[dict[str, list[int]]]):
    return DecodeBatch(
        request_ids=[request_id],
        token_ids=torch.tensor([[0]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0, top_k=0)],
        block_ids_by_group=pages,
        cache_partitions=[0],
    )


def test_dspark_resource_layout_rejects_mismatched_engram_history():
    with pytest.raises(ValueError, match="engram_history must be 3"):
        DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=64, engram_history=4)


def test_rebase_reuses_only_covered_prepared_page_tables(monkeypatch):
    from dataclasses import replace
    from pypto_serving.model.deepseek_v41 import npu_runner

    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=4)
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]
    first = _make_decode_batch("a", seq_len=5, pages=pages)
    second = _make_decode_batch("a", seq_len=9, pages=pages)
    worker.next_outputs.append((0, 0, 4, [31, 32], 32))
    pending = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first))
    prepared = runner.prepare_decode(model, second, buffer_slot=1)
    worker.events[0].set()
    runner.reclaim_prepared_decode(pending)
    check = prepared._page_check
    assert not check.covers(prepared.requests, check.groups, [check.ends[0] + 1])
    assert not check.covers(prepared.requests, (), check.ends)
    calls = []
    original = npu_runner.validate_page_tables

    def validate(*args, **kwargs):
        calls.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(npu_runner, "validate_page_tables", validate)
    resolve = runner._resolve_prepared_decode_plan
    requests, _ = resolve(runner.ledger, prepared, optimistic=False)
    assert requests[0][2] == 6
    assert not calls
    resolve(runner.ledger, replace(prepared, _page_check=None), optimistic=False)
    assert len(calls) == 1
    key, partition, start, token, tables = prepared.requests[0]
    bad = ((key, partition, start, token, dict(tables, window=(-1,))),)
    with pytest.raises(ValueError, match="nonnegative"):
        resolve(runner.ledger, replace(prepared, requests=bad), optimistic=False)
    assert len(calls) == 2


def test_v41_zos_successor_rebased_when_predecessor_reclaims_before_dispatch_and_sync_fallback():
    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=4)
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]

    batch1 = _make_decode_batch("a", seq_len=5, pages=pages)
    batch2 = _make_decode_batch("a", seq_len=9, pages=pages)  # optimistic start = 8

    worker.next_outputs.append((0, 0, 4, [31, 32], 32))
    worker.next_outputs.append((0, 0, 4, [41, 42, 43], 43))

    prep1 = runner.prepare_decode(model, batch1, buffer_slot=0)
    pending1 = runner.dispatch_prepared_decode(model, batch1, prep1)

    # Prepare successor while step 1 is in flight (records optimistic start=8).
    prep2 = runner.prepare_decode(model, batch2, buffer_slot=1)

    # Predecessor finishes and commits only 2 tokens (anchor 4 -> 6) BEFORE step 2 dispatches.
    worker.events[0].set()
    res1 = runner.reclaim_prepared_decode(pending1)
    assert res1.accepted_token_ids == [[31, 32]]
    assert runner.ledger.owners["a"].length == 6

    # Dispatching the already-prepared successor rebases start 8 -> 6 cleanly.
    pending2 = runner.dispatch_prepared_decode(model, batch2, prep2)
    worker.events[1].set()
    res2 = runner.reclaim_prepared_decode(pending2)
    assert res2.accepted_token_ids == [[41, 42, 43]]
    assert runner.ledger.owners["a"].length == 9

    # Also verify synchronous fallback (run_prepared_decode) rebases after predecessor reclaims.
    batch3 = _make_decode_batch("a", seq_len=10, pages=pages)  # start = 9
    batch4 = _make_decode_batch("a", seq_len=14, pages=pages)  # optimistic start = 13
    worker.next_outputs.append((0, 0, 4, [51, 52], 52))
    prep3 = runner.prepare_decode(model, batch3, buffer_slot=0)
    pending3 = runner.dispatch_prepared_decode(model, batch3, prep3)
    prep4 = runner.prepare_decode(model, batch4, buffer_slot=1)
    worker.events[2].set()
    runner.reclaim_prepared_decode(pending3)
    assert runner.ledger.owners["a"].length == 11

    def _run_sync(_compiled, *args, config=None):
        args[2][0, 0] = 2
        args[3][0, 0, :2] = torch.tensor([61, 62], dtype=torch.int32)
        args[4][0, 0] = 62
        args[5][0, 0] = 4

    worker.run = _run_sync
    res4 = runner.run_prepared_decode(model, batch4, prep4)
    assert res4.accepted_token_ids == [[61, 62]]
    assert runner.ledger.owners["a"].length == 13


def test_v41_zos_boundary_decode_span_matches_device_width_and_validates_before_dspark_commit():
    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=505)
    pages = [{"window": [0, 1, 2], "c2a": [0, 1, 2, 3], "c1a": [0, 1, 2, 3]}]

    batch1 = _make_decode_batch("a", seq_len=506, pages=pages)  # start = 505
    batch2 = _make_decode_batch("a", seq_len=510, pages=pages)  # optimistic start = 509

    # Step 1 accepts only 1 token (device anchor 505 -> 506, where 3 drafts fit in 512).
    # Step 2 runs on device at anchor 506 with active width 4 and accepts 2 tokens (506 -> 508).
    worker.next_outputs.append((0, 0, 4, [71], 71))
    worker.next_outputs.append((0, 0, 4, [72, 73], 73))

    prep1 = runner.prepare_decode(model, batch1, buffer_slot=0)
    pending1 = runner.dispatch_prepared_decode(model, batch1, prep1)
    prep2 = runner.prepare_decode(model, batch2, buffer_slot=1)
    assert len(prep2.planned_drafts["a"]) == 3

    pending2 = runner.dispatch_prepared_decode(model, batch2, prep2)
    worker.events[0].set()
    res1 = runner.reclaim_prepared_decode(pending1)
    assert res1.accepted_token_ids == [[71]]
    worker.events[1].set()
    res2 = runner.reclaim_prepared_decode(pending2)
    assert res2.accepted_token_ids == [[72, 73]]
    assert runner.ledger.owners["a"].length == 508

    # Verify ledger validation rejects out-of-span counts BEFORE DSpark state advances.
    runner2, model2, worker2 = _make_zos_runner(max_seq_len=512, prompt_len=509)
    batch_edge = _make_decode_batch("a", seq_len=510, pages=pages)  # start=509, 509+3>=512 -> 0 drafts
    prep_edge = runner2.prepare_decode(model2, batch_edge, buffer_slot=0)
    assert len(prep_edge.planned_drafts["a"]) == 0
    worker2.next_outputs.append((0, 0, 2, [81, 82], 82))
    pending_edge = runner2.dispatch_prepared_decode(model2, batch_edge, prep_edge)
    worker2.events[0].set()
    from pypto_serving.config.types import ExecutorFatalError

    state_before = runner2.ledger.owners["a"]
    anchor_before = state_before.length
    with pytest.raises(ExecutorFatalError, match="accepted counts must fit") as exc_info:
        runner2.reclaim_prepared_decode(pending_edge)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert state_before.length == anchor_before
    assert "a" not in runner2.ledger.owners


def test_v41_zos_ledger_commit_is_atomic_on_capacity_error():
    ledger = RequestLedger(max_requests=4, max_seq_len=512, partitions=1, sliding_groups=("window",))
    pages_a = {"window": (0,), "c2a": (0,), "c1a": (0,)}
    pages_b = {"window": (1, 2, 3, 4), "c2a": (1, 2, 3, 4), "c1a": (1, 2, 3, 4)}
    prefill = ledger.begin_prefill([
        ("a", 0, 0, (1, 2, 3, 4), 4, pages_a),
        ("b", 0, 0, (1,) * 510, 510, pages_b),
    ])
    ledger.commit(prefill)
    step1 = ledger.begin_decode(
        [("a", 0, 4, 10, pages_a), ("b", 0, 510, 20, pages_b)],
        drafts={"a": (0,) * 5, "b": (0,)},
        max_in_flight=2,
        optimistic=True,
    )
    # Request "b" would reach 510 + 3 = 513 > 512, but even a valid count of 2 for "b"
    # after artificially setting owner length to 511 must not mutate "a".
    ledger.owners["b"].length = 511
    with pytest.raises(ValueError, match="exceeds sequence capacity"):
        ledger.commit(step1, accepted_counts=[2, 2])
    # Owner "a" must remain untouched at 4 and step1 must remain at head.
    assert ledger.owners["a"].length == 4
    assert ledger.in_flight == (step1,)


def test_v41_zos_ledger_abort_releases_unreferenced_request_immediately():
    ledger = RequestLedger(max_requests=4, max_seq_len=512, partitions=1, sliding_groups=("window",))
    pages_a = {"window": (0,), "c2a": (0,), "c1a": (0,)}
    pages_b = {"window": (1,), "c2a": (1,), "c1a": (1,)}
    prefill = ledger.begin_prefill([
        ("a", 0, 0, (1, 2, 3, 4), 4, pages_a),
        ("b", 0, 0, (5, 6, 7, 8), 4, pages_b),
    ])
    ledger.commit(prefill)
    step1 = ledger.begin_decode(
        [("a", 0, 4, 10, pages_a)], drafts={"a": (0,) * 5}, max_in_flight=2, optimistic=True,
    )
    step2 = ledger.begin_decode(
        [("a", 0, 10, 11, pages_a), ("b", 0, 4, 12, pages_b)],
        drafts={"a": (0,) * 5, "b": (0,) * 5},
        max_in_flight=2,
        optimistic=True,
    )
    reset_keys = []
    ledger.abort(step2, lambda key, owner: reset_keys.append(key))
    assert reset_keys == ["b"]
    assert "b" not in ledger.owners
    assert "a" in ledger.owners
    assert ledger.poisoned is True

    # Verify abort removes by object identity when two queued steps are value-equal.
    ledger2 = RequestLedger(max_requests=4, max_seq_len=512, partitions=1, sliding_groups=("window",))
    pf = ledger2.begin_prefill([("a", 0, 0, (1, 2, 3, 4), 4, pages_a)])
    ledger2.commit(pf)
    s1 = ledger2.begin_decode([("a", 0, 4, 10, pages_a)], drafts={"a": (0,) * 5}, max_in_flight=2, optimistic=True)
    s2 = ledger2.begin_decode([("a", 0, 4, 10, pages_a)], drafts={"a": (0,) * 5}, max_in_flight=2, optimistic=True)
    assert s1 == s2 and s1 is not s2
    ledger2.abort(s2, lambda _k, _o: None)
    assert len(ledger2.in_flight) == 1 and ledger2.in_flight[0] is s1


def test_v41_zos_executor_reclaim_routes_by_model_id_with_multiple_runners():
    from pypto_serving.model.deepseek_v41.npu_executor import DeepSeekV41PyptoExecutor

    executor = DeepSeekV41PyptoExecutor.__new__(DeepSeekV41PyptoExecutor)
    calls = []

    class _DummyRunner:
        def __init__(self, tag):
            self.tag = tag
            self.supports_async_decode_reclaim = True

        def reclaim_prepared_decode(self, pending):
            calls.append((self.tag, pending))
            return DecodeResult(hidden_states=None, logits=None, accepted_token_ids=[[1]], num_draft_tokens=[5])

    executor.runners = {"m1": _DummyRunner("m1"), "m2": _DummyRunner("m2")}
    assert executor.supports_async_decode_reclaim is True
    pending = SimpleNamespace(model_id="m2")
    result = executor.reclaim_prepared_decode(pending)
    assert result.accepted_token_ids == [[1]]
    assert calls == [("m2", pending)]


def test_v41_zos_submit_preserves_handle_when_first_dispatch_logging_fails():
    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=4)
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]
    batch = _make_decode_batch("a", seq_len=5, pages=pages)
    worker.next_outputs.append((0, 0, 4, [91, 92], 92))

    def _boom(_label):
        raise RuntimeError("logging failure")

    runner.resources._record_first_dispatch = _boom
    prep = runner.prepare_decode(model, batch, buffer_slot=0)
    pending = runner.dispatch_prepared_decode(model, batch, prep)
    worker.events[0].set()
    result = runner.reclaim_prepared_decode(pending)
    assert result.accepted_token_ids == [[91, 92]]


def test_v41_zos_async_engine_disables_async_when_speculative_worker_lacks_prepare():
    import asyncio
    from pypto_serving.serving.engine.async_engine import EngineConfig, ReplicaEngineCore

    runtime = RuntimeConfig(
        page_size=128,
        max_seq_len=512,
        max_batch_size=4,
        num_speculative_tokens=3,
        kv_cache_groups=_make_cache_groups(dp_size=1, max_seq_len=512, request_slots=4),
    )
    cfg = EngineConfig(
        model_id="v41",
        model_dir="/tmp/unused",
        executor_cls="PyptoDeepSeekV41Executor",
        runtime_config=runtime,
        enable_prefix_cache=False,
        async_scheduling=None,
    )

    class _DummyProcess:
        def is_alive(self):
            return True

    def _fake_worker_factory(config, **_kwargs):
        ready = threading.Event()
        ready.set()
        # [num_pages, window, c2a, c1a, supports_async_decode_prepare=0]
        cap = [8, 8, 8, 8, 0]
        return _DummyProcess(), queue.Queue(), queue.Queue(), queue.Queue(), ready, cap

    engine = ReplicaEngineCore(
        config=cfg,
        tokenizer=SimpleNamespace(eos_token_id=2),
        worker_factory=_fake_worker_factory,
    )
    assert engine._async_scheduling is True
    assert engine._max_in_flight == 2

    async def _run():
        await engine.start()
        try:
            assert engine._async_scheduling is False
            assert engine._max_in_flight == 1
            assert engine.scheduler.config.async_scheduling is False
        finally:
            engine._running = False
            if engine._loop_task is not None:
                engine._loop_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await engine._loop_task

    asyncio.run(_run())


def test_v41_packed_qkv_layer_mapping_and_abi():
    from pypto_serving.model.common.weights.nz import pack_nz
    from pypto_serving.model.deepseek_v41.dspark_resources import _DRAFT_MODEL_KEYS
    from pypto_serving.model.deepseek_v41.dspark_weights import _PACKED_LAYER_NAMES
    from pypto_serving.model.deepseek_v41.weight_loader import (
        _ATTENTION,
        _DECODE_WEIGHT_FIELDS,
        _MOE,
        _PREFILL_WEIGHT_FIELDS,
        DecodeWeightBank,
        DecodeWeightLayout,
        bind_decode_layer_weights,
    )
    from pypto_serving.model.deepseek_v41.weight_spec import pack_mx_scale

    layout = DecodeWeightLayout(layers=40, kv_sources=4, index_sources=8, c2a_sources=3, world=4)
    assert layout.slots("wqkv") == 32
    assert layout.slots("wqkv_indexed") == 8
    DecodeWeightBank.validate_abi(_DECODE_WEIGHT_FIELDS)
    DecodeWeightBank.validate_abi(_PREFILL_WEIGHT_FIELDS)
    assert "wqkv" in _DRAFT_MODEL_KEYS and "wkv" in _DRAFT_MODEL_KEYS and "wq_a" not in _DRAFT_MODEL_KEYS
    assert "wqkv" in _PACKED_LAYER_NAMES and "wkv" in _PACKED_LAYER_NAMES and "wq_a" not in _PACKED_LAYER_NAMES

    # Verify bind_decode_layer_weights routes ordinary layers to wqkv and index sources to wqkv_indexed.
    index_sources = (2, 8, 14, 20, 24, 28, 32, 36)
    kv_sources = (2, 8, 14, 20)
    c2a_sources = (2, 8, 14)

    def _dummy_attn(world=2, indexed=False):
        wq_a = torch.stack([pack_nz(torch.zeros((32, 32), dtype=torch.float8_e4m3fn)) for _ in range(world)])
        wq_a_scale = torch.stack([
            pack_mx_scale(torch.ones((2, 32), dtype=torch.uint8)).view(torch.float8_e8m0fnu)
            for _ in range(world)
        ])
        wq_b = torch.stack([pack_nz(torch.zeros((32, 32), dtype=torch.float8_e4m3fn)) for _ in range(world)])
        wq_b_scale = torch.stack([
            pack_mx_scale(torch.ones((2, 32), dtype=torch.uint8)).view(torch.float8_e8m0fnu)
            for _ in range(world)
        ])
        wkv = torch.stack([pack_nz(torch.zeros((32, 32), dtype=torch.float8_e4m3fn)) for _ in range(world)])
        wkv_scale = torch.stack([
            pack_mx_scale(torch.ones((2, 32), dtype=torch.uint8)).view(torch.float8_e8m0fnu)
            for _ in range(world)
        ])
        attn = {source: torch.zeros((world, 4)) for source in _ATTENTION.values()}
        attn.update(
            wq_a=wq_a, wq_a_scale=wq_a_scale, q_norm_weight=torch.ones((world, 32), dtype=torch.bfloat16),
            wq_b=wq_b, wq_b_scale=wq_b_scale, wkv=wkv, wkv_scale=wkv_scale,
        )
        if indexed:
            attn.update(
                compressor_norm_weight=torch.zeros((world, 32)),
                compressor_wkv=torch.zeros((world, 4)),
                compressor_wgate=torch.zeros((world, 4)),
                index_wk=torch.zeros((world, 4)),
                index_norm_weight=torch.zeros((world, 4)),
                index_wq_b=wq_b,
                index_wq_b_scale=wq_b_scale,
                index_weights_proj=torch.zeros((world, 4)),
            )
        return attn

    moe = {source: torch.zeros((2, 4)) for source in _MOE.values()}
    slices_l3 = bind_decode_layer_weights(
        SimpleNamespace(layer_id=3, mode="c2a_reuse"), _dummy_attn(), moe,
        kv_sources=kv_sources, index_sources=index_sources, c2a_sources=c2a_sources,
    )
    qkv_l3 = [s for s in slices_l3 if s.name == "wqkv"]
    assert len(qkv_l3) == 1 and qkv_l3[0].slot == 2 and qkv_l3[0].value.dtype == torch.uint8

    slices_l2 = bind_decode_layer_weights(
        SimpleNamespace(layer_id=2, mode="c2a_full"), _dummy_attn(indexed=True), moe,
        kv_sources=kv_sources, index_sources=index_sources, c2a_sources=c2a_sources,
    )
    qkv_l2 = [s for s in slices_l2 if s.name == "wqkv_indexed"]
    assert len(qkv_l2) == 1 and qkv_l2[0].slot == 0 and qkv_l2[0].value.dtype == torch.uint8


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("invalid", ["rows", "width", "dtype", "device", "ndim", "nan", "inf"])
def test_full_prefill_rejects_invalid_embeddings_before_staging(tp, invalid):
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    ledger = RequestLedger(max_requests=1, max_seq_len=128, partitions=1, sliding_groups=("window",))
    pages = {name: (0,) for name in ("window", "c2a", "c1a")}
    step = ledger.begin_prefill([("r", 0, 0, (1, 2), 2, pages)])
    host = object.__new__(PrefillMetadataResources)
    host.full_hidden_size = 16
    host.topology = SegmentTopology(dp=4 // tp, tp=tp, local_capacity=128)
    host.stage = lambda *_: pytest.fail("invalid embeddings reached metadata and Engram staging")
    embeddings = torch.zeros((2, 16), dtype=torch.bfloat16)
    if invalid == "rows":
        embeddings = embeddings[:1]
    elif invalid == "width":
        embeddings = embeddings[:, :8]
    elif invalid == "dtype":
        embeddings = embeddings.float()
    elif invalid == "device":
        embeddings = embeddings.to("meta")
    elif invalid == "ndim":
        embeddings = embeddings.flatten()
    else:
        embeddings[0, 0] = float(invalid)
    with pytest.raises(ValueError, match="embedding"):
        host.stage_full(step, embeddings)


def test_v41_prefill_stage_full_history_and_main_plans(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_PREFILL_SHAPE_BUCKETING", "0")
    from pypto_serving.model.deepseek_v41.npu_runner import PrefillMetadataResources, SegmentTopology

    topo = SegmentTopology(dp=4, tp=1, local_capacity=256)
    rope = (torch.ones(512, 32, dtype=torch.float32), torch.zeros(512, 32, dtype=torch.float32))
    meta = PrefillMetadataResources(
        topo, max_seq_len=512, max_requests=4, window_pages=16, c2a_pages=16, c1a_pages=16,
        rope_tables=rope, compressed_rope_tables=rope, full_hidden_size=16,
        dspark_prefill=True, bounded_decoder_replay=True,
    )
    full_args = meta.full_arguments()
    assert {"history_slots", "main_slots", "main_map"}.issubset(full_args)
    assert "window_restore_slots" not in full_args

    ledger = RequestLedger(max_requests=4, max_seq_len=512, partitions=4, sliding_groups=("window",))
    for name, view in meta.dynamic_full_arguments().items():
        assert full_args[name] is view
        assert view.shape[-1] == 1
    pages = {"window": (0, 1, 2), "c2a": (5, 2, 9), "c1a": (5, 2, 9)}
    step1 = ledger.begin_prefill([("r1", 0, 0, tuple(range(200)), 360, pages)])
    meta.stage_full(step1, torch.zeros((200, 16), dtype=torch.bfloat16))
    first = meta.dynamic_full_arguments()
    assert first["c1a_index_block_table"][0, 0].tolist() == [5, 2]
    assert first["main_map"].shape[-1] == 768
    ledger.commit(step1)

    step2 = ledger.begin_prefill([("r1", 0, 200, tuple(range(160)), 360, pages)])
    meta.stage_full(step2, torch.zeros((160, 16), dtype=torch.bfloat16))
    dyn = meta.dynamic_full_arguments()
    for name in ("c1a_index_block_table", "c2a_index_block_table"):
        assert dyn[name].is_contiguous()
        assert dyn[name][0, 0].tolist() == [5, 2, 9]
        assert (dyn[name][1:] == -1).all()
    assert dyn["main_map"].shape[-1] == 1280
    for name, view in dyn.items():
        assert meta.full_arguments()[name] is view
    for family, (page_rows, count) in enumerate(((64, 180), (128, 360))):
        physical = [page * page_rows + offset for page in (5, 2, 9) for offset in range(page_rows)][:count]
        slots = dyn["main_slots"][0, 0, family]
        assert slots[:count].tolist() == physical
        assert (slots[count:] == -1).all()
        inverse = torch.full_like(dyn["main_map"][0, 0, family], -1)
        inverse[physical] = torch.arange(count, dtype=inverse.dtype)
        assert torch.equal(dyn["main_map"][0, 0, family], inverse)
    assert (dyn["main_map"][1:] == -1).all()
    assert dyn["history_slots"].shape == (4, 2, 127)
    assert dyn["main_slots"].shape == (4, 2, 2, 360)
    assert (dyn["history_slots"][0, 0] >= 0).all()
    # Tail-only SWA store for encoder (160 tokens -> first 32 are -1, last 128 are >= 0).
    ws = meta.fields["full_window_slots"][0, 0]
    assert (ws[:32] == -1).all() and (ws[32:160] >= 0).all() and (ws[160:] == -1).all()


def test_v41_zos_prepare_ahead_of_dispatch_then_partial_reclaim():
    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=4)
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]
    first = _make_decode_batch("a", seq_len=5, pages=pages)
    second = _make_decode_batch("a", seq_len=9, pages=pages)
    ticket1 = runner.prepare_decode(model, first, buffer_slot=0)
    ticket2 = runner.prepare_decode(model, second, buffer_slot=1)
    assert "a" not in ticket2.predecessor_upper_bounds

    worker.next_outputs.append((0, 0, 4, [31, 32], 32))
    pending = runner.dispatch_prepared_decode(model, first, ticket1)
    worker.events[0].set()
    runner.reclaim_prepared_decode(pending)
    assert runner.ledger.owners["a"].length == 6

    beyond = _make_decode_batch("a", seq_len=10, pages=pages)
    with pytest.raises(ValueError, match="committed position"):
        runner.dispatch_prepared_decode(model, beyond, runner.prepare_decode(model, beyond, buffer_slot=0))

    worker.next_outputs.append((0, 0, 4, [41, 42, 43], 43))
    pending = runner.dispatch_prepared_decode(model, second, ticket2)
    assert pending.step.requests[0].start == 6
    worker.events[1].set()
    runner.reclaim_prepared_decode(pending)
    assert runner.ledger.owners["a"].length == 9


def test_v41_zos_successor_rebased_when_predecessor_commits_before_prepare():
    runner, model, worker = _make_zos_runner(max_seq_len=512, prompt_len=4)
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]

    batch1 = _make_decode_batch("a", seq_len=5, pages=pages)   # start = 4
    batch2 = _make_decode_batch("a", seq_len=9, pages=pages)   # optimistic start = 8

    worker.next_outputs.append((0, 0, 4, [31, 32, 33], 33))
    worker.next_outputs.append((0, 0, 4, [41, 42], 42))

    # Predecessor dispatches AND commits partial acceptance (4 -> 7) BEFORE successor prepare_decode runs.
    prep1 = runner.prepare_decode(model, batch1, buffer_slot=0)
    pending1 = runner.dispatch_prepared_decode(model, batch1, prep1)
    worker.events[0].set()
    res1 = runner.reclaim_prepared_decode(pending1)
    assert res1.accepted_token_ids == [[31, 32, 33]]
    assert runner.ledger.owners["a"].length == 7
    assert runner.ledger.in_flight == ()

    # Now prepare_decode runs for optimistic start=10 (<= committed upper bound 10) and dispatches cleanly.
    prep2 = runner.prepare_decode(model, batch2, buffer_slot=1)
    pending2 = runner.dispatch_prepared_decode(model, batch2, prep2)
    worker.events[1].set()
    res2 = runner.reclaim_prepared_decode(pending2)
    assert res2.accepted_token_ids == [[41, 42]]
    assert runner.ledger.owners["a"].length == 9


def test_v41_vectorized_swa_window_metadata_matches_scalar_reference():
    from pypto_serving.model.deepseek_v41.metadata import prepare_swa_window_metadata
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topology = SegmentTopology(tp=1, dp=2, local_capacity=512)
    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))
    pages0 = {"window": (3, 7, 11), "c2a": (0, 1, 2), "c1a": (0, 1, 2, 3)}
    pages1 = {"window": (2, 5, 9), "c2a": (4, 5, 6), "c1a": (4, 5, 6, 7)}
    step1 = ledger.begin_prefill([
        ("r0", 0, 0, tuple(range(150)), 400, pages0),
        ("r1", 1, 0, tuple(range(64)), 200, pages1),
    ])
    ledger.commit(step1)
    step2 = ledger.begin_prefill([
        ("r0", 0, 150, tuple(range(200)), 400, pages0),
        ("r1", 1, 64, tuple(range(130)), 200, pages1),
    ])

    swa = prepare_swa_window_metadata(step2, topology, cache_pages=32, scratch_base=None)
    for req, row_base in ((step2.requests[0], 0), (step2.requests[1], 0)):
        group = req.partition
        pages = req.pages["window"]
        valid_from = max(0, req.shared_prefix_tokens - 128)
        for local in range(len(req.token_ids)):
            pos = req.start + local
            assert int(swa.positions[group, row_base + local]) == pos
            expected_slot = pages[(pos // 128) % len(pages)] * 128 + (pos % 128)
            assert int(swa.window_slots[group, row_base + local]) == expected_slot
            visible = [
                pages[(p // 128) % len(pages)] * 128 + (p % 128)
                for p in range(max(valid_from, pos - 127), pos + 1)
            ]
            row = swa.window_indices[group, row_base + local]
            assert row[:len(visible)].tolist() == visible
            assert (row[len(visible):] == -1).all()


def test_v41_vectorized_compressed_metadata_matches_scalar_reference():
    from pypto_serving.model.deepseek_v41.metadata import prepare_compressed_metadata
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topology = SegmentTopology(tp=1, dp=2, local_capacity=512)
    ledger = RequestLedger(max_requests=4, max_seq_len=1024, partitions=2, sliding_groups=("window",))
    pages = {"window": (0, 1, 2), "c2a": (5, 9, 13), "c1a": (4, 8, 12, 16)}
    step = ledger.begin_prefill(
        [("r0", 0, 0, tuple(range(260)), 260, pages)],
        prefix_cache_hits={"r0": 128},
    )
    for ratio, group_name in ((2, "c2a"), (1, "c1a")):
        meta = prepare_compressed_metadata(
            step, topology, ratio=ratio, compressed_group=group_name,
            cache_pages=32, max_requests=4, state_blocks=4,
        )
        storage_rows = 128 // ratio
        req = step.requests[0]
        p_list = req.pages[group_name]
        for local, pos in enumerate(range(req.start, req.end)):
            expected = -1
            if (pos + 1) % ratio == 0 and pos >= req.shared_prefix_tokens:
                logical = pos // ratio
                expected = p_list[logical // storage_rows] * storage_rows + logical % storage_rows
            assert int(meta.compressed_slots[0, local]) == expected


def test_v41_prefill_device_embedding_and_host_fallback():
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology(tp=1, dp=4, local_capacity=16)
    cos = torch.zeros((64, 32), dtype=torch.float32)
    sin = torch.zeros((64, 32), dtype=torch.float32)
    meta = PrefillMetadataResources(
        topo, max_seq_len=64, max_requests=4, window_pages=16, c2a_pages=16, c1a_pages=16,
        rope_tables=(cos, sin), compressed_rope_tables=(cos, sin), full_hidden_size=8,
    )
    ledger = RequestLedger(max_requests=4, max_seq_len=64, partitions=2, sliding_groups=("window",))
    pages = {"window": (0, 1), "c2a": (0,), "c1a": (0,)}
    step = ledger.begin_prefill([
        ("r0", 0, 0, (11, 22, 33), 3, pages),
        ("r1", 1, 0, (44, 55), 2, pages),
    ])

    # Device-embedding path (embeddings=None) stages token IDs into full_embedding_ids.
    counts = meta.stage_full(step, None)
    assert counts == (3, 2, 0, 0)
    assert meta.fields["full_embedding_ids"][0, :5].tolist() == [11, 22, 33, 0, 0]
    assert meta.fields["full_embedding_ids"][1, :4].tolist() == [44, 55, 0, 0]

    # Host-embedding path (embeddings provided) packs BF16 rows into full_embedding.
    embs = torch.arange(5 * 8, dtype=torch.bfloat16).reshape(5, 8)
    counts2 = meta.stage_full(step, embs)
    assert counts2 == (3, 2, 0, 0)
    assert torch.equal(meta.fields["full_embedding"][0, :3], embs[:3])
    assert torch.equal(meta.fields["full_embedding"][1, :2], embs[3:5])
    assert (meta.fields["full_embedding"][0, 3:] == 0).all()


def test_v41_prefill_zos_prepare_overlaps_dispatch_and_defers_when_slots_full():
    from types import SimpleNamespace
    from pypto_serving.config.types import PrefillBatch, PrefillResult
    from pypto_serving.model.deepseek_v41.metadata import LayerState, PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.npu_runner import (
        CompositeBindings,
        V41ModelRunner,
    )
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology(tp=1, dp=4, local_capacity=16)
    cos = torch.zeros((64, 32), dtype=torch.float32)
    sin = torch.zeros((64, 32), dtype=torch.float32)
    hosts = tuple(
        PrefillMetadataResources(
            topo, max_seq_len=64, max_requests=1, window_pages=16, c2a_pages=16, c1a_pages=16,
            rope_tables=(cos, sin), compressed_rope_tables=(cos, sin), full_hidden_size=8,
        )
        for _ in range(2)
    )
    submitted: list[int] = []
    ran_slots: list[int] = []

    class _FakeHandle:
        def __init__(self):
            self.done = False

        def result(self):
            self.done = True

    class _FakePrefillResources:
        def __init__(self):
            self.failed = False
            self.closed = False
            self._prefill_fwd = object()
            self.prefill_hosts = hosts
            self.supports_device_prefill_embedding = True
            self._active_slot = 0

        def prefill_host_slot(self, slot=0):
            return self.prefill_hosts[slot]

        def begin_step(self, embeddings, step, *, prefill_slot=0, pre_staged=False):
            self._active_slot = prefill_slot
            if not pre_staged:
                self.prefill_hosts[prefill_slot].stage_full(step, embeddings, None)

        def submit_prefill_fwd(self, step, *, buffer_slot=0):
            submitted.append(buffer_slot)
            return _FakeHandle()

        def run_prefill_fwd(self, step):
            ran_slots.append(self._active_slot)
            return LayerState(torch.zeros(1), torch.zeros(1), "tp_local_token")

        def clear_active_step(self):
            pass

        def release_request(self, key):
            pass

    resources = _FakePrefillResources()
    cache_groups = _make_cache_groups(dp_size=4, max_seq_len=64, request_slots=1)
    bindings = CompositeBindings(
        revision="test",
        allocate=lambda *a, **kw: (resources, 16),
        initialize=lambda emb, step, res: res.begin_step(emb, step),
        prefill_backbone=lambda step, res: res.run_prefill_fwd(step),
        decode_backbone=lambda inp, step, res: None,
        output=lambda state, step, res: PrefillResult(
            last_hidden=None, logits=torch.zeros((len(step.requests), 8), dtype=torch.float32),
        ),
        wait=lambda res: None,
        close=lambda res: None,
        reset_request=lambda res, key, owner: None,
        cache_groups=cache_groups,
        input_layout="tp_local_token",
        output_layout="tp_local_token",
    )
    plan = SimpleNamespace(
        placement=SimpleNamespace(tp_size=1, dp_size=4, ep_size=4),
        weights=SimpleNamespace(config=SimpleNamespace(hidden_size=8, vocab_size=8)),
        layers=(),
    )
    runtime = RuntimeConfig(
        device="cpu", chip_runtime="host_build_graph", page_size=128, max_seq_len=64,
        max_batch_size=4, max_num_batched_tokens=16, kv_cache_groups=cache_groups,
    )
    runner = V41ModelRunner(plan, bindings, device_ids=(0, 1, 2, 3), runtime=runtime)
    runner.preflight()
    model = SimpleNamespace(
        config=SimpleNamespace(model_id="v41", vocab_size=8, hidden_size=8, max_position_embeddings=64),
        handle=None,
    )
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]

    # Chunk 1 (non-terminal) prepared in slot 0 and dispatched asynchronously.
    b1 = PrefillBatch(
        request_ids=["r0"], token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        seq_lens=[4], prompt_lens=[8], chunk_starts=[0], chunk_lens=[4], chunk_offsets=[0],
        block_ids=[[0]], block_ids_by_group=pages, read_block_ids_by_group=[{}],
        cache_partitions=[0], input_embeddings=None,
    )
    p1 = runner.prepare_prefill(model, b1, buffer_slot=0)
    assert p1 is not None and p1.buffer_slot == 0 and p1.device_embedding is True
    pending = runner.dispatch_prepared_prefill(model, b1, p1)
    assert submitted == [0]

    # While slot 0 is in flight, chunk 2 (terminal) prepares cleanly in slot 1.
    b2 = PrefillBatch(
        request_ids=["r0"], token_ids=torch.tensor([5, 6, 7, 0], dtype=torch.int64),
        seq_lens=[8], prompt_lens=[8], chunk_starts=[4], chunk_lens=[4], chunk_offsets=[0],
        block_ids=[[0]], block_ids_by_group=pages, read_block_ids_by_group=[{}],
        cache_partitions=[0], input_embeddings=None,
    )
    p2 = runner.prepare_prefill(model, b2, buffer_slot=1)
    assert p2 is not None and p2.buffer_slot == 1
    runner.reclaim_prepared_prefill(pending)
    res2 = runner.run_prefill_in_slot(model, b2, buffer_slot=1, prepared=p2)
    assert ran_slots == [1]
    assert res2.logits.shape == (1, 8)
    assert runner.ledger.owners["r0"].length == 8

    # CodeRabbit Major #1: with max_requests=1 occupied by r0, prepare_prefill for a new
    # request r1 defers (returns None) instead of raising capacity exhausted so a pending
    # release of r0 on the device lane can free the slot before run_prefill_in_slot.
    b3 = PrefillBatch(
        request_ids=["r1"], token_ids=torch.tensor([2, 3], dtype=torch.int64),
        seq_lens=[2], prompt_lens=[2], chunk_starts=[0], chunk_lens=[2], chunk_offsets=[0],
        block_ids=[[0]], block_ids_by_group=pages, read_block_ids_by_group=[{}],
        cache_partitions=[0], input_embeddings=None,
    )
    assert runner.prepare_prefill(model, b3, buffer_slot=0) is None
    runner.release_finished_requests(["r0"])
    res3 = runner.run_prefill_in_slot(model, b3, buffer_slot=0, prepared=None)
    assert res3.logits.shape == (1, 8)
    assert "r1" in runner.ledger.owners


def test_prefill_ring_heap_4096_budgets_rings_0_and_2():
    from pypto_serving.model.deepseek_v41.npu_runner import prefill_ring_heap

    g = 1 << 30
    assert prefill_ring_heap(1024) == (2 * g, 2 * g, 2 * g, 2 * g)
    assert prefill_ring_heap(2048) == (2 * g, 2 * g, 2 * g, 2 * g)
    assert prefill_ring_heap(4096) == (8 * g, 4 * g, 4 * g, 2 * g)


def test_v41_resident_rope_tables_shared_across_prefill_and_decode(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from pypto_serving.model.deepseek_v41 import resident_resources as rr
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    world, max_seq_len, width = 4, 64, 32
    base_cos = torch.arange(max_seq_len * width, dtype=torch.float32).reshape(max_seq_len, width)
    base_sin = base_cos + 1000.0
    comp_cos = base_cos + 2000.0
    comp_sin = base_cos + 3000.0

    topo = SegmentTopology(dp=world, tp=1, local_capacity=16)
    decode_meta = PrefillMetadataResources(
        topo, max_seq_len=max_seq_len, max_requests=2, window_pages=4, c2a_pages=4, c1a_pages=4,
        rope_tables=(base_cos, base_sin), compressed_rope_tables=(comp_cos, comp_sin),
        allocate_rope_tables=False,
    )
    prefill_slot0 = PrefillMetadataResources(
        topo, max_seq_len=max_seq_len, max_requests=2, window_pages=4, c2a_pages=4, c1a_pages=4,
        rope_tables=(base_cos, base_sin), compressed_rope_tables=(comp_cos, comp_sin),
        full_hidden_size=8, allocate_rope_tables=False,
    )
    # Intentionally allocate host RoPE on slot 1 to verify _build_arguments never overwrites device tensors.
    prefill_slot1 = PrefillMetadataResources(
        topo, max_seq_len=max_seq_len, max_requests=2, window_pages=4, c2a_pages=4, c1a_pages=4,
        rope_tables=(base_cos, base_sin), compressed_rope_tables=(comp_cos, comp_sin),
        full_hidden_size=8, allocate_rope_tables=True,
    )

    assert "full_freqs_cos" not in decode_meta.fields
    assert "full_freqs_sin" not in decode_meta.fields
    assert "qkv_rope_tables" not in decode_meta.fields
    assert "full_freqs_cos" not in prefill_slot0.fields
    assert "qkv_rope_tables" not in prefill_slot0.fields
    assert "freqs_cos" not in prefill_slot0.full_arguments()
    assert "freqs_sin" not in prefill_slot0.full_arguments()

    class _FakeStacked:
        def __init__(self, shape, dtype):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.worker_ids = tuple(range(shape[0]))
            self._backing = [torch.empty(shape[1:], dtype=dtype) for _ in range(shape[0])]
            self.shards = tuple(SimpleNamespace(data_ptr=t.data_ptr) for t in self._backing)

    freed = []

    class _FakeWorker:
        def copy_to(self, dst_ptr, src_ptr, nbytes, *, dst_offset=0, worker_id=0):
            ctypes.memmove(dst_ptr + dst_offset, src_ptr, nbytes)

        def free_stacked_tensor(self, tensor):
            freed.append(tensor)

    monkeypatch.setattr(
        rr, "alloc_device_buffer",
        lambda worker, shape, dtype, stacked=True: _FakeStacked(shape, dtype),
    )
    worker = _FakeWorker()
    rope = rr.ResidentRopeTables(
        worker, world, max_seq_len, decode_meta.tables[""], decode_meta.compressed_tables,
    )
    expected_cos = torch.stack((base_cos, comp_cos), dim=0)
    expected_sin = torch.stack((base_sin, comp_sin), dim=0)
    expected_qkv = torch.stack(
        (torch.cat((base_cos, base_sin), dim=-1), torch.cat((comp_cos, comp_sin), dim=-1)),
        dim=0,
    )
    for rank in range(world):
        assert torch.equal(rope.freqs_cos._backing[rank], expected_cos)
        assert torch.equal(rope.freqs_sin._backing[rank], expected_sin)
        assert torch.equal(rope.qkv_rope_tables._backing[rank], expected_qkv)

    weights = SimpleNamespace(layout_names=(), full=lambda name: None)
    cache = SimpleNamespace(_full={}, prefill_full_views=lambda: {})
    decode_param_names = (
        *rr.DecodeForwardSegment._METADATA.keys(),
        "window_slots", "window_indices",
        "c2a_compressed_slots", "c1a_compressed_slots", "moe_num_tokens",
    )
    decode_param_names = tuple(
        name for name in decode_param_names
        if name in ("qkv_rope_tables", "moe_num_tokens",
                    "window_slots", "window_indices",
                    "c2a_compressed_slots", "c1a_compressed_slots")
        or rr.DecodeForwardSegment._METADATA.get(name) in decode_meta.fields
    )
    decode_args = rr.DecodeForwardSegment.bind_arguments(
        decode_param_names, weights, cache, decode_meta, engram=None, rope=rope,
    )
    assert decode_args["qkv_rope_tables"] is rope.qkv_rope_tables

    final = SimpleNamespace(
        norm_weight=object(),
        head_weight=object(),
        host=SimpleNamespace(
            head_weight=torch.empty((world, 8, 16)),
            logits=torch.empty((world, 16, 16), dtype=torch.float32),
            sampled_ids=torch.empty((world, 16, 8), dtype=torch.int32),
        ),
    )
    prefill_params = (
        *prefill_slot0.full_arguments().keys(),
        "freqs_cos", "freqs_sin",
        "final_norm_weight", "lm_head_weight",
        "hidden_states", "logits", "sampled_ids",
    )
    seg = rr.PrefillForwardSegment(
        worker, SimpleNamespace(compiled=None), prefill_params, {}, topo,
        weights, prefill_slot0, cache, final, engram=None, rope=rope,
    )
    slot0_args = seg._build_arguments()
    slot1_args = seg._build_arguments(metadata=prefill_slot1)
    for args in (slot0_args, slot1_args):
        assert args["freqs_cos"] is rope.freqs_cos
        assert args["freqs_sin"] is rope.freqs_sin
        assert args["initial_pre"] is seg._initial_pre
        assert args["initial_pre"] is not prefill_slot0.fields["full_initial_pre"]
        assert args["initial_pre"] is not prefill_slot1.fields["full_initial_pre"]
    for rank in range(world):
        assert torch.equal(
            seg._initial_pre._backing[rank],
            prefill_slot0.fields["full_initial_pre"][rank],
        )

    seg.close()
    rope.close()
    assert rope.freqs_cos in freed and rope.freqs_sin in freed and rope.qkv_rope_tables in freed
    assert seg._initial_pre in freed


def test_v41_prefill_device_logits_used_for_device_sampling_and_async_chunks():
    from types import SimpleNamespace
    from pypto_serving.config.types import PrefillResult, SamplingParams
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
    from pypto_serving.model.deepseek_v41.resident_resources import (
        V41ResidentResources,
        _SAMPLING_INPUTS,
    )

    device_logits = object()
    host_logits = torch.full((2, 16, 32), 7.0, dtype=torch.float32)
    sampled_ids = torch.full((2, 16, 8), -1, dtype=torch.int32)
    sampled_ids[0, 0, 0] = 19

    recorded = []

    class _FakePrefillSeg:
        def __init__(self):
            self.arguments = {name: object() for name in _SAMPLING_INPUTS}

        def run(self, *, metadata=None, sampling_inputs=None, logits=None):
            recorded.append(("run", logits, sampling_inputs is not None))
            return object()

        def submit(self, *, metadata=None, sampling_inputs=None, logits=None):
            recorded.append(("submit", logits, sampling_inputs is not None))
            return object()

    res = object.__new__(V41ResidentResources)
    res.closed = False
    res._prefill_fwd = _FakePrefillSeg()
    res._first_dispatches = set()
    res._active_prefill_slot = 0
    res.prefill_host = object()
    res.prefill_hosts = (res.prefill_host,)
    res.final = SimpleNamespace(
        device_logits=device_logits,
        host=SimpleNamespace(
            logits=host_logits,
            sampled_ids=sampled_ids,
            sampling_temperatures=torch.zeros((2, 16), dtype=torch.float32),
            sampling_top_ks=torch.zeros((2, 16), dtype=torch.int32),
            sampling_top_ps=torch.zeros((2, 16), dtype=torch.float32),
            sampling_seeds=torch.zeros((2, 16), dtype=torch.int32),
            sampling_positions=torch.zeros((2, 16), dtype=torch.int32),
        ),
    )
    res._output_rows = SimpleNamespace(locations=((0, 0),))

    # 1. Device-sampled prefill passes device_logits and finish_step returns logits=None.
    sampled_step = SimpleNamespace(
        phase="prefill",
        requests=(SimpleNamespace(request_id="r0", end=4),),
        sampling_params={"r0": SamplingParams(temperature=0.0, top_p=1.0)},
        terminal_prefill=(True,),
    )
    res._step = sampled_step
    res.run_prefill_fwd(sampled_step)
    assert recorded[-1] == ("run", device_logits, True)
    assert (host_logits == 7.0).all()
    out = res.finish_step(None, sampled_step)
    assert isinstance(out, PrefillResult)
    assert out.logits is None
    assert out.sampled_token_ids.tolist() == [19]

    # V41ModelRunner._finish_step accepts device-sampled PrefillResult with logits=None.
    runner = object.__new__(V41ModelRunner)
    runner.bindings = SimpleNamespace(output=lambda state, step, resources: out)
    runner.resources = res
    assert runner._finish_step(None, sampled_step) is out

    # 2. Async non-terminal prefill passes device_logits and skips zeroing host_logits.
    async_step = SimpleNamespace(
        phase="prefill",
        requests=(SimpleNamespace(request_id="r0", end=4),),
        sampling_params={},
        terminal_prefill=(False,),
    )
    res._step = async_step
    res.submit_prefill_fwd(async_step, buffer_slot=0)
    assert recorded[-1] == ("submit", device_logits, False)
    assert (host_logits == 7.0).all()

    # 3. Host-logits prefill (no sampling_params) binds host.logits and zeroes it before dispatch.
    res.run_prefill_fwd(async_step)
    assert recorded[-1] == ("run", None, False)
    assert (host_logits == 0.0).all()


def test_v41_stage_full_stage1_matches_stage0_without_duplicate_main_plan_builds():
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology(dp=4, tp=1, local_capacity=256)
    rope = (torch.ones(512, 32, dtype=torch.float32), torch.zeros(512, 32, dtype=torch.float32))
    pages = {"window": (5, 2, 9), "c2a": (5, 2, 9), "c1a": (5, 2, 9)}

    # Unbounded (replay_plan=None): stage 1 copies stage 0 SWA & main plans identically.
    meta_unbounded = PrefillMetadataResources(
        topo, max_seq_len=512, max_requests=4, window_pages=16, c2a_pages=16, c1a_pages=16,
        rope_tables=rope, compressed_rope_tables=rope, full_hidden_size=16,
        bounded_decoder_replay=False, allocate_rope_tables=False,
    )
    ledger = RequestLedger(max_requests=4, max_seq_len=512, partitions=4, sliding_groups=("window",))
    step = ledger.begin_prefill([("r1", 0, 0, tuple(range(200)), 200, pages)])
    meta_unbounded.stage_full(step, None)
    assert torch.equal(
        meta_unbounded.fields["full_window_slots"][:, 1],
        meta_unbounded.fields["full_window_slots"][:, 0],
    )
    assert torch.equal(
        meta_unbounded.fields["full_window_indices"][:, 1],
        meta_unbounded.fields["full_window_indices"][:, 0],
    )
    assert torch.equal(meta_unbounded._history_slots_view[:, 1], meta_unbounded._history_slots_view[:, 0])
    assert torch.equal(meta_unbounded._main_slots_view[:, 1], meta_unbounded._main_slots_view[:, 0])
    assert torch.equal(meta_unbounded._main_map_view[:, 1], meta_unbounded._main_map_view[:, 0])

    # Bounded replay where decoder is active: stage 1 main plan still matches stage 0.
    meta_bounded = PrefillMetadataResources(
        topo, max_seq_len=512, max_requests=4, window_pages=16, c2a_pages=16, c1a_pages=16,
        rope_tables=rope, compressed_rope_tables=rope, full_hidden_size=16,
        bounded_decoder_replay=True, allocate_rope_tables=False,
    )
    meta_bounded.stage_full(step, None)
    assert torch.equal(meta_bounded._main_slots_view[:, 1], meta_bounded._main_slots_view[:, 0])
    assert torch.equal(meta_bounded._main_map_view[:, 1], meta_bounded._main_map_view[:, 0])


def _make_depth2_prefill_runner(*, max_requests: int = 2):
    from types import SimpleNamespace
    from pypto_serving.config.types import PrefillResult
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.npu_runner import CompositeBindings, V41ModelRunner
    from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology(tp=1, dp=4, local_capacity=16)
    cos = torch.zeros((64, 32), dtype=torch.float32)
    sin = torch.zeros((64, 32), dtype=torch.float32)
    hosts = tuple(
        PrefillMetadataResources(
            topo, max_seq_len=64, max_requests=max_requests, window_pages=16, c2a_pages=16, c1a_pages=16,
            rope_tables=(cos, sin), compressed_rope_tables=(cos, sin), full_hidden_size=8,
            allocate_rope_tables=False,
        )
        for _ in range(2)
    )
    handles: list[object] = []
    submitted: list[tuple[int, object]] = []
    reset_calls: list[str] = []
    submit_hook: list[object] = [None]

    class _FakeHandle:
        def __init__(self):
            self.error: BaseException | None = None
            self.done = False

        def result(self):
            if self.error is not None:
                raise self.error
            self.done = True

    class _FakePrefillSeg:
        _uses_device_embedding = True

        def __init__(self):
            self.failed = False

        def submit(self, *, metadata=None, sampling_inputs=None, logits=None, sampled_ids=None):
            hook = submit_hook[0]
            if hook is not None:
                hook(metadata, sampled_ids)
            handle = _FakeHandle()
            handles.append(handle)
            slot = 0 if metadata is hosts[0] else 1
            submitted.append((slot, sampled_ids))
            return handle

    resources = V41ResidentResources.__new__(V41ResidentResources)
    resources.failed = False
    resources.closed = False
    resources._step = None
    resources._active_prefill_steps = {}
    resources._active_prefill_slot = 0
    resources._output_rows = None
    resources._group_counts = None
    resources._prefill_binding = (None,)
    resources._draft_slot_reset = None
    resources.engram_host = None
    resources.prefill_host = hosts[0]
    resources.prefill_hosts = hosts
    resources._prefill_fwd = _FakePrefillSeg()
    resources._first_dispatches = set()
    resources.final = SimpleNamespace(
        device_logits=object(),
        host=SimpleNamespace(
            logits=torch.zeros((4, 8), dtype=torch.float32).share_memory_(),
            logit_row_indices=torch.full((4, max_requests), -1, dtype=torch.int32).share_memory_(),
            sampled_ids=torch.full((4, max_requests), -1, dtype=torch.int32).share_memory_(),
        ),
    )

    cache_groups = _make_cache_groups(dp_size=4, max_seq_len=64, request_slots=max_requests)
    bindings = CompositeBindings(
        revision="test",
        allocate=lambda *a, **kw: (resources, 16),
        initialize=lambda emb, step, res: res.begin_step(emb, step),
        prefill_backbone=lambda step, res: res.run_prefill_fwd(step),
        decode_backbone=lambda inp, step, res: None,
        output=lambda state, step, res: PrefillResult(
            last_hidden=None, logits=torch.zeros((len(step.requests), 8), dtype=torch.float32),
        ),
        wait=lambda res: None,
        close=lambda res: None,
        reset_request=lambda res, key, owner: reset_calls.append(key),
        cache_groups=cache_groups,
        input_layout="tp_local_token",
        output_layout="tp_local_token",
    )
    plan = SimpleNamespace(
        placement=SimpleNamespace(tp_size=1, dp_size=4, ep_size=4),
        weights=SimpleNamespace(config=SimpleNamespace(hidden_size=8, vocab_size=8)),
        layers=(),
    )
    runtime = RuntimeConfig(
        device="cpu", chip_runtime="host_build_graph", page_size=128, max_seq_len=64,
        max_batch_size=4, max_num_batched_tokens=16, kv_cache_groups=cache_groups,
    )
    runner = V41ModelRunner(plan, bindings, device_ids=(0, 1, 2, 3), runtime=runtime)
    runner.preflight()
    model = SimpleNamespace(
        config=SimpleNamespace(model_id="v41", vocab_size=8, hidden_size=8, max_position_embeddings=64),
        handle=None,
    )
    return runner, model, resources, handles, submitted, reset_calls, submit_hook


def _make_prefill_chunk_batch(req_id: str, start: int, tokens: list[int], prompt_len: int, page: int):
    from pypto_serving.config.types import PrefillBatch

    pages = [{"window": [page], "c2a": [page], "c1a": [page]}]
    return PrefillBatch(
        request_ids=[req_id],
        token_ids=torch.tensor(tokens, dtype=torch.int64),
        seq_lens=[start + len(tokens)],
        prompt_lens=[prompt_len],
        chunk_starts=[start],
        chunk_lens=[len(tokens)],
        chunk_offsets=[0],
        block_ids=[[page]],
        block_ids_by_group=pages,
        read_block_ids_by_group=[{}],
        cache_partitions=[0],
        input_embeddings=None,
    )


@pytest.mark.parametrize("same_request", [True, False])
def test_v41_depth2_prefill_begin_step_failure_isolates_in_flight_ticket(monkeypatch, same_request):
    from pypto_serving.config.types import ExecutorFatalError

    monkeypatch.setenv("PYPTO_V41_PREFILL_PIPELINE_DEPTH", "2")
    runner, model, resources, _handles, submitted, reset_calls, _submit_hook = (
        _make_depth2_prefill_runner(max_requests=2)
    )

    # Seed initial chunks synchronously (start=0 is never pipelined).
    init_r0 = _make_prefill_chunk_batch("r0", 0, [1, 2, 3, 4], prompt_len=16, page=0)
    p_init0 = runner.prepare_prefill(model, init_r0, buffer_slot=0)
    runner.reclaim_prepared_prefill(runner.dispatch_prepared_prefill(model, init_r0, p_init0))
    assert runner.ledger.owners["r0"].length == 4

    if not same_request:
        init_r1 = _make_prefill_chunk_batch("r1", 0, [2, 3, 4, 5], prompt_len=16, page=1)
        p_init1 = runner.prepare_prefill(model, init_r1, buffer_slot=0)
        runner.reclaim_prepared_prefill(runner.dispatch_prepared_prefill(model, init_r1, p_init1))
        assert runner.ledger.owners["r1"].length == 4
    resets_before_overlap = list(reset_calls)

    # Submit pipelined continuation ticket 1 in slot 0 and leave it in flight.
    b1 = _make_prefill_chunk_batch("r0", 4, [5, 6, 7, 0], prompt_len=16, page=0)
    p1 = runner.prepare_prefill(model, b1, buffer_slot=0)
    pending1 = runner.dispatch_prepared_prefill(model, b1, p1)
    assert pending1.wait_for_scratch is None
    assert submitted[-1][0] == 0 and submitted[-1][1] is resources.prefill_hosts[0].fields["full_sampled_ids"]

    # Prepare overlapping continuation ticket 2 in slot 1 and fail its begin_step() pre-submit.
    req2 = "r0" if same_request else "r1"
    start2 = 8 if same_request else 4
    page2 = 0 if same_request else 1
    b2 = _make_prefill_chunk_batch(req2, start2, [1, 3, 5, 7], prompt_len=16, page=page2)
    p2 = runner.prepare_prefill(model, b2, buffer_slot=1)

    orig_begin_step = resources.begin_step

    def _failing_begin_step(*args, **kwargs):
        if kwargs.get("prefill_slot") == 1:
            raise ValueError("simulated host pre-submit failure")
        return orig_begin_step(*args, **kwargs)

    monkeypatch.setattr(resources, "begin_step", _failing_begin_step)
    with pytest.raises(ValueError, match="simulated host pre-submit failure") as exc_info:
        runner.dispatch_prepared_prefill(model, b2, p2)
    assert not isinstance(exc_info.value, ExecutorFatalError)

    # Ticket 2 pre-submit failure must not poison the runner, resources, or ledger,
    # and must not issue any device reset while ticket 1 is in flight.
    assert runner.failed is False
    assert resources.failed is False
    assert runner.ledger.poisoned is False
    assert reset_calls == resets_before_overlap
    assert 0 in resources._active_prefill_steps and 1 not in resources._active_prefill_steps
    assert runner.ledger.in_flight == (pending1.step,)

    # Ticket 1 still reclaims and commits cleanly.
    runner.reclaim_prepared_prefill(pending1)
    assert runner.ledger.owners["r0"].length == 8
    assert runner.ledger.in_flight == ()

    # After clearing the transient host error, ticket 2 can be dispatched and committed cleanly.
    monkeypatch.setattr(resources, "begin_step", orig_begin_step)
    pending2 = runner.dispatch_prepared_prefill(model, b2, p2)
    runner.reclaim_prepared_prefill(pending2)
    assert runner.ledger.owners[req2].length == start2 + 4
    assert runner.failed is False


@pytest.mark.parametrize("same_request", [True, False])
def test_v41_depth2_prefill_submit_failure_preserves_prior_ticket_and_poisons_followup(
    monkeypatch, same_request,
):
    from pypto_serving.config.types import ExecutorFatalError

    monkeypatch.setenv("PYPTO_V41_PREFILL_PIPELINE_DEPTH", "2")
    runner, model, resources, _handles, _submitted, reset_calls, submit_hook = (
        _make_depth2_prefill_runner(max_requests=2)
    )

    init_r0 = _make_prefill_chunk_batch("r0", 0, [1, 2, 3, 4], prompt_len=16, page=0)
    runner.reclaim_prepared_prefill(
        runner.dispatch_prepared_prefill(model, init_r0, runner.prepare_prefill(model, init_r0, buffer_slot=0))
    )
    if not same_request:
        init_r1 = _make_prefill_chunk_batch("r1", 0, [2, 3, 4, 5], prompt_len=16, page=1)
        runner.reclaim_prepared_prefill(
            runner.dispatch_prepared_prefill(
                model, init_r1, runner.prepare_prefill(model, init_r1, buffer_slot=0),
            )
        )
    resets_before_overlap = list(reset_calls)

    # Submit ticket 1 in slot 0 and leave it running.
    b1 = _make_prefill_chunk_batch("r0", 4, [5, 6, 7, 0], prompt_len=16, page=0)
    pending1 = runner.dispatch_prepared_prefill(model, b1, runner.prepare_prefill(model, b1, buffer_slot=0))

    # Ticket 2 fails during device submission (submit_prefill_fwd).
    req2 = "r0" if same_request else "r1"
    start2 = 8 if same_request else 4
    page2 = 0 if same_request else 1
    b2 = _make_prefill_chunk_batch(req2, start2, [1, 3, 5, 7], prompt_len=16, page=page2)
    p2 = runner.prepare_prefill(model, b2, buffer_slot=1)

    def _fail_slot1_submit(metadata, _sampled_ids):
        if metadata is resources.prefill_hosts[1]:
            raise RuntimeError("simulated device submit failure")

    submit_hook[0] = _fail_slot1_submit
    with pytest.raises(ExecutorFatalError, match="simulated device submit failure"):
        runner.dispatch_prepared_prefill(model, b2, p2)

    # Uncertain submission poisons future dispatches and avoids concurrent device reset.
    assert runner.failed is True
    assert resources.failed is True
    assert runner.ledger.poisoned is True
    assert reset_calls == resets_before_overlap
    assert runner.ledger.in_flight == (pending1.step,)

    # Already-submitted ticket 1 still reclaims and commits when its handle succeeds.
    runner.reclaim_prepared_prefill(pending1)
    assert runner.ledger.owners["r0"].length == 8
    assert runner.ledger.in_flight == ()

    # Subsequent work remains rejected because device state after ticket 2 is uncertain.
    assert runner.failed is True
    assert runner.ledger.poisoned is True
    with pytest.raises(ExecutorFatalError, match="close the session"):
        runner.dispatch_prepared_prefill(model, b2, p2)


def test_v41_depth2_prefill_first_ticket_failure_rejects_second_ticket(monkeypatch):
    from pypto_serving.config.types import ExecutorFatalError

    monkeypatch.setenv("PYPTO_V41_PREFILL_PIPELINE_DEPTH", "2")
    runner, model, _resources, handles, _submitted, reset_calls, _submit_hook = (
        _make_depth2_prefill_runner(max_requests=2)
    )

    init_r0 = _make_prefill_chunk_batch("r0", 0, [1, 2, 3, 4], prompt_len=16, page=0)
    runner.reclaim_prepared_prefill(
        runner.dispatch_prepared_prefill(model, init_r0, runner.prepare_prefill(model, init_r0, buffer_slot=0))
    )
    resets_before_overlap = list(reset_calls)

    # Both continuation chunks submit concurrently (slot 0 and slot 1).
    b1 = _make_prefill_chunk_batch("r0", 4, [5, 6, 7, 0], prompt_len=16, page=0)
    b2 = _make_prefill_chunk_batch("r0", 8, [1, 2, 3, 4], prompt_len=16, page=0)
    pending1 = runner.dispatch_prepared_prefill(model, b1, runner.prepare_prefill(model, b1, buffer_slot=0))
    pending2 = runner.dispatch_prepared_prefill(model, b2, runner.prepare_prefill(model, b2, buffer_slot=1))

    # Ticket 1 fails on device; ticket 2's handle returns without error.
    handles[-2].error = RuntimeError("ticket 1 device error")
    with pytest.raises(ExecutorFatalError, match="ticket 1 device error"):
        runner.reclaim_prepared_prefill(pending1)
    # Must not run concurrent reset while ticket 2 is still in flight.
    assert reset_calls == resets_before_overlap

    # Successor ticket 2 must also be rejected and never committed.
    with pytest.raises(ExecutorFatalError, match="failed before prefill reclaim"):
        runner.reclaim_prepared_prefill(pending2)
    assert "r0" not in runner.ledger.owners
    assert runner.ledger.in_flight == ()
    assert runner.failed is True


def test_v41_engram_stage_ids_rolls_back_history_on_mid_batch_error():
    import numpy as np
    from pypto_serving.model.deepseek_v41.engram import (
        EngramLayout,
        HostEngram,
        compute_hash_multipliers,
    )
    from pypto_serving.model.deepseek_v41.metadata import HostEngramResources
    from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestSlice
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    engram_host = HostEngram.__new__(HostEngram)
    engram_host.checkpoint = None
    primes = (
        ((101, 103), (113, 127)),
        ((163, 167), (181, 191)),
    )
    engram_host.layout = EngramLayout(
        layer_ids=(1, 14),
        max_ngram_size=3,
        n_heads=2,
        head_dim=8,
        primes=primes,
        num_embeddings=(1024, 1024),
    )
    engram_host.pad_id = 2
    engram_host.token_map = torch.arange(16, dtype=torch.int64)
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in primes]
    offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
    engram_host.primes = torch.tensor(primes, dtype=torch.int64)
    engram_host.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)
    engram_host.multipliers = compute_hash_multipliers(engram_host.layout.layer_ids, 3, 199)
    engram_host._history_buf = {}
    engram_host.history = {}
    engram_host.raw_history = {}
    engram_host.history_offsets = {}
    engram_host.kv_out = 16
    resources = HostEngramResources.__new__(HostEngramResources)
    resources.host = engram_host
    resources._staged_rows = {}

    topo = SegmentTopology(tp=1, dp=2, local_capacity=8)
    target = torch.full((topo.world, 2, topo.capacity, engram_host.layout.hash_columns), -1, dtype=torch.int32)
    seed_step = ForwardStep(
        phase="prefill",
        requests=(
            RequestSlice("r0", 0, 0, 0, (1, 2, 3), 8, {}),
            RequestSlice("r1", 1, 0, 0, (4, 5, 6), 8, {}),
        ),
        epoch=0,
    )
    resources.stage_ids(target, seed_step, topo)
    hist_r0_before = engram_host.history["r0"].clone()
    raw_r0_before = list(engram_host.raw_history["r0"])

    # r0 succeeds, then r1 fails with an out-of-range token ID.
    bad_step = ForwardStep(
        phase="prefill",
        requests=(
            RequestSlice("r0", 0, 0, 3, (7, 8), 8, {}),
            RequestSlice("r1", 1, 0, 3, (999,), 8, {}),
        ),
        epoch=1,
    )
    with pytest.raises(ValueError, match="valid token IDs"):
        resources.stage_ids(target, bad_step, topo)

    assert torch.equal(engram_host.history["r0"], hist_r0_before)
    assert engram_host.raw_history["r0"] == raw_r0_before
    assert engram_host.raw_history["r1"] == [4, 5, 6]


@pytest.mark.parametrize("k", range(1, 8))
def test_dspark_profile_shapes_and_acceptance(monkeypatch, k):
    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_profile
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    with draft_profile(k):
        rows = k + 1
        layout = DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=128)
        assert layout.state_shapes["mtp_token_ids_pool"] == (4, 65 * k)
        assert layout.state_shapes["state_tokens"] == (4, 16, rows)
        assert layout.decode_shapes["accepted_ids"] == (4, 16, rows)
        assert layout.decode_shapes["draft_ids"] == (4, 16, k)
        assert layout.decode_shapes["position_ids"] == (4, 16 * rows)
        assert SegmentTopology.for_decode(dp=4).local_capacity == 16 * rows
        runner, model, worker = _make_zos_runner(k=k)

    # The worker may no longer have the setup profile when decoding starts.
    assert runner.supports_device_decode_embedding
    assert runner.supports_async_decode_prepare
    assert runner.supports_async_decode_reclaim
    pages = [{"window": [0], "c2a": [0], "c1a": [0]}]
    for slot, count in enumerate((min(2, k), rows)):
        start = runner.ledger.owners["a"].length
        batch = _make_decode_batch("a", seq_len=start + 1, pages=pages)
        tokens = list(range(10, 10 + count))
        worker.next_outputs.append((0, 0, rows, tokens, tokens[-1]))
        prepared = runner.prepare_decode(model, batch, buffer_slot=slot)
        workspace = runner.resources.dspark_host_resources.decode_slot(slot).workspace
        assert workspace["attention_num_tokens"][0].item() == rows
        assert workspace["moe_num_tokens"][0].item() == rows
        assert len(prepared.planned_drafts["a"]) == k
        pending = runner.dispatch_prepared_decode(model, batch, prepared)
        worker.events[slot].set()
        result = runner.reclaim_prepared_decode(pending)
        assert result.accepted_token_ids == [tokens]
        assert runner.ledger.owners["a"].length == start + count


@pytest.mark.parametrize("k", range(8))
def test_dspark_empty_width_allows_worker_selection(monkeypatch, k):
    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_profile, draft_width

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", "")
    assert draft_width() == 3
    with draft_profile(k):
        assert draft_width() == (k or 3)
    assert os.environ["PYPTO_V41_DSPARK_K"] == ""


@pytest.mark.parametrize("value", [" ", "0", "8", "05"])
def test_dspark_rejects_invalid_worker_profile(monkeypatch, value):
    from pypto_serving.model.deepseek_v41.dspark_runtime import select_draft_width

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", value)
    with pytest.raises(ValueError, match="must be an integer from 1 to 7"):
        select_draft_width(5)


def test_dspark_rejects_mismatched_worker_profile(monkeypatch):
    from pypto_serving.model.deepseek_v41.dspark_runtime import select_draft_width

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", "3")
    with pytest.raises(ValueError, match="disagrees"):
        select_draft_width(5)


@pytest.mark.parametrize("k", range(1, 8))
def test_dspark_decode_seq_and_width_must_agree(monkeypatch, k):
    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_profile, draft_width

    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    monkeypatch.setenv("PYPTO_V41_DECODE_SEQ", str(k + 1))
    assert draft_width() == k
    with draft_profile(k):
        assert draft_width() == k
    other = k % 7 + 1
    with pytest.raises(ValueError, match="disagrees"):
        with draft_profile(other):
            pytest.fail("inconsistent profile")
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", str(other))
    with pytest.raises(ValueError, match="must equal"):
        draft_width()


@pytest.mark.parametrize("value", [" ", "1", "9", "06"])
def test_dspark_rejects_invalid_decode_seq(monkeypatch, value):
    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_width

    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    monkeypatch.setenv("PYPTO_V41_DECODE_SEQ", value)
    with pytest.raises(ValueError, match="must be an integer from 2 to 8"):
        draft_width()


@pytest.mark.parametrize("k", [0, 8, -1, True, 1.0, "5"])
def test_dspark_layout_rejects_invalid_width(k):
    with pytest.raises(ValueError, match="draft_tokens"):
        DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=128, draft_tokens=k)


def test_target_only_conflict_reports_requested_tokens(monkeypatch):
    from pypto_serving.model.deepseek_v41.dspark_runtime import select_draft_width

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.setenv("PYPTO_V41_DSPARK_K", "5")
    with pytest.raises(ValueError, match="num_speculative_tokens=0.*K=3"):
        select_draft_width(0)


def test_registration_rejects_stale_topology_without_leaking_width(monkeypatch):
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    groups = _make_cache_groups(dp_size=4, max_seq_len=512, request_slots=4)
    bindings = SimpleNamespace(cache_groups=groups, segment_topology=SegmentTopology.for_decode(dp=4))
    executor = DeepSeekV41PyptoExecutor(device_ids=range(4), bindings=bindings)
    runtime = SimpleNamespace(kv_cache_groups=groups, max_batch_size=4, num_speculative_tokens=5)
    with pytest.raises(ValueError, match="decode capacity"):
        executor.register_model("m", SimpleNamespace(runtime=runtime))
    assert "PYPTO_V41_DSPARK_K" not in os.environ


def test_preflight_rejects_mismatched_host_layout():
    layout = DSparkResourceLayout(dp_size=4, max_seq_len=512, vocab_size=128, draft_tokens=3)
    resources = SimpleNamespace(dspark_host_resources=SimpleNamespace(layout=layout))
    closed = []
    bindings = SimpleNamespace(require=lambda placement: None, allocate=lambda *args: (resources, 16),
                               close=closed.append)
    plan = SimpleNamespace(placement=SimpleNamespace(ep_size=4), layers=())
    runtime = RuntimeConfig(chip_runtime="host_build_graph", num_speculative_tokens=5)
    runner = V41ModelRunner(plan, bindings, device_ids=range(4), runtime=runtime)
    with pytest.raises(ValueError, match="host layout"):
        runner.preflight()
    assert closed == [resources]
