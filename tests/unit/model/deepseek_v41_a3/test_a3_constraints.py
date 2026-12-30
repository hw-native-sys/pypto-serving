# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for DeepSeek V4.1 A3 tool-call and structured-output constraints (K=0 and K=5)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    GenerateConfig,
    PrefillResult,
    RuntimeConfig,
    SamplingParams,
    StaleDecodeMetadata,
    StopTokenMask,
)
from pypto_serving.model.common.executor.sampler import Sampler
from pypto_serving.model.deepseek_v41_a3.dspark import accept_verified_tokens
from pypto_serving.model.deepseek_v41_a3.npu_runner import (
    A3ModelRunner,
    PreparedFallbackSpeculativeSlot,
    PreparedFusedDSparkSlot,
    RequestState,
)
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sampling.capabilities import sampling_capabilities
from pypto_serving.serving.server.ipc import DecodeRequest, NewRequestData, PrefillRequest
from pypto_serving.serving.server.server import ChatCompletionRequest, ServingServer
from pypto_serving.serving.server.serving_worker import WorkerProcess, _PreparedDecodeWork
from tests.unit.serving.device_sampling_fakes import _DeviceSamplingExecutor, _model
from tests.unit.serving.server.test_tool_calls import _ReplayCore


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]

JSON_SCHEMA_RF = {
    "type": "json_schema",
    "json_schema": {
        "name": "city_info",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


class _V41TokenizerStub:
    output_parser_id = "deepseek_v41"
    eos_token_id = 4
    bos_token_id = None

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2, "\uff5cDSML\uff5c": 3, "<eos>": 4}


class _HostMaskConstraint:
    def __init__(self, allowed_by_step: list[int], vocab_size: int = 64):
        self.allowed_by_step = allowed_by_step
        self.vocab_size = vocab_size
        self.accepted: list[int] = []

    def plan_draft_rows(self, drafts):
        step = len(self.accepted)
        words = (self.vocab_size + 31) // 32
        rows = []
        valid = 0
        for idx in range(len(drafts) + 1):
            allowed_tok = self.allowed_by_step[min(step + idx, len(self.allowed_by_step) - 1)]
            row = np.zeros(words, dtype=np.int32)
            row[allowed_tok // 32] = np.int32(np.uint32(1 << (allowed_tok % 32)))
            rows.append(row)
            if idx < len(drafts):
                if int(drafts[idx]) == allowed_tok:
                    valid += 1
                else:
                    break
        return valid, np.stack(rows, axis=0)

    def accept(self, token_ids):
        self.accepted.extend(int(t) for t in token_ids)

    def close(self):
        pass


class _LogitsDeviceExecutor(_DeviceSamplingExecutor):
    def __init__(self, manager, logits_row: torch.Tensor):
        super().__init__(manager, first_token=0, second_token=0, return_next_hidden=False)
        self._logits_row = logits_row
        self.prefill_allow_greedy: list[bool] = []
        self.decode_allow_greedy: list[bool] = []

    def run_prefill(self, model, batch):
        self.prefill_allow_greedy.append(batch.allow_device_greedy_sampling)
        if batch.allow_device_greedy_sampling:
            return PrefillResult(last_hidden=None, sampled_token_ids=torch.tensor([0], dtype=torch.int64))
        return PrefillResult(last_hidden=None, logits=self._logits_row.unsqueeze(0).clone())

    def run_decode(self, model, batch):
        self.decode_allow_greedy.append(batch.allow_device_greedy_sampling)
        if batch.allow_device_greedy_sampling:
            return DecodeResult(hidden_states=None, sampled_token_ids=torch.tensor([0], dtype=torch.int64))
        return DecodeResult(hidden_states=None, logits=self._logits_row.unsqueeze(0).clone())


def test_v41_a3_capabilities_enable_host_constraints_for_k0_and_k5():
    assert sampling_capabilities("PyptoDeepSeekV41A3Executor", 0).constraint_mode == "host"
    assert sampling_capabilities("PyptoDeepSeekV41A3Executor", 5).constraint_mode == "host"
    assert sampling_capabilities("PyptoDeepSeekV41Executor", 0).constraint_mode == "host"
    assert sampling_capabilities("PyptoDeepSeekV41Executor", 5).constraint_mode == "none"


@pytest.mark.parametrize("num_spec", [0, 5])
@pytest.mark.parametrize(
    "extra",
    [
        {"tools": TOOLS, "tool_choice": "required"},
        {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "lookup"}}},
        {
            "tools": [{"type": "function", "function": {**TOOLS[0]["function"], "strict": True}}],
            "tool_choice": "auto",
        },
        {"tools": TOOLS, "tool_choice": "auto", "parallel_tool_calls": False},
        {"response_format": {"type": "json_object"}},
        {"response_format": JSON_SCHEMA_RF},
    ],
)
def test_v41_a3_server_enables_constraints_for_k0_and_k5(monkeypatch, num_spec, extra):
    monkeypatch.setattr(
        "pypto_serving.serving.server.server.importlib.util.find_spec",
        lambda name: object() if name == "xgrammar" else None,
    )
    engine = AsyncLLMEngine(
        EngineConfig(
            model_id="dsv41-a3",
            executor_cls="PyptoDeepSeekV41A3Executor",
            runtime_config=RuntimeConfig(num_speculative_tokens=num_spec),
        ),
        _V41TokenizerStub(),
        core_factory=lambda **kwargs: _ReplayCore(**kwargs, scripts=(), chunk_size=7),
    )
    server = ServingServer(engine, "dsv41-a3", GenerateConfig())
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "Beijing"}], **extra)
    parser_spec = server._output_parser_spec(req)
    constraint_spec = server._constraint_spec(req, parser_spec)
    assert constraint_spec is not None
    assert constraint_spec.format_id == "deepseek_v41"


def test_serving_worker_a3_host_constraints_and_async_late_bind():
    model = _model(max_batch_size=1)
    manager = KvCacheManager()
    logits = torch.zeros(64, dtype=torch.float32)
    logits[0] = 100.0
    logits[5] = 2.0
    logits[31] = 3.0
    executor = _LogitsDeviceExecutor(manager, logits)
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._services = None
    worker._decode_metrics = None
    worker._batch_builder = worker._make_decode_batch
    worker._sampling_capabilities = sampling_capabilities("PyptoDeepSeekV41A3Executor", 0)
    worker.executor = executor
    worker.sampler = Sampler()
    worker.model_record = SimpleNamespace(
        config=model.config,
        runtime_model=SimpleNamespace(runtime=SimpleNamespace(device="cpu")),
    )
    constraint = _HostMaskConstraint([5, 31], vocab_size=64)
    worker._constraint_states = {}
    worker._accepted_output_lengths = {"req": 0}
    worker._req_cache = {
        "req": NewRequestData(
            request_id="req",
            prompt_token_ids=[1],
            temperature=0.0,
            top_p=1.0,
            top_k=None,
            constraint_spec={"provider_id": "xgrammar"},
        )
    }
    decode_req = DecodeRequest(request_id="req", last_token=5, seq_len=2, block_ids=[0])

    # Early prepare sees constraint_spec before _constraint_states registration and disables device greedy.
    assert worker._allow_device_sampled_ids([decode_req], phase="decode") is False

    # Late-bind also clears allow_device_greedy_sampling on an already-prepared batch.
    worker._constraint_states["req"] = constraint
    early_batch = DecodeBatch(
        request_ids=["req"],
        token_ids=torch.tensor([[5]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([2], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        allow_device_topk_sampling=True,
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids=[[0]],
    )
    prepared = _PreparedDecodeWork(
        prepared=object(),
        buffer_slot=0,
        batch=early_batch,
    )
    worker.executor.prepared_decode_requires_token = lambda _p: False
    bound = worker._late_bind_prepared_decode_batch(prepared, (decode_req,))
    assert bound.constraint_states == {"req": constraint}
    assert bound.allow_device_greedy_sampling is False
    assert bound.allow_device_topk_sampling is False

    # Prefill and decode apply host bitmask and advance constraint state.
    prefill_tokens: dict[str, list[int]] = {}
    worker._batch_prefill(
        [PrefillRequest(request_id="req", chunk_tokens=[1], num_computed_tokens=0, block_ids=[0])],
        model,
        prefill_tokens,
    )
    assert prefill_tokens == {"req": [5]}
    assert executor.prefill_allow_greedy == [False]

    decode_tokens: dict[str, list[int]] = {}
    worker._batch_decode([decode_req], model, decode_tokens)
    assert decode_tokens == {"req": [31]}
    assert executor.decode_allow_greedy == [False]
    assert constraint.accepted == [5, 31]


def test_a3_fused_dspark_routes_constrained_batches_to_fallback_on_prepare_and_late_bind():
    runner = object.__new__(A3ModelRunner)
    runner.enable_dplb = False
    runner.fused_dspark = True
    constraint = _HostMaskConstraint([10, 11], vocab_size=64)
    batch = DecodeBatch(
        request_ids=["r0"],
        token_ids=torch.tensor([[7]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([11], dtype=torch.int32),
        allow_device_greedy_sampling=True,
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c1a": [0], "c2a": [0]}],
        cache_partitions=[0],
        constraint_states={"r0": constraint},
    )

    prepared = runner.prepare_decode(batch, buffer_slot=0)
    assert isinstance(prepared, PreparedFallbackSpeculativeSlot)
    assert prepared.requires_host_token is True

    # If a fused slot was prepared early before constraints were bound, dispatch rejects with StaleDecodeMetadata.
    early_fused = PreparedFusedDSparkSlot(buffer_slot=0, row_map=(), requires_host_token=False)
    with pytest.raises(StaleDecodeMetadata, match="fallback path"):
        runner.dispatch_prepared_decode(batch, early_fused)


def test_a3_dspark_accept_verified_tokens_enforces_grammar_sign_bit_and_stop_mask():
    logits = torch.zeros((3, 64), dtype=torch.float32)
    logits[:, 0] = 50.0
    logits[0, 10] = 2.0
    logits[1, 31] = 2.0  # Signed int32 bit 31
    logits[2, 33] = 2.0  # Word 1, bit 1
    constraint = _HostMaskConstraint([10, 31, 33], vocab_size=64)
    valid, rows = constraint.plan_draft_rows([10, 31, 99, 100, 101])
    assert valid == 2
    assert rows.shape == (3, 2)

    acc = accept_verified_tokens(
        [10, 31],
        [0, 0, 0],
        logits,
        sampling_params=SamplingParams(temperature=0.0, top_p=1.0),
        grammar_masks=rows,
    )
    assert acc.matched_drafts == 2
    assert acc.emitted_ids == (10, 31, 33)

    # Stochastic verification + StopTokenMask blocking 33 falls through to 34 when both are grammar-allowed.
    stop_mask = StopTokenMask(stop_token_ids=(33,), remaining_tokens=3)
    logits_stoch = logits.clone()
    logits_stoch[2, 34] = 1.0
    rows_stoch = rows.copy()
    rows_stoch[2, 1] = np.int32(np.uint32((1 << 1) | (1 << 2)))  # tokens 33 and 34
    acc_stoch = accept_verified_tokens(
        [10, 31],
        [0, 0, 0],
        logits_stoch,
        sampling_params=SamplingParams(temperature=0.7, top_p=0.95, seed=7),
        stop_mask=stop_mask,
        grammar_masks=rows_stoch,
    )
    assert acc_stoch.emitted_ids == (10, 31, 34)

    # When StopTokenMask would eliminate the ONLY grammar-allowed token (33), grammar token is preserved.
    acc_preserve = accept_verified_tokens(
        [10, 31],
        [0, 0, 0],
        logits,
        sampling_params=SamplingParams(temperature=0.0, top_p=1.0),
        stop_mask=stop_mask,
        grammar_masks=rows,
    )
    assert acc_preserve.emitted_ids == (10, 31, 33)


def test_a3_dspark_subnormal_temperature_fallback_respects_grammar_mask():
    # Subnormal temperatures overflow negative logits to -inf during scaling;
    # fallback must select from pre-scaled grammar-masked logits instead of forbidden index 0.
    logits = torch.full((1, 64), -10.0, dtype=torch.float32)
    logits[0, 0] = 50.0
    logits[0, 10] = -1.0
    logits[0, 11] = -2.0
    mask = np.zeros((1, 2), dtype=np.int32)
    mask[0, 0] = np.int32(np.uint32((1 << 10) | (1 << 11)))
    acc = accept_verified_tokens(
        [],
        [0],
        logits,
        sampling_params=SamplingParams(temperature=1e-40, top_p=1.0, seed=3),
        grammar_masks=mask,
    )
    assert acc.emitted_ids == (10,)


def test_a3_runner_speculative_decode_truncates_invalid_drafts_via_constraint():
    runner = object.__new__(A3ModelRunner)
    runner.enable_dplb = False
    runner.speculative = True
    runner.fused_dspark = False
    runner.device_engram_forward = False
    runner._decode_device_embed = False
    runner.dp_size = 1
    runner.tp_size = 1
    runner.ep_size = 1
    runner.request_slots = 4
    runner.decode_capacity = 16
    runner.context_capacity = 256
    runner.c2a_table_pages = 2
    runner.c1a_table_pages = 2
    runner._decode_tap_slots = 4
    runner._decode_tap_rows = 32
    runner.extension = None
    runner.run_config = None
    runner._device_io_lock = None
    runner._lock = __import__("threading").Lock()
    runner._wait_prefill_scratch = lambda: None
    runner._drain_in_flight_decode = lambda: None
    runner._requests = {
        "r0": RequestState(request_id="r0", dp=0, state_slot=0, prompt_len=10, committed=10)
    }
    runner.mark_committed = lambda rid, pos: setattr(runner._requests[rid], "committed", pos)
    runner._commit_decoded_engram_state = lambda *args, **kwargs: None

    constraint = _HostMaskConstraint([10, 11, 12], vocab_size=64)
    published_ctx = []
    runner.dspark = SimpleNamespace(
        propose_wave=lambda wave_map: {"r0": [10, 11, 99, 100, 101]},
        publish_context_wave=lambda ctx_wave, shards, window_rows: published_ctx.append(ctx_wave),
    )
    runner._decode_target_hidden_shards = []
    runner.weights = SimpleNamespace(
        lookup_rows=lambda ids: torch.zeros((ids.numel(), 8), dtype=torch.bfloat16)
    )
    runner.engram = SimpleNamespace(
        lookup=lambda toks, n_rows, start_pos, request_id, commit=False: torch.zeros(
            (2, n_rows, 4), dtype=torch.int64
        ),
        lookup_batch=lambda token_seqs, starts, rids, commit=False: torch.zeros(
            (2, sum(len(s) for s in token_seqs), 4), dtype=torch.int64
        ),
        hash_ids=lambda toks, start_pos, request_id: None,
    )

    logits_buf = torch.zeros((1, 16, 64), dtype=torch.float32)
    logits_buf[0, :3, 0] = 50.0
    logits_buf[0, 0, 10] = 2.0
    logits_buf[0, 1, 11] = 2.0
    logits_buf[0, 2, 12] = 2.0
    sampled_buf = torch.zeros((1, 16, 8), dtype=torch.int32)
    runner._decode_host_slots = [
        {
            "moe_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "attention_num_tokens": torch.zeros((1,), dtype=torch.int32),
            "state_block_table": torch.full((1, 4, 1), -1, dtype=torch.int32),
            "x_hc": torch.zeros((1, 16, 4, 8), dtype=torch.float32),
            "pre_mix": torch.zeros((1, 16, 4), dtype=torch.float32),
            "engram_lookup": torch.zeros((1, 2, 16, 4), dtype=torch.int64),
            "window_slots": torch.full((1, 16), -1, dtype=torch.int32),
            "window_indices": torch.full((1, 16, 128), -1, dtype=torch.int32),
            "c2a_compressed_slots": torch.full((1, 16), -1, dtype=torch.int32),
            "c1a_compressed_slots": torch.full((1, 16), -1, dtype=torch.int32),
            "token_to_req_indices": torch.full((1, 16), -1, dtype=torch.int32),
            "position_ids": torch.full((1, 16), -1, dtype=torch.int32),
            "query_start_loc": torch.zeros((1, 5), dtype=torch.int32),
            "c2a_index_block_table": torch.full((1, 4, 2), -1, dtype=torch.int32),
            "c1a_index_block_table": torch.full((1, 4, 2), -1, dtype=torch.int32),
            "tap_row_indices": torch.full((1, 32), -1, dtype=torch.int32),
            "logit_row_indices": torch.full((1, 16), -1, dtype=torch.int32),
            "logits": logits_buf,
            "sampled_ids": sampled_buf,
        }
    ]
    runner._decode_bound_args = [()]
    runner.programs = {"decode": SimpleNamespace(compiled=object())}
    submitted_counts = []

    class FakeHandle:
        def result(self):
            return None

    def fake_submit(compiled, *args, config=None):
        submitted_counts.append(int(runner._decode_host_slots[0]["moe_num_tokens"][0].item()))
        return FakeHandle()

    runner.worker = SimpleNamespace(submit=fake_submit)

    batch = DecodeBatch(
        request_ids=["r0"],
        token_ids=torch.tensor([[7]], dtype=torch.int64),
        hidden_states=None,
        seq_lens=torch.tensor([11], dtype=torch.int32),
        sampling_params=[SamplingParams(temperature=0.0, top_p=1.0)],
        block_ids=[[0]],
        block_ids_by_group=[{"window": [0], "c1a": [0], "c2a": [0]}],
        cache_partitions=[0],
        constraint_states={"r0": constraint},
    )

    result = runner.run_speculative_decode(batch)
    assert submitted_counts == [3]
    assert result.accepted_token_ids == [[10, 11, 12]]
    assert result.num_draft_tokens == [2]
    assert runner._requests["r0"].committed == 13
    assert len(published_ctx) == 1
