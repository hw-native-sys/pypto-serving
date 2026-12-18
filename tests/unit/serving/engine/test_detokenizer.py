# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from collections import deque

import pytest

from pypto_serving.observability.logger import InMemoryStatLogger
from pypto_serving.serving.engine.async_engine import (
    ReplicaEngineCore,
    _RequestContext,
)
from pypto_serving.serving.engine.detokenizer import (
    DetokRegistration,
    DetokStepBatch,
    DetokTokenItem,
    DetokenizerEngine,
)
from pypto_serving.serving.reasoning import OutputParserSpec
from pypto_serving.serving.sched.scheduler import (
    Request,
    RequestOutput,
    RequestStatus,
    SchedulerOutput,
)


class _WordTokenizer:
    _table = {1: "a", 2: "b", 3: "c", 4: "STOP", 5: "<think>", 6: "</think>"}
    eos_token_id = 99
    output_parser_id = "deepseek_v4"

    def __init__(self) -> None:
        self.decode_calls: list[tuple[tuple[int, ...], bool]] = []

    def get_vocab(self) -> dict[str, int]:
        return {v: k for k, v in self._table.items()}

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        self.decode_calls.append((tuple(ids), skip_special_tokens))
        if skip_special_tokens:
            return "".join(
                "" if t in (5, 6) else self._table[t] for t in ids
            )
        return "".join(self._table[t] for t in ids)


class _StubScheduler:
    def __init__(self) -> None:
        self.finished: list[tuple[str, RequestStatus]] = []
        self.aborted: list[str] = []

    def finish_request(self, request_id: str, status: RequestStatus) -> None:
        self.finished.append((request_id, status))

    def abort_request(self, request_id: str) -> None:
        self.aborted.append(request_id)


def test_detokenizer_engine_stop_string_truncates_and_coalesces_burst() -> None:
    tok = _WordTokenizer()
    engine = DetokenizerEngine(tok)
    batch = DetokStepBatch(
        registrations=(
            DetokRegistration(
                request_id="r1",
                stream=True,
                stop_strings=("STOP",),
                min_tokens=0,
                prompt_tokens=4,
            ),
        ),
        items=(
            DetokTokenItem("r1", 1, 1, False, ""),
            DetokTokenItem("r1", 4, 2, False, ""),
            DetokTokenItem("r1", 3, 3, False, ""),
        ),
    )
    result = engine.process_batch(batch)
    assert len(result.outputs) == 1
    out = result.outputs[0]
    assert out.text_delta == "aSTOP"
    assert out.finished is True
    assert out.finish_reason == "FINISHED_STOP"
    assert out.hit_stop_string is True
    assert out.stop_output_count == 2
    assert out.completion_tokens == 2
    assert out.text == "aSTOP"
    assert out.token_ids == (1, 4)

    # Subsequent in-flight tokens for the already-stopped request are ignored.
    follow = engine.process_batch(
        DetokStepBatch(
            registrations=(),
            items=(DetokTokenItem("r1", 2, 3, False, ""),),
        )
    )
    assert follow.outputs == ()


def test_detokenizer_engine_skips_redundant_plain_detok_and_coalesces_parser_burst() -> None:
    tok = _WordTokenizer()
    engine = DetokenizerEngine(tok)
    spec = OutputParserSpec("deepseek_v4", "reasoning")
    batch = DetokStepBatch(
        registrations=(
            DetokRegistration(
                request_id="r1",
                stream=True,
                stop_strings=(),
                min_tokens=0,
                prompt_tokens=4,
                output_parser_spec=spec,
            ),
        ),
        items=(
            DetokTokenItem("r1", 1, 1, False, ""),
            DetokTokenItem("r1", 6, 2, False, ""),
            DetokTokenItem("r1", 2, 3, False, ""),
        ),
    )
    result = engine.process_batch(batch)
    assert len(result.outputs) == 1
    assert result.outputs[0].reasoning_delta == "a"
    assert result.outputs[0].text_delta == "b"
    assert result.outputs[0].completion_tokens == 3
    assert result.outputs[0].new_token_id == 2
    # Every decode call during streaming with a parser and no stop_strings
    # uses skip_special_tokens=False (no redundant plain detok).
    assert all(skip is False for _, skip in tok.decode_calls)


def test_v41_registrations_share_control_tokens_but_not_output_state():
    class Tokenizer(_WordTokenizer):
        all_special_ids = (5, 6)
        reads = 0

        def get_vocab(self):
            self.reads += 1
            return super().get_vocab()

    tok = Tokenizer()
    engine = DetokenizerEngine(tok)
    chat = OutputParserSpec("deepseek_v41", "reasoning")
    tools = OutputParserSpec("deepseek_v41", "content", tool_names=("lookup",), tool_choice="auto")

    def start(rid, spec):
        return engine.process_batch(DetokStepBatch(
            registrations=(DetokRegistration(rid, True, (), 0, 4, spec),),
            items=(DetokTokenItem(rid, 1, 1, False, ""),),
        )).outputs[0]

    assert start("raw", None).text_delta == "a" and tok.reads == 0
    assert start("first", chat).reasoning_delta == "a"
    assert start("tool", tools).text_delta == "a"
    assert start("second", chat).reasoning_delta == "a"
    engine.release("first")
    assert start("first", tools).text_delta == "a"
    assert tok.reads == 1
    assert tok.decode_calls.count(((5,), False)) == tok.decode_calls.count(((6,), False)) == 1
    engine.tokenizer = Tokenizer()
    engine.tokenizer.all_special_ids = None
    assert start("reloaded", chat).reasoning_delta == "a" and engine.tokenizer.reads == 1
    engine.tokenizer.tokenizer = object()
    assert start("new-backend", chat).reasoning_delta == "a" and engine.tokenizer.reads == 2


@pytest.mark.parametrize("vocab", [{"<think>": 5}, {"<think>": 5, "</think>": 5}])
def test_v41_invalid_terminals_do_not_block_raw_registration(vocab):
    tok = _WordTokenizer()
    tok.get_vocab = lambda: vocab
    engine = DetokenizerEngine(tok)
    chat = OutputParserSpec("deepseek_v41", "reasoning")
    failed, raw = engine.process_batch(DetokStepBatch(
        registrations=(DetokRegistration("chat", True, (), 0, 4, chat, generation=9),
                       DetokRegistration("raw", True, (), 0, 4)),
        items=(DetokTokenItem("raw", 1, 1, False, ""),),
    )).outputs
    assert failed.parser_error and failed.generation == 9 and not failed.emit
    assert raw.text_delta == "a" and not raw.parser_error


def test_detokenizer_engine_non_streaming_coalesces_without_leaking_unemitted_delta() -> None:
    tok = _WordTokenizer()
    engine = DetokenizerEngine(tok)
    spec = OutputParserSpec("deepseek_v4", "reasoning")
    res1 = engine.process_batch(
        DetokStepBatch(
            registrations=(
                DetokRegistration(
                    request_id="r1",
                    stream=False,
                    stop_strings=("STOP",),
                    min_tokens=0,
                    prompt_tokens=4,
                    output_parser_spec=spec,
                ),
            ),
            items=(
                DetokTokenItem("r1", 1, 1, False, ""),
                DetokTokenItem("r1", 6, 2, False, ""),
            ),
        )
    )
    assert len(res1.outputs) == 1
    assert res1.outputs[0].emit is False
    assert res1.outputs[0].completion_tokens == 2

    res2 = engine.process_batch(
        DetokStepBatch(
            registrations=(),
            items=(
                DetokTokenItem("r1", 2, 3, False, ""),
                DetokTokenItem("r1", 3, 4, True, "FINISHED_LENGTH"),
            ),
        )
    )
    assert len(res2.outputs) == 1
    out = res2.outputs[0]
    assert out.emit is True
    assert out.finished is True
    assert out.reasoning == "a"
    assert out.text == "bc"
    assert out.text_delta == "bc"
    assert out.reasoning_delta == "a"
    assert out.token_ids == (1, 6, 2, 3)


def test_replica_core_offloads_publish_defers_stats_and_applies_stop_string() -> None:
    tok = _WordTokenizer()
    detok_engine = DetokenizerEngine(tok)
    submitted: deque[DetokStepBatch] = deque()

    class _FakeDetokClient:
        def is_alive(self) -> bool:
            return True

        def submit_batch(self, batch: DetokStepBatch) -> None:
            submitted.append(batch)

    class _FakeKvCache:
        usage = 0.25

    class _FakeScheduler(_StubScheduler):
        running = []
        num_waiting_reqs = 0

        def __init__(self, req_outputs: list[RequestOutput]) -> None:
            super().__init__()
            self._req_outputs = req_outputs

        def update_from_output(self, scheduler_output, new_tokens):
            return self._req_outputs

    stat_logger = InMemoryStatLogger("test-model", [0])
    stat_logger.start_request(
        0, "r1", arrival_monotonic=0.0, num_prompt_tokens=1, max_tokens=6
    )

    req = Request(
        request_id="r1",
        prompt_token_ids=[9],
        max_new_tokens=6,
        stop_strings=("STOP",),
    )
    req.output_token_ids.extend([1, 4, 3])
    ctx = _RequestContext(request=req, stream=True)

    req_outputs = [
        RequestOutput(request_id="r1", new_token_id=1, num_output_tokens=1),
        RequestOutput(request_id="r1", new_token_id=4, num_output_tokens=2),
        RequestOutput(request_id="r1", new_token_id=3, num_output_tokens=3),
    ]

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core.tokenizer = tok
    core.scheduler = _FakeScheduler(req_outputs)
    core.kv_cache_manager = _FakeKvCache()
    core._stat_logger = stat_logger
    core._engine_index = 0
    core._pending_free_ids = []
    core._deferred_publish = None
    core._detokenizer = _FakeDetokClient()
    core._detok_registered_req_ids = set()
    core._detok_pending_releases = []
    core._detok_pending_batches = 0
    core._request_contexts = {"r1": ctx}

    core._process_step_output(
        SchedulerOutput(scheduled_requests=[], num_prefill_tokens=0),
        {"r1": [1, 4, 3]},
        defer_publish=True,
    )
    # Iteration stats and publish are both deferred off the critical path.
    assert stat_logger._engine(0).vllm_histograms["iteration_tokens"].count == 0
    assert len(submitted) == 0

    core._flush_deferred_publish()
    assert stat_logger._engine(0).vllm_histograms["iteration_tokens"].count == 1
    assert stat_logger._engine(0).vllm_histograms["iteration_tokens"].total == 3
    assert len(submitted) == 1
    assert core._detok_pending_batches == 1

    batch_result = detok_engine.process_batch(submitted.popleft())
    core._apply_detok_batch_result(batch_result)

    assert core.scheduler.finished == [("r1", RequestStatus.FINISHED_STOP)]
    assert req.output_token_ids == [1, 4]
    assert core._pending_free_ids == ["r1"]
    assert ctx.terminal_output_queued is True
    emitted = ctx.queue.get_nowait()
    assert emitted.text_delta == "aSTOP"
    assert emitted.finished is True
    assert emitted.finish_reason == "FINISHED_STOP"
    assert emitted.text == "aSTOP"
    assert emitted.completion_tokens == 2
    assert ctx.queue.empty()
    assert stat_logger._engine(0).generation_tokens == 2


def test_detokenizer_engine_preserves_emitted_prefix_before_parser_error() -> None:
    tok = _WordTokenizer()
    engine = DetokenizerEngine(tok)
    spec = OutputParserSpec("deepseek_v4", "reasoning")
    engine.process_batch(
        DetokStepBatch(
            registrations=(
                DetokRegistration(
                    request_id="r1",
                    stream=True,
                    stop_strings=(),
                    min_tokens=0,
                    prompt_tokens=4,
                    output_parser_spec=spec,
                ),
            ),
            items=(),
        )
    )

    class _FailOnSecondParser:
        def __init__(self) -> None:
            self.calls = 0

        def feed(self, delta_text: str, token_ids):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("malformed tool call")
            from pypto_serving.serving.reasoning import ParsedDelta

            return ParsedDelta(content=delta_text)

    engine._states["r1"].output_parser = _FailOnSecondParser()
    res = engine.process_batch(
        DetokStepBatch(
            registrations=(),
            items=(
                DetokTokenItem("r1", 1, 1, False, ""),
                DetokTokenItem("r1", 2, 2, False, ""),
                DetokTokenItem("r1", 3, 3, False, ""),
            ),
        )
    )
    assert len(res.outputs) == 2
    assert res.outputs[0].emit is True
    assert res.outputs[0].text_delta == "a"
    assert res.outputs[0].parser_error is None
    assert res.outputs[1].parser_error == "malformed tool call"
    assert "r1" not in engine._states


def test_engram_append_raw_tokens_fast_path_and_validation() -> None:
    import torch

    from pypto_serving.model.deepseek_v41.engram import HostEngram

    host = HostEngram.__new__(HostEngram)
    host.token_map = torch.arange(16, dtype=torch.int64)
    host.raw_history = {}
    host.history_offsets = {}
    host.append_raw_tokens("r1", 0, [1, 2, 3])
    host.append_raw_tokens("r1", 3, (4, 5))
    assert host.raw_history["r1"] == [1, 2, 3, 4, 5]
    # Tensor fallback continues to work identically.
    host.append_raw_tokens("r1", 5, torch.tensor([6, 7], dtype=torch.int64))
    assert host.raw_history["r1"] == [1, 2, 3, 4, 5, 6, 7]
    # Invalid bounds and shapes raise ValueError.
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        host.append_raw_tokens("r1", 7, [16])
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        host.append_raw_tokens("r1", 7, [-1])
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        host.append_raw_tokens("r1", 7, [[1, 2]])
