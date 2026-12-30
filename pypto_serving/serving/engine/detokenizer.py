# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dedicated detokenizer worker process for off-critical-path output publishing.

Moves incremental detokenization, stop-string detection, and reasoning/tool-call
output parsing out of the main asyncio engine process into a dedicated child
process. Keeping ``input_queue`` as a non-blocking ``multiprocessing.Queue``
while freeing the main process GIL lets ``QueueFeederThread`` flush step
commands to the NPU worker immediately without blocking on pipe backpressure.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from pypto_serving.serving.reasoning import (
    OutputParserSpec,
    ParsedToolCall,
    ToolCallDelta,
    create_output_parser,
)
from pypto_serving.serving.reasoning.parser import ParserVocabularyCache

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetokRegistration:
    """Per-request metadata shipped once when a request emits its first token."""

    request_id: str
    stream: bool
    stop_strings: tuple[str, ...]
    min_tokens: int
    prompt_tokens: int
    output_parser_spec: OutputParserSpec | None = None
    initial_token_ids: tuple[int, ...] = ()
    generation: int = 0


@dataclass(frozen=True)
class DetokTokenItem:
    """One scheduler-emitted token delta to detokenize in FIFO order."""

    request_id: str
    new_token_id: int | None
    output_count: int
    finished: bool
    finish_reason: str
    new_token_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class DetokStepBatch:
    """One engine step's detokenization work shipped to the child process."""

    registrations: tuple[DetokRegistration, ...]
    items: tuple[DetokTokenItem, ...]
    released_ids: tuple[str, ...] = ()
    pre_freed_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DetokOutputItem:
    """One processed output item returned to the main asyncio event loop."""

    request_id: str
    new_token_id: int | None
    completion_tokens: int
    emit: bool
    text: str = ""
    reasoning: str = ""
    text_delta: str = ""
    reasoning_delta: str = ""
    tool_call_deltas: tuple[ToolCallDelta, ...] = ()
    tool_calls: tuple[ParsedToolCall, ...] = ()
    finished: bool = False
    finish_reason: str = ""
    prompt_tokens: int = 0
    token_ids: tuple[int, ...] = ()
    hit_stop_string: bool = False
    stop_output_count: int | None = None
    parser_error: str | None = None
    generation: int = 0


@dataclass(frozen=True)
class DetokBatchResult:
    """FIFO reply corresponding to one ``DetokStepBatch``."""

    outputs: tuple[DetokOutputItem, ...]
    pre_freed_ids: frozenset[str] = frozenset()


@dataclass
class _DetokRequestState:
    request_id: str
    stream: bool
    stop_strings: tuple[str, ...]
    min_tokens: int
    prompt_tokens: int
    output_token_ids: list[int] = field(default_factory=list)
    detok_text: str = ""
    detok_prefix_offset: int = 0
    detok_read_offset: int = 0
    output_parser: object | None = None
    parser_detok_parts: list[str] = field(default_factory=list)
    parser_detok_prefix_offset: int = 0
    parser_detok_read_offset: int = 0
    parser_token_offset: int = 0
    parser_reasoning_parts: list[str] = field(default_factory=list)
    parser_content_parts: list[str] = field(default_factory=list)
    generation: int = 0
    terminated: bool = False


class DetokenizerEngine:
    """Stateful incremental detokenizer and parser running inside the child process."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self._parser_cache = ParserVocabularyCache()
        self._states: dict[str, _DetokRequestState] = {}

    def release(self, request_id: str) -> None:
        """Drop detokenization state for a cancelled or finished request."""
        self._states.pop(request_id, None)

    def process_batch(
        self,
        batch: DetokStepBatch,
        *,
        local_parsers: dict[str, object] | None = None,
    ) -> DetokBatchResult:
        for req_id in batch.released_ids:
            self._states.pop(req_id, None)

        results: list[DetokOutputItem] = []
        result_index_by_req: dict[str, int] = {}
        failed_registrations: set[str] = set()
        for reg in batch.registrations:
            if local_parsers is not None and reg.request_id in local_parsers:
                parser = local_parsers[reg.request_id]
            else:
                try:
                    parser = create_output_parser(
                        reg.output_parser_spec, self.tokenizer, cache=self._parser_cache,
                    )
                except Exception as exc:
                    self._states.pop(reg.request_id, None)
                    failed_registrations.add(reg.request_id)
                    results.append(
                        DetokOutputItem(
                            request_id=reg.request_id,
                            new_token_id=None,
                            completion_tokens=len(reg.initial_token_ids),
                            emit=False,
                            parser_error=str(exc),
                            generation=reg.generation,
                        )
                    )
                    continue
            self._states[reg.request_id] = _DetokRequestState(
                request_id=reg.request_id,
                stream=reg.stream,
                stop_strings=reg.stop_strings,
                min_tokens=reg.min_tokens,
                prompt_tokens=reg.prompt_tokens,
                output_token_ids=list(reg.initial_token_ids),
                output_parser=parser,
                generation=reg.generation,
            )

        # Coalesce consecutive items for the same request within one step when
        # no stop_strings require per-token boundary checks (e.g. MTP speculative
        # decoding emitting 3-6 tokens per step), cutting tokenizer.decode calls.
        coalesced_items: list[DetokTokenItem] = []
        for item in batch.items:
            if (
                coalesced_items
                and coalesced_items[-1].request_id == item.request_id
                and not coalesced_items[-1].finished
            ):
                state = self._states.get(item.request_id)
                parser_coalesce_ok = (
                    state is not None
                    and (
                        state.output_parser is None
                        or getattr(state.output_parser, "coalesce_safe", False)
                    )
                )
                if state is not None and not state.stop_strings and parser_coalesce_ok:
                    prev = coalesced_items[-1]
                    prev_ids = (
                        prev.new_token_ids
                        if prev.new_token_ids
                        else (() if prev.new_token_id is None else (prev.new_token_id,))
                    )
                    curr_ids = (
                        item.new_token_ids
                        if item.new_token_ids
                        else (() if item.new_token_id is None else (item.new_token_id,))
                    )
                    coalesced_items[-1] = DetokTokenItem(
                        request_id=item.request_id,
                        new_token_id=(
                            item.new_token_id
                            if item.new_token_id is not None
                            else prev.new_token_id
                        ),
                        output_count=item.output_count,
                        finished=item.finished,
                        finish_reason=item.finish_reason,
                        new_token_ids=prev_ids + curr_ids,
                    )
                    continue
            coalesced_items.append(item)

        for item in coalesced_items:
            if item.request_id in failed_registrations:
                continue
            state = self._states.get(item.request_id)
            if state is None or state.terminated:
                continue

            if item.new_token_ids:
                state.output_token_ids.extend(item.new_token_ids)
            elif item.new_token_id is not None:
                state.output_token_ids.append(item.new_token_id)

            output_count = min(item.output_count, len(state.output_token_ids))
            finished = item.finished
            finish_reason = item.finish_reason
            hit_stop_string = False
            stop_output_count: int | None = None

            needs_plain_detok = bool(state.stop_strings) or state.output_parser is None
            if needs_plain_detok:
                previous_text = state.detok_text
                text = self._detokenize_incrementally(state, end_offset=output_count)
                text_delta = (
                    text[len(previous_text) :]
                    if text.startswith(previous_text)
                    else ""
                )
            else:
                text = ""
                text_delta = ""

            if (
                item.new_token_id is not None
                and (not finished or finish_reason == "FINISHED_LENGTH")
                and state.stop_strings
                and output_count > state.min_tokens
            ):
                for stop in state.stop_strings:
                    if stop and text.endswith(stop):
                        del state.output_token_ids[output_count:]
                        finished = True
                        finish_reason = "FINISHED_STOP"
                        hit_stop_string = True
                        stop_output_count = output_count
                        break

            if finished:
                text = self._finalize_detokenization(state)

            reasoning = ""
            reasoning_delta = ""
            tool_call_deltas: tuple[ToolCallDelta, ...] = ()
            tool_calls: tuple[ParsedToolCall, ...] = ()
            if state.output_parser is not None:
                try:
                    truncated = finish_reason in ("FINISHED_LENGTH", "FINISHED_ABORTED")
                    if state.stream:
                        parser_text_delta = self._detokenize_parser_incrementally(
                            state, end_offset=output_count
                        )
                        delta_token_ids = state.output_token_ids[
                            state.parser_token_offset : output_count
                        ]
                        state.parser_token_offset = output_count
                        parsed = state.output_parser.feed(
                            parser_text_delta,
                            delta_token_ids,
                        )
                        reasoning_delta = parsed.reasoning
                        text_delta = parsed.content
                        tool_call_deltas = parsed.tool_call_deltas

                        if finished:
                            final_parser_text = self._finalize_parser_detokenization(state)
                            if final_parser_text:
                                tail = state.output_parser.feed(final_parser_text, ())
                                reasoning_delta += tail.reasoning
                                text_delta += tail.content
                                tool_call_deltas += tail.tool_call_deltas
                            tail = state.output_parser.finish(truncated=truncated)
                            reasoning_delta += tail.reasoning
                            text_delta += tail.content
                            tool_call_deltas += tail.tool_call_deltas
                            tool_calls = tail.tool_calls

                        if reasoning_delta:
                            state.parser_reasoning_parts.append(reasoning_delta)
                        if text_delta:
                            state.parser_content_parts.append(text_delta)
                        if finished:
                            reasoning = "".join(state.parser_reasoning_parts)
                            text = "".join(state.parser_content_parts)
                        else:
                            reasoning = ""
                            text = ""
                    elif finished:
                        raw_text = self.tokenizer.decode(
                            state.output_token_ids,
                            skip_special_tokens=False,
                        )
                        parsed = state.output_parser.parse_complete(
                            raw_text,
                            state.output_token_ids,
                            truncated=truncated,
                        )
                        text = parsed.content
                        reasoning = parsed.reasoning
                        text_delta = text
                        reasoning_delta = reasoning
                        tool_calls = parsed.tool_calls
                except ValueError as exc:
                    state.terminated = True
                    self._states.pop(item.request_id, None)
                    result_index_by_req.pop(item.request_id, None)
                    results.append(
                        DetokOutputItem(
                            request_id=item.request_id,
                            new_token_id=item.new_token_id,
                            completion_tokens=output_count,
                            emit=False,
                            hit_stop_string=hit_stop_string,
                            stop_output_count=stop_output_count,
                            parser_error=str(exc),
                            generation=state.generation,
                        )
                    )
                    continue

            emit = state.stream or finished
            token_ids = tuple(state.output_token_ids) if finished else ()
            if finished:
                state.terminated = True
                self._states.pop(item.request_id, None)

            if not emit and item.new_token_id is None and not hit_stop_string:
                continue

            out_item = DetokOutputItem(
                request_id=item.request_id,
                new_token_id=item.new_token_id,
                completion_tokens=output_count,
                emit=emit,
                text=text,
                reasoning=reasoning,
                text_delta=text_delta,
                reasoning_delta=reasoning_delta,
                tool_call_deltas=tool_call_deltas,
                tool_calls=tool_calls,
                finished=finished,
                finish_reason=finish_reason,
                prompt_tokens=state.prompt_tokens,
                token_ids=token_ids,
                hit_stop_string=hit_stop_string,
                stop_output_count=stop_output_count,
                generation=state.generation,
            )
            prev_idx = result_index_by_req.get(item.request_id)
            if prev_idx is None:
                result_index_by_req[item.request_id] = len(results)
                results.append(out_item)
            else:
                results[prev_idx] = self._coalesce_output_items(results[prev_idx], out_item)

        return DetokBatchResult(
            outputs=tuple(results),
            pre_freed_ids=batch.pre_freed_ids,
        )

    @staticmethod
    def _coalesce_output_items(
        prev: DetokOutputItem, curr: DetokOutputItem
    ) -> DetokOutputItem:
        """Merge consecutive outputs for one request within a single step batch."""
        new_token_id = (
            curr.new_token_id if curr.new_token_id is not None else prev.new_token_id
        )
        hit_stop_string = prev.hit_stop_string or curr.hit_stop_string
        stop_output_count = (
            curr.stop_output_count
            if curr.stop_output_count is not None
            else prev.stop_output_count
        )
        if not prev.emit:
            return DetokOutputItem(
                request_id=curr.request_id,
                new_token_id=new_token_id,
                completion_tokens=curr.completion_tokens,
                emit=curr.emit,
                text=curr.text,
                reasoning=curr.reasoning,
                text_delta=curr.text_delta,
                reasoning_delta=curr.reasoning_delta,
                tool_call_deltas=curr.tool_call_deltas,
                tool_calls=curr.tool_calls,
                finished=curr.finished,
                finish_reason=curr.finish_reason,
                prompt_tokens=curr.prompt_tokens,
                token_ids=curr.token_ids,
                hit_stop_string=hit_stop_string,
                stop_output_count=stop_output_count,
                generation=curr.generation,
            )
        return DetokOutputItem(
            request_id=curr.request_id,
            new_token_id=new_token_id,
            completion_tokens=curr.completion_tokens,
            emit=True,
            text=curr.text,
            reasoning=curr.reasoning,
            text_delta=prev.text_delta + curr.text_delta,
            reasoning_delta=prev.reasoning_delta + curr.reasoning_delta,
            tool_call_deltas=prev.tool_call_deltas + curr.tool_call_deltas,
            tool_calls=curr.tool_calls,
            finished=curr.finished,
            finish_reason=curr.finish_reason,
            prompt_tokens=curr.prompt_tokens,
            token_ids=curr.token_ids,
            hit_stop_string=hit_stop_string,
            stop_output_count=stop_output_count,
            generation=curr.generation,
        )

    def _detokenize_incrementally(
        self, state: _DetokRequestState, *, end_offset: int | None = None
    ) -> str:
        (
            state.detok_text,
            state.detok_prefix_offset,
            state.detok_read_offset,
            _,
        ) = self._advance_detokenization(
            state.output_token_ids,
            text=state.detok_text,
            prefix_offset=state.detok_prefix_offset,
            read_offset=state.detok_read_offset,
            skip_special_tokens=True,
            end_offset=end_offset,
        )
        return state.detok_text

    def _detokenize_parser_incrementally(
        self, state: _DetokRequestState, *, end_offset: int | None = None
    ) -> str:
        (
            _,
            state.parser_detok_prefix_offset,
            state.parser_detok_read_offset,
            delta,
        ) = self._advance_detokenization(
            state.output_token_ids,
            text="",
            prefix_offset=state.parser_detok_prefix_offset,
            read_offset=state.parser_detok_read_offset,
            skip_special_tokens=False,
            end_offset=end_offset,
        )
        if delta:
            state.parser_detok_parts.append(delta)
        return delta

    def _advance_detokenization(
        self,
        output_ids: Sequence[int],
        *,
        text: str,
        prefix_offset: int,
        read_offset: int,
        skip_special_tokens: bool,
        end_offset: int | None = None,
    ) -> tuple[str, int, int, str]:
        if not output_ids:
            return text, prefix_offset, read_offset, ""
        if end_offset is None:
            end_offset = len(output_ids)
        prefix_ids = output_ids[prefix_offset:read_offset]
        new_ids = output_ids[prefix_offset:end_offset]

        def decode(token_ids: Sequence[int]) -> str:
            if skip_special_tokens:
                return self.tokenizer.decode(token_ids)
            return self.tokenizer.decode(token_ids, skip_special_tokens=False)

        prefix_text = decode(prefix_ids) if prefix_ids else ""
        new_text = decode(new_ids)
        if len(new_text) <= len(prefix_text) or new_text.endswith("\ufffd"):
            return text, prefix_offset, read_offset, ""
        delta = new_text[len(prefix_text) :]
        text += delta
        read_offset = end_offset
        prefix_offset = max(0, read_offset - 3)
        return text, prefix_offset, read_offset, delta

    def _finalize_detokenization(self, state: _DetokRequestState) -> str:
        if not state.output_token_ids:
            return state.detok_text
        final_text = self.tokenizer.decode(state.output_token_ids)
        state.detok_text = final_text
        state.detok_read_offset = len(state.output_token_ids)
        state.detok_prefix_offset = max(0, state.detok_read_offset - 3)
        return final_text

    def _finalize_parser_detokenization(self, state: _DetokRequestState) -> str:
        if not state.output_token_ids:
            return ""
        final_text = self.tokenizer.decode(
            state.output_token_ids,
            skip_special_tokens=False,
        )
        streamed_text = "".join(state.parser_detok_parts)
        if not final_text.startswith(streamed_text):
            raise ValueError(
                "final parser detokenization changed an already emitted prefix"
            )
        delta = final_text[len(streamed_text) :]
        if delta:
            state.parser_detok_parts.append(delta)
        state.parser_detok_read_offset = len(state.output_token_ids)
        state.parser_detok_prefix_offset = max(0, state.parser_detok_read_offset - 3)
        return delta


def _detokenizer_process_entry(
    model_dir: str,
    input_queue: mp.Queue,
    output_queue: mp.Queue,
    status_queue: mp.Queue,
) -> None:
    """Entry point for the dedicated detokenizer child process."""
    try:
        from pypto_serving.model.tokenizer import load_tokenizer

        tokenizer = load_tokenizer(Path(model_dir))
        engine = DetokenizerEngine(tokenizer)
    except Exception as exc:
        with contextlib.suppress(Exception):
            status_queue.put(("error", str(exc)))
        return

    try:
        status_queue.put(("ok", None))
    except Exception:
        return

    while True:
        try:
            batch = input_queue.get()
        except (EOFError, OSError, KeyboardInterrupt):
            break
        if batch is None:
            break
        try:
            result = engine.process_batch(batch)
            output_queue.put(result)
        except Exception as exc:
            logger.error("Detokenizer process batch failed: %s", exc, exc_info=True)
            with contextlib.suppress(Exception):
                output_queue.put(exc)


class DetokenizerClient:
    """Lifecycle wrapper around a spawned detokenizer child process."""

    def __init__(self, model_dir: str) -> None:
        self._model_dir = model_dir
        ctx = mp.get_context("spawn")
        self._input_queue: mp.Queue = ctx.Queue()
        self._output_queue: mp.Queue = ctx.Queue()
        self._status_queue: mp.Queue = ctx.Queue()
        self._process = ctx.Process(
            target=_detokenizer_process_entry,
            args=(
                model_dir,
                self._input_queue,
                self._output_queue,
                self._status_queue,
            ),
            name="pypto-detokenizer",
            daemon=True,
        )
        self._process.start()

    def wait_ready(self, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        status = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise RuntimeError(f"Detokenizer process failed to initialize within {timeout:g}s")
            try:
                status = self._status_queue.get(timeout=min(0.1, remaining))
                break
            except queue.Empty:
                if not self.is_alive():
                    # Drain once in case the child queued an error right before exiting.
                    with contextlib.suppress(queue.Empty):
                        status = self._status_queue.get_nowait()
                        break
                    self.close()
                    raise RuntimeError("Detokenizer process exited during initialization")
        kind, payload = status
        if kind != "ok":
            self.close()
            raise RuntimeError(f"Detokenizer process failed to load tokenizer: {payload}")
        if not self.is_alive():
            self.close()
            raise RuntimeError("Detokenizer process exited during initialization")

    def is_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def submit_batch(self, batch: DetokStepBatch) -> None:
        self._input_queue.put(batch)

    def get_result(self, timeout: float = 0.2) -> DetokBatchResult | Exception:
        return self._output_queue.get(timeout=timeout)

    def close(self, timeout: float = 5.0) -> None:
        proc = self._process
        self._process = None
        if proc is not None:
            with contextlib.suppress(Exception):
                self._input_queue.put_nowait(None)
            proc.join(timeout=timeout)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
                proc.join(timeout=1.0)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                proc.join(timeout=1.0)
        for q in (self._input_queue, self._output_queue, self._status_queue):
            with contextlib.suppress(Exception):
                q.cancel_join_thread()
            with contextlib.suppress(Exception):
                q.close()
