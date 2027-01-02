# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 task args."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec, SamplingParams

from .topology import MAX_SUPPORTED_REQUESTS_PER_DP
from .weight_loader import LayerPlan


# cache_contract
@dataclass(frozen=True)
class V41CacheGroups:
    window: str
    c2a: str
    c1a: str


def build_cache_groups(layers: tuple[LayerPlan, ...], max_seq_len: int, *,
                       dp_size: int = 8, request_slots: int = 1) -> tuple[KVCacheGroupSpec, ...]:
    """Declare the three scheduler page namespaces from checkpoint producers."""
    if len(layers) != 40 or tuple(layer.layer_id for layer in layers) != tuple(range(40)):
        raise ValueError("V4.1 cache groups require the complete ordered backbone")
    if type(max_seq_len) is not int or max_seq_len <= 0:
        raise ValueError("V4.1 cache groups require a positive context length")
    if type(dp_size) is not int or dp_size <= 0:
        raise ValueError("V4.1 cache groups require a positive DP size")
    if type(request_slots) is not int or not 1 <= request_slots <= MAX_SUPPORTED_REQUESTS_PER_DP:
        raise ValueError(
            f"V4.1 requires 1 to {MAX_SUPPORTED_REQUESTS_PER_DP} request slots per DP partition"
        )
    producers = {
        "window": tuple(range(40)),
        "c2a": tuple(layer.layer_id for layer in layers
                     if layer.mode == "c2a_full" and layer.kv_source == layer.layer_id),
        "c1a": tuple(layer.layer_id for layer in layers
                     if layer.mode == "c1a_full" and layer.kv_source == layer.layer_id),
    }
    groups = tuple(KVCacheGroupSpec(
        name, producers[name], KVCacheSpec(128, 16, ratio),
        min(3, (max_seq_len + 127) // 128) if name == "window" else (max_seq_len + 127) // 128,
        num_partitions=dp_size, max_requests_per_partition=request_slots,
        sliding_window=128 if name == "window" else None,
        prefix_cacheable=name != "window",
    ) for name, ratio in (("window", 1), ("c2a", 2), ("c1a", 1)))
    validate_cache_groups(layers, groups, max_seq_len, dp_size=dp_size)
    return groups


def validate_cache_groups(
    layers: tuple[LayerPlan, ...], groups: tuple[KVCacheGroupSpec, ...], max_seq_len: int,
    *, dp_size: int = 8,
) -> V41CacheGroups:
    """Resolve private rolling window and cacheable full-history families."""
    if len(layers) != 40 or tuple(layer.layer_id for layer in layers) != tuple(range(40)):
        raise ValueError("V4.1 cache contract requires the complete ordered 40-layer backbone")
    if type(max_seq_len) is not int or max_seq_len <= 0:
        raise ValueError("V4.1 cache contract requires a positive sequence capacity")
    if type(dp_size) is not int or dp_size <= 0:
        raise ValueError("V4.1 cache contract requires a positive DP size")
    if (len(groups) != 3 or any(not isinstance(group, KVCacheGroupSpec) for group in groups)
            or len({group.name for group in groups}) != 3):
        raise ValueError("V4.1 requires separate window, C2A and C1A cache groups")

    expected = {
        "window": (tuple(range(40)), 128, 1),
        "c2a": (tuple(layer.layer_id for layer in layers
                      if layer.mode == "c2a_full" and layer.kv_source == layer.layer_id), 128, 2),
        "c1a": (tuple(layer.layer_id for layer in layers
                      if layer.mode == "c1a_full" and layer.kv_source == layer.layer_id), 128, 1),
    }
    if not expected["c2a"][0] or not expected["c1a"][0]:
        raise ValueError("V4.1 cache contract requires C2A and C1A KV producers")
    resolved = {}
    for group in groups:
        matches = [family for family, (owners, _, _) in expected.items()
                   if tuple(group.layer_indices) == owners]
        if len(matches) != 1 or matches[0] in resolved:
            raise ValueError("V4.1 cache groups must match window and KV producer layers")
        family = matches[0]
        _, block_size, ratio = expected[family]
        if (group.spec.block_size != block_size or group.spec.compress_ratio != ratio
                or group.spec.storage_block_size != 128 // ratio or group.num_partitions != dp_size
                or group.sliding_window != (128 if family == "window" else None)
                or group.prefix_cacheable != (family != "window") or group.is_eagle_group
                or type(group.max_requests_per_partition) is not int
                or not 1 <= group.max_requests_per_partition <= MAX_SUPPORTED_REQUESTS_PER_DP
                or group.max_requests_per_partition != groups[0].max_requests_per_partition):
            raise ValueError(f"V4.1 {family} cache page layout disagrees with the lib ABI")
        required = (max_seq_len + block_size - 1) // block_size
        if family == "window":
            required = min(3, required)
        if (group.max_blocks_per_seq < required
                or (group.num_blocks is not None and group.num_blocks < required)):
            raise ValueError(f"V4.1 {family} cache cannot cover max_seq_len")
        resolved[family] = group.name
    return V41CacheGroups(**resolved)


# request_state
@dataclass(frozen=True)
class RequestSlice:
    request_id: str
    partition: int
    state_slot: int
    start: int
    token_ids: tuple[int, ...]
    prompt_length: int
    pages: Mapping[str, tuple[int, ...]]
    shared_prefix_tokens: int = 0
    read_pages: Mapping[str, Mapping[int, int]] = field(default_factory=dict)

    @property
    def end(self):
        return self.start + len(self.token_ids)

    @property
    def starts_prefill(self):
        return self.start == prefill_replay_start(self.shared_prefix_tokens)


def prefill_replay_start(prefix_hit):
    return max(0, prefix_hit - 128)


@dataclass(frozen=True)
class ForwardStep:
    phase: str
    requests: tuple[RequestSlice, ...]
    epoch: int
    sampling_params: Mapping[str, SamplingParams] = field(default_factory=dict)

    @property
    def token_ids(self):
        return tuple(token for request in self.requests for token in request.token_ids)

    @property
    def positions(self):
        return tuple(p for request in self.requests for p in range(request.start, request.end))

    @property
    def request_rows(self):
        return tuple(i for i, request in enumerate(self.requests) for _ in request.token_ids)

    @property
    def terminal_prefill(self):
        return tuple(request.end == request.prompt_length for request in self.requests)


@dataclass(frozen=True)
class DecoderTailPlan:
    """Describe the decoder rows needed to finish one prefill request.

    ``replay_rows`` are indices into the request's current encoder chunk. The
    final replay interval is split naturally across chunks; each invocation
    contributes only its intersection with that interval.
    """

    terminal: bool
    replay_start: int
    positions: tuple[int, ...]
    replay_rows: tuple[int, ...]
    cross_chunk_positions: tuple[int, ...]

    @property
    def decoder_count(self) -> int:
        return len(self.positions)

    @property
    def has_cross_chunk_prefix(self) -> bool:
        """Whether earlier chunks contribute rows to this replay interval."""
        return bool(self.cross_chunk_positions)


def plan_decoder_tail(request: RequestSlice, *, window: int = 128) -> DecoderTailPlan:
    """Build the absolute decoder tail for a request's current prefill chunk.

    Each chunk contributes its overlap with the last ``window`` source
    positions. Later chunks continue from the Decoder SWA state established
    by earlier chunks in that interval.
    """
    if type(window) is not int or window <= 0:
        raise ValueError("decoder tail window must be a positive integer")
    if (request.start < 0 or request.end <= request.start or
            request.prompt_length < request.end):
        raise ValueError("request extent is invalid for decoder tail planning")
    terminal = request.end == request.prompt_length
    tail_start = max(0, request.prompt_length - window)
    end = min(request.end, request.prompt_length)
    start = max(request.start, tail_start)
    positions = tuple(range(start, end)) if start < end else ()
    replay_rows = tuple(position - request.start for position in positions)
    cross_chunk = tuple(range(tail_start, min(request.start, end))) if request.start > tail_start else ()
    return DecoderTailPlan(terminal, tail_start, positions, replay_rows, cross_chunk)


@dataclass(frozen=True)
class DecoderReplayBatchPlan:
    """Packed per-rank decoder replay metadata for one forward step."""

    encoder_counts: tuple[int, ...]
    decoder_counts: tuple[int, ...]
    replay_rows: tuple[tuple[int, ...], ...]
    request_plans: tuple[DecoderTailPlan, ...]

    @property
    def has_cross_chunk_prefix(self) -> bool:
        return any(plan.has_cross_chunk_prefix for plan in self.request_plans)


def plan_decoder_replay_batch(
    requests: tuple[RequestSlice, ...] | list[RequestSlice],
    partitions: int,
    *,
    window: int = 128,
) -> DecoderReplayBatchPlan:
    """Pack tail rows in request order, preserving each DP partition's layout."""
    if type(partitions) is not int or partitions <= 0:
        raise ValueError("decoder replay partitions must be positive")
    encoder_counts = [0] * partitions
    decoder_counts = [0] * partitions
    packed_rows = [[] for _ in range(partitions)]
    plans = []
    for request in requests:
        if type(request.partition) is not int or not 0 <= request.partition < partitions:
            raise ValueError("request partition is outside decoder replay layout")
        offset = encoder_counts[request.partition]
        plan = plan_decoder_tail(request, window=window)
        plans.append(plan)
        packed_rows[request.partition].extend(offset + row for row in plan.replay_rows)
        encoder_counts[request.partition] += len(request.token_ids)
        decoder_counts[request.partition] += plan.decoder_count
    return DecoderReplayBatchPlan(
        tuple(encoder_counts), tuple(decoder_counts),
        tuple(tuple(rows) for rows in packed_rows), tuple(plans),
    )


@dataclass
class RequestProgress:
    partition: int
    slot: int
    prompt_length: int
    length: int = 0
    pages: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    shared_prefix_tokens: int = 0
    generation: int = 1
    anchor_token: int | None = None
    awaiting_import: bool = False


class RequestLedger:
    """Bounded FIFO in-flight batch ledger; slots survive omission and reordering."""
    def __init__(self, *, max_requests, max_seq_len, partitions=8, sliding_groups=()):
        if any(type(v) is not int or v <= 0 for v in (max_requests, max_seq_len, partitions)):
            raise ValueError("request capacities must be positive integers")
        self.max_seq_len = max_seq_len
        self.owners = {}
        self._generations = [[1] * max_requests for _ in range(partitions)]
        self.free = [list(range(max_requests - 1, -1, -1)) for _ in range(partitions)]
        self._in_flight: deque[ForwardStep] = deque()
        self.epoch = 1
        self.poisoned = False
        self.sliding_groups = frozenset(sliding_groups)
        # Incremental exact page-ownership indices for committed owners:
        # - _non_sliding_index[(partition, group, page)] -> {req_id: (immutable, index)}
        # - _sliding_index[(partition, group, page)] -> {req_id, ...}
        self._non_sliding_index: dict[tuple[int, str, int], dict[str, tuple[bool, int]]] = {}
        self._sliding_index: dict[tuple[int, str, int], set[str]] = {}
        self._in_flight_max_adv: dict[str, int] = {}
        self._in_flight_min_adv: dict[str, int] = {}

    @property
    def pending(self) -> ForwardStep | None:
        return self._in_flight[0] if self._in_flight else None

    @property
    def in_flight(self) -> tuple[ForwardStep, ...]:
        return tuple(self._in_flight)

    def reserve_import(self, request, partition, prompt_length) -> RequestProgress | None:
        """Reserve a compressor slot or return None for a full partition without taking a lease."""
        if self.poisoned:
            raise RuntimeError("cannot reserve state on an unavailable V4.1 ledger")
        if (not isinstance(request, str) or not request or request in self.owners
                or type(partition) is not int or not 0 <= partition < len(self.free)
                or type(prompt_length) is not int or not 0 < prompt_length <= self.max_seq_len):
            raise ValueError("invalid V4.1 state reservation")
        if not self.free[partition]:
            return None
        slot = self.free[partition].pop()
        owner = RequestProgress(partition, slot, prompt_length,
                                generation=self._generations[partition][slot] + 1, awaiting_import=True)
        self.owners[request] = owner
        return owner

    def commit_import(self, request, tokens, pages, prefix_hit):
        """Adopt confirmed pages and state without local Prefill or a slot reset."""
        owner = self.owners[request]
        if self.poisoned:
            raise RuntimeError("cannot commit state on an unavailable V4.1 ledger")
        token_count = tokens if type(tokens) is int else len(tokens)
        if (not owner.awaiting_import or token_count != owner.prompt_length
                or type(prefix_hit) is not int or not 0 <= prefix_hit <= owner.prompt_length or prefix_hit % 128
                or not self.sliding_groups <= pages.keys()
                or any(not ids or any(type(page) is not int or page < 0 for page in ids)
                       for ids in pages.values())):
            raise ValueError("invalid imported V4.1 request state")
        pages = MappingProxyType({name: tuple(ids) for name, ids in pages.items()})
        span = RequestSlice(request, owner.partition, owner.slot, owner.prompt_length, (), owner.prompt_length, pages)
        self._validate_page_ownership((span,))
        self._index_update_owner(request, owner, owner.length, owner.pages, owner.prompt_length, pages)
        owner.pages = pages
        owner.shared_prefix_tokens = prefix_hit
        owner.length = owner.prompt_length
        owner.awaiting_import = False

    def _in_flight_request_ids(self) -> set[str]:
        return set(self._in_flight_min_adv)

    def _in_flight_max_advance(self, request_id: str) -> int:
        return self._in_flight_max_adv.get(request_id, 0)

    def _in_flight_min_advance(self, request_id: str) -> int:
        return self._in_flight_min_adv.get(request_id, 0)

    def _record_in_flight_step(self, step: ForwardStep) -> None:
        self._in_flight.append(step)
        max_adv = self._in_flight_max_adv
        min_adv = self._in_flight_min_adv
        for req in step.requests:
            key = req.request_id
            max_adv[key] = max_adv.get(key, 0) + len(req.token_ids)
            min_adv[key] = min_adv.get(key, 0) + 1

    def _pop_in_flight_step(self, step: ForwardStep) -> None:
        max_adv = self._in_flight_max_adv
        min_adv = self._in_flight_min_adv
        for req in step.requests:
            key = req.request_id
            rem_min = min_adv[key] - 1
            if rem_min <= 0:
                del min_adv[key]
                max_adv.pop(key, None)
            else:
                min_adv[key] = rem_min
                max_adv[key] -= len(req.token_ids)

    def _index_remove_owner(self, key: str, owner: RequestProgress) -> None:
        partition = owner.partition
        non_sliding = self._non_sliding_index
        sliding = self._sliding_index
        sliding_groups = self.sliding_groups
        for group, pages in owner.pages.items():
            if group in sliding_groups:
                for page in pages:
                    addr = (partition, group, page)
                    holders = sliding.get(addr)
                    if holders is not None:
                        holders.discard(key)
                        if not holders:
                            del sliding[addr]
            else:
                for page in pages:
                    addr = (partition, group, page)
                    holders = non_sliding.get(addr)
                    if holders is not None:
                        holders.pop(key, None)
                        if not holders:
                            del non_sliding[addr]

    def _index_update_owner(
        self,
        key: str,
        owner: RequestProgress,
        prev_length: int,
        prev_pages: Mapping[str, tuple[int, ...]],
        next_length: int,
        next_pages: Mapping[str, tuple[int, ...]],
    ) -> None:
        partition = owner.partition
        non_sliding = self._non_sliding_index
        sliding = self._sliding_index
        sliding_groups = self.sliding_groups
        prev_imm = max(prev_length, owner.shared_prefix_tokens) // 128
        next_imm = max(next_length, owner.shared_prefix_tokens) // 128

        for group, pages in next_pages.items():
            old_pages = prev_pages.get(group, ())
            if group in sliding_groups:
                if pages == old_pages:
                    continue
                for page in old_pages:
                    addr = (partition, group, page)
                    holders = sliding.get(addr)
                    if holders is not None:
                        holders.discard(key)
                        if not holders:
                            del sliding[addr]
                for page in pages:
                    addr = (partition, group, page)
                    holders = sliding.get(addr)
                    if holders is None:
                        sliding[addr] = {key}
                    else:
                        holders.add(key)
            else:
                old_len = len(old_pages)
                new_len = len(pages)
                if old_len and pages[:old_len] == old_pages:
                    # Common case: append-only continuation.
                    if next_imm > prev_imm:
                        end_flip = min(next_imm, old_len)
                        for idx in range(prev_imm, end_flip):
                            holders = non_sliding.get((partition, group, pages[idx]))
                            if holders is not None:
                                holders[key] = (True, idx)
                    if new_len > old_len:
                        for idx in range(old_len, new_len):
                            addr = (partition, group, pages[idx])
                            entry = (idx < next_imm, idx)
                            holders = non_sliding.get(addr)
                            if holders is None:
                                non_sliding[addr] = {key: entry}
                            else:
                                holders[key] = entry
                else:
                    # Full group replacement (e.g. abort merge or initial commit).
                    for page in old_pages:
                        addr = (partition, group, page)
                        holders = non_sliding.get(addr)
                        if holders is not None:
                            holders.pop(key, None)
                            if not holders:
                                del non_sliding[addr]
                    for idx, page in enumerate(pages):
                        addr = (partition, group, page)
                        entry = (idx < next_imm, idx)
                        holders = non_sliding.get(addr)
                        if holders is None:
                            non_sliding[addr] = {key: entry}
                        else:
                            holders[key] = entry

        # Remove any groups present in prev_pages that disappeared from next_pages.
        if len(prev_pages) > len(next_pages) or not (prev_pages.keys() <= next_pages.keys()):
            for group, old_pages in prev_pages.items():
                if group in next_pages:
                    continue
                if group in sliding_groups:
                    for page in old_pages:
                        addr = (partition, group, page)
                        holders = sliding.get(addr)
                        if holders is not None:
                            holders.discard(key)
                            if not holders:
                                del sliding[addr]
                else:
                    for page in old_pages:
                        addr = (partition, group, page)
                        holders = non_sliding.get(addr)
                        if holders is not None:
                            holders.pop(key, None)
                            if not holders:
                                del non_sliding[addr]

    def _latest_pages(self, request_id: str, owner: RequestProgress) -> Mapping[str, tuple[int, ...]]:
        for step in reversed(self._in_flight):
            for request in step.requests:
                if request.request_id == request_id:
                    return request.pages
        return owner.pages

    def _in_flight_prefill_end(self, request_id: str) -> int | None:
        for step in reversed(self._in_flight):
            if step.phase != "prefill":
                continue
            for request in step.requests:
                if request.request_id == request_id:
                    return request.end
        return None

    def _validate_page_ownership(self, slices):
        """Retain full-history pages even when their owner is absent this step.

        Continuations must preserve their committed full-history pages. For a
        scheduled request, the scheduler may rotate its sliding window and
        reassign a retired page within the same batch. Validate sliding-window
        ownership against the new tables for scheduled requests.
        """
        owners = self.owners
        # O(batch) fast path: when every scheduled request reuses its exact
        # committed page table object (and any in-flight step for those requests
        # also kept that exact table), every sliding and non-sliding page is
        # already validated and exclusively owned in the committed index.
        all_committed_unchanged = True
        for request in slices:
            owner = owners.get(request.request_id)
            if owner is None or request.pages is not owner.pages:
                all_committed_unchanged = False
                break
        if all_committed_unchanged:
            scheduled = {request.request_id for request in slices}
            in_flight_ok = True
            for step in self._in_flight:
                for in_flight_req in step.requests:
                    req_id = in_flight_req.request_id
                    if req_id in scheduled and in_flight_req.pages is not owners[req_id].pages:
                        in_flight_ok = False
                        break
                if not in_flight_ok:
                    break
            if in_flight_ok:
                return
        else:
            scheduled = {request.request_id for request in slices}
        sliding_groups = self.sliding_groups
        non_sliding_index = self._non_sliding_index
        sliding_index = self._sliding_index

        # Build compact maps from in-flight steps (at most max_in_flight - 1, typically 0 or 1).
        in_flight_latest: dict[str, Mapping[str, tuple[int, ...]]] = {}
        in_flight_non_sliding: dict[tuple[int, str, int], list[tuple[str, bool, int]]] = {}
        in_flight_sliding: dict[tuple[int, str, int], set[str]] = {}
        for step in self._in_flight:
            for in_flight_req in step.requests:
                req_id = in_flight_req.request_id
                in_flight_latest[req_id] = in_flight_req.pages
                owner = owners.get(req_id)
                owner_pages = owner.pages if owner is not None else None
                in_sched = req_id in scheduled
                part = in_flight_req.partition
                imm_bound = max(in_flight_req.shared_prefix_tokens, in_flight_req.start) // 128
                for group, pages in in_flight_req.pages.items():
                    if group in sliding_groups:
                        if in_sched:
                            continue
                        for page in pages:
                            addr = (part, group, page)
                            holders = in_flight_sliding.get(addr)
                            if holders is None:
                                in_flight_sliding[addr] = {req_id}
                            else:
                                holders.add(req_id)
                    else:
                        committed = owner_pages.get(group, ()) if owner_pages is not None else ()
                        if pages is committed:
                            continue
                        committed_len = len(committed)
                        start_idx = committed_len if (committed_len and pages[:committed_len] == committed) else 0
                        for idx in range(start_idx, len(pages)):
                            addr = (part, group, pages[idx])
                            in_flight_non_sliding.setdefault(addr, []).append((req_id, idx < imm_bound, idx))

        batch_non_sliding: dict[tuple[int, str, int], list[tuple[str, bool, int]]] = {}
        batch_sliding: dict[tuple[int, str, int], str] = {}

        for request in slices:
            req_id = request.request_id
            part = request.partition
            owner = owners.get(req_id)
            latest_pages = in_flight_latest.get(req_id)
            if latest_pages is None and owner is not None:
                latest_pages = owner.pages

            if owner is not None and latest_pages is not None:
                for group, previous in latest_pages.items():
                    if group in sliding_groups:
                        continue
                    current = request.pages.get(group, ())
                    prev_len = len(previous)
                    if len(current) < prev_len or (
                        current is not previous and current[:prev_len] != previous
                    ):
                        raise ValueError("continuation must preserve committed full-history pages")

            imm_bound = max(request.shared_prefix_tokens, request.start) // 128
            for group, pages in request.pages.items():
                if group in sliding_groups:
                    prev_sliding = () if latest_pages is None else latest_pages.get(group, ())
                    if pages is not prev_sliding and len(pages) > 1 and len(set(pages)) != len(pages):
                        raise ValueError("request must not alias its own cache pages")
                    for page in pages:
                        addr = (part, group, page)
                        existing_holders = sliding_index.get(addr)
                        if existing_holders is not None:
                            for other_key in existing_holders:
                                if other_key != req_id and other_key not in scheduled:
                                    raise ValueError("cache page belongs to another live request")
                        in_flight_holders = in_flight_sliding.get(addr)
                        if in_flight_holders is not None:
                            for other_key in in_flight_holders:
                                if other_key != req_id:
                                    raise ValueError("cache page belongs to another live request")
                        batch_holder = batch_sliding.get(addr)
                        if batch_holder is not None and batch_holder != req_id:
                            raise ValueError("cache page belongs to another live request")
                        batch_sliding[addr] = req_id
                else:
                    previous = () if latest_pages is None else latest_pages.get(group, ())
                    if pages is previous:
                        continue
                    prev_len = len(previous)
                    # Unchanged prefix pages [0:prev_len] were already validated for
                    # self-uniqueness and ownership when first admitted; only check
                    # newly added tail pages [prev_len:len(pages)].
                    if len(pages) == prev_len and (prev_len == 0 or pages == previous):
                        continue
                    if prev_len == 0:
                        if len(pages) > 1 and len(set(pages)) != len(pages):
                            raise ValueError("request must not alias its own cache pages")
                    elif len(pages) - prev_len <= 4:
                        for idx in range(prev_len, len(pages)):
                            page = pages[idx]
                            if page in previous:
                                raise ValueError("request must not alias its own cache pages")
                            for prior in range(prev_len, idx):
                                if pages[prior] == page:
                                    raise ValueError("request must not alias its own cache pages")
                    else:
                        prev_set = set(previous)
                        for idx in range(prev_len, len(pages)):
                            page = pages[idx]
                            if page in prev_set:
                                raise ValueError("request must not alias its own cache pages")
                            prev_set.add(page)
                    for idx in range(prev_len, len(pages)):
                        page = pages[idx]
                        addr = (part, group, page)
                        immutable = idx < imm_bound
                        committed_holders = non_sliding_index.get(addr)
                        if committed_holders is not None:
                            for other_key, (prev_imm, prev_idx) in committed_holders.items():
                                if other_key != req_id and not (immutable and prev_imm and idx == prev_idx):
                                    raise ValueError("cache page belongs to another live request")
                        if in_flight_non_sliding:
                            for other_key, prev_imm, prev_idx in in_flight_non_sliding.get(addr, ()):
                                if other_key != req_id and not (immutable and prev_imm and idx == prev_idx):
                                    raise ValueError("cache page belongs to another live request")
                        if batch_non_sliding:
                            for other_key, prev_imm, prev_idx in batch_non_sliding.get(addr, ()):
                                if other_key != req_id and not (immutable and prev_imm and idx == prev_idx):
                                    raise ValueError("cache page belongs to another live request")
                        batch_non_sliding.setdefault(addr, []).append((req_id, immutable, idx))

    def begin_prefill(
        self, requests, *, prefix_cache_hits=None, sampling_params=None,
        max_in_flight: int = 1, allow_new_in_flight: bool = False,
    ):
        """Validate the complete batch before taking ownership of any new slot.

        Each item is (request_id, partition, start, token_ids, prompt_length, pages,
        optional pre-rebind read pages).
        Input order is retained for output mapping; it never determines state slots.
        """
        if self.poisoned:
            raise RuntimeError("session requires recovery after device reset failure")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive integer")
        if len(self._in_flight) >= max_in_flight:
            raise RuntimeError("a request batch is already in flight")
        if any(step.phase != "prefill" for step in self._in_flight):
            raise RuntimeError("cannot pipeline prefill behind an in-flight decode")
        if not requests or len({r[0] for r in requests}) != len(requests):
            raise ValueError("batch must contain distinct request IDs")
        available = [list(slots) for slots in self.free]
        prefix_cache_hits = {} if prefix_cache_hits is None else prefix_cache_hits
        additions, slices = {}, []
        for item in requests:
            if len(item) == 6:
                key, partition, start, tokens, prompt_length, pages = item
                read_pages = {}
            elif len(item) == 7:
                key, partition, start, tokens, prompt_length, pages, read_pages = item
            else:
                raise ValueError("prefill request tuple has an invalid arity")
            if not isinstance(key, str) or not key:
                raise ValueError("request ID must be nonempty")
            if type(partition) is not int or not 0 <= partition < len(available):
                raise ValueError("invalid DP cache partition")
            if any(type(v) is not int for v in (start, prompt_length)):
                raise ValueError("positions and prompt length must be integers")
            if not tokens or not 0 <= start < start + len(tokens) <= prompt_length <= self.max_seq_len:
                raise ValueError("invalid prefill extent")
            owner = self.owners.get(key)
            if owner is not None and owner.awaiting_import:
                raise ValueError("cannot run Prefill on a pending imported request")
            shared = prefix_cache_hits.get(key, 0 if owner is None else owner.shared_prefix_tokens)
            if type(shared) is not int or shared < 0 or shared % 128 or shared >= prompt_length:
                raise ValueError("prefix hit must be a 128-token boundary strictly before the prompt end")
            if owner is None:
                if self._in_flight and not allow_new_in_flight:
                    raise RuntimeError("cannot admit a new prefill request while another prefill is in flight")
                if start != prefill_replay_start(shared):
                    raise ValueError("prefill must start at zero or one replay block before the prefix boundary")
                if not available[partition]:
                    raise ValueError("compressor state slot capacity exhausted")
                slot = available[partition].pop()
                owner = RequestProgress(partition, slot, prompt_length, length=start,
                                        shared_prefix_tokens=shared,
                                        generation=self._generations[partition][slot] + 1)
                additions[key] = owner
            if owner.shared_prefix_tokens != shared:
                raise ValueError("request prefix boundary changed")
            in_flight_end = self._in_flight_prefill_end(key) if self._in_flight else None
            expected_start = owner.length if in_flight_end is None else in_flight_end
            if owner.partition != partition or expected_start != start or owner.prompt_length != prompt_length:
                raise ValueError("request partition, committed position or prompt length changed")
            if expected_start == owner.prompt_length:
                raise ValueError("prefill already completed")
            owner_pages = owner.pages
            if pages is owner_pages or (
                isinstance(owner_pages, MappingProxyType)
                and len(pages) == len(owner_pages)
                and all(pages.get(name) is owner_pages[name] for name in owner_pages)
            ):
                immutable_pages = owner_pages
            elif isinstance(pages, MappingProxyType) and all(
                type(ids) is tuple for ids in pages.values()
            ):
                immutable_pages = pages
            else:
                immutable_pages = MappingProxyType({
                    name: ids if type(ids) is tuple else tuple(ids) for name, ids in pages.items()
                })
            slices.append(RequestSlice(key, partition, owner.slot, start, tuple(tokens),
                                       prompt_length, immutable_pages, shared, read_pages))
        self._validate_page_ownership(slices)
        self.free = available
        self.owners.update(additions)
        step = ForwardStep("prefill", tuple(slices), self.epoch,
                           sampling_params=MappingProxyType(dict(sampling_params or {})))
        self._record_in_flight_step(step)
        return step

    def begin_decode(self, requests, *, drafts=None, sampling_params=None,
                     max_in_flight: int = 1, optimistic: bool = False):
        if self.poisoned:
            raise RuntimeError("session requires recovery after device reset failure")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive integer")
        if len(self._in_flight) >= max_in_flight:
            raise RuntimeError("a request batch is already in flight")
        if any(step.phase != "decode" for step in self._in_flight):
            raise RuntimeError("cannot pipeline decode behind an in-flight prefill")
        if not requests or len({r[0] for r in requests}) != len(requests):
            raise ValueError("batch must contain distinct request IDs")
        slices = []
        for key, partition, start, token, pages in requests:
            owner = self.owners.get(key)
            if owner is None or owner.length < owner.prompt_length:
                raise ValueError("decode requires a completed prefill for the same request")
            if type(start) is not int or owner.partition != partition:
                raise ValueError("decode must continue at the committed position and DP partition")
            if optimistic:
                max_advance = self._in_flight_max_advance(key)
                if not owner.length <= start <= owner.length + max_advance:
                    raise ValueError("decode must continue at the committed position and DP partition")
            elif owner.length != start:
                raise ValueError("decode must continue at the committed position and DP partition")
            tokens = (token, *(() if drafts is None else drafts[key]))
            if optimistic:
                min_anchor = owner.length + self._in_flight_min_advance(key)
                if start >= self.max_seq_len or min_anchor + len(tokens) > self.max_seq_len:
                    raise ValueError("decode exceeds sequence capacity")
            elif start + len(tokens) > self.max_seq_len:
                raise ValueError("decode exceeds sequence capacity")
            owner_pages = owner.pages
            if pages is owner_pages or (
                isinstance(owner_pages, MappingProxyType)
                and len(pages) == len(owner_pages)
                and all(pages.get(name) is owner_pages[name] for name in owner_pages)
            ):
                immutable_pages = owner_pages
            elif isinstance(pages, MappingProxyType) and all(
                type(ids) is tuple for ids in pages.values()
            ):
                immutable_pages = pages
            else:
                immutable_pages = MappingProxyType({
                    name: ids if type(ids) is tuple else tuple(ids) for name, ids in pages.items()
                })
            slices.append(RequestSlice(key, partition, owner.slot, start, tokens, owner.prompt_length,
                                       immutable_pages, owner.shared_prefix_tokens))
        self._validate_page_ownership(slices)
        step = ForwardStep("decode", tuple(slices), self.epoch,
                           sampling_params=MappingProxyType(dict(sampling_params or {})))
        self._record_in_flight_step(step)
        return step

    def validate_commit(self, step, *, accepted_counts=None):
        """Validate a FIFO step completion without mutating ledger state."""
        if not self._in_flight or step is not self._in_flight[0]:
            raise ValueError("stale or foreign forward completion")
        counts = ([len(request.token_ids) for request in step.requests]
                  if accepted_counts is None else list(accepted_counts))
        if len(counts) != len(step.requests) or any(
            type(count) is not int or not 1 <= count <= len(request.token_ids)
            for request, count in zip(step.requests, counts)
        ):
            raise ValueError("accepted counts must fit each dispatched token span")
        updates = []
        for request, count in zip(step.requests, counts):
            owner = self.owners[request.request_id]
            next_length = (
                request.start + count if step.phase == "prefill" else owner.length + count
            )
            if next_length > self.max_seq_len:
                raise ValueError("committed decode exceeds sequence capacity")
            updates.append((owner, next_length, request.pages))
        return updates

    def commit(self, step, *, accepted_counts=None):
        updates = self.validate_commit(step, accepted_counts=accepted_counts)
        for request, (owner, next_length, pages) in zip(step.requests, updates):
            # Rejected proposals still wrote the reserved pages. Retain all
            # ownership until release, but advance only the accepted prefix.
            prev_length, prev_pages = owner.length, owner.pages
            owner.length, owner.pages = next_length, pages
            self._index_update_owner(
                request.request_id, owner, prev_length, prev_pages, next_length, pages
            )
        self._in_flight.popleft()
        self._pop_in_flight_step(step)
        self.epoch += 1

    def release(self, request_ids, reset, *, insert_front: bool = False):
        """reset is synchronous; failed reset retains ownership and poisons reuse."""
        in_flight_ids = self._in_flight_request_ids()
        ordered_ids = tuple(dict.fromkeys(request_ids))
        if any(key in in_flight_ids for key in ordered_ids):
            raise RuntimeError("cannot release an in-flight batch")
        for key in ordered_ids:
            owner = self.owners.get(key)
            if owner is None:
                continue
            try:
                reset(key, owner)
            except Exception:
                self.poisoned = True
                raise
            self._index_remove_owner(key, owner)
            self._generations[owner.partition][owner.slot] = owner.generation + 1
            del self.owners[key]
            if insert_front:
                self.free[owner.partition].insert(0, owner.slot)
            else:
                self.free[owner.partition].append(owner.slot)

    def detach_for_deferred_reset(self, request_ids):
        """Detach finished requests from ownership/page indices while quarantining their slots.

        Frees KV page ownership immediately so concurrent decode steps may reuse freed blocks,
        while keeping hardware state slots out of ``free`` until a synchronous reset completes.
        """
        in_flight_ids = self._in_flight_request_ids()
        ordered_ids = tuple(dict.fromkeys(request_ids))
        if any(key in in_flight_ids for key in ordered_ids):
            raise RuntimeError("cannot release an in-flight batch")
        detached = []
        for key in ordered_ids:
            owner = self.owners.pop(key, None)
            if owner is None:
                continue
            self._index_remove_owner(key, owner)
            detached.append((key, owner))
        return detached

    def finish_deferred_reset(self, key, owner, reset):
        """Run the synchronous slot reset for a detached owner and return its slot."""
        try:
            reset(key, owner)
        except Exception:
            self.poisoned = True
            raise
        self._generations[owner.partition][owner.slot] = owner.generation + 1
        # Insert at the front of the free list so LIFO prefill slot predictions remain valid.
        self.free[owner.partition].insert(0, owner.slot)

    def cancel_unsubmitted(self, step, *, new_requests=()):
        """Roll back a step that failed host preparation before device submission."""
        idx = next((i for i, queued in enumerate(self._in_flight) if queued is step), None)
        if idx is None:
            raise ValueError("stale or foreign unsubmitted forward")
        del self._in_flight[idx]
        self._pop_in_flight_step(step)
        if new_requests:
            still_in_flight = self._in_flight_request_ids()
            ordered_new = tuple(dict.fromkeys(new_requests))
            if any(key in still_in_flight for key in ordered_new):
                raise RuntimeError("cannot roll back a new request still referenced in flight")
            for key in reversed(ordered_new):
                owner = self.owners.pop(key, None)
                if owner is None:
                    continue
                self._index_remove_owner(key, owner)
                self._generations[owner.partition][owner.slot] = owner.generation
                self.free[owner.partition].append(owner.slot)

    def abort(self, step, reset, *, defer_reset: bool = False):
        idx = next((i for i, queued in enumerate(self._in_flight) if queued is step), None)
        if idx is None:
            raise ValueError("stale or foreign failed forward")
        del self._in_flight[idx]
        self._pop_in_flight_step(step)
        for request in step.requests:
            owner = self.owners[request.request_id]
            prev_pages = owner.pages
            names = prev_pages.keys() | request.pages.keys()
            merged_pages = MappingProxyType({name: tuple(dict.fromkeys(
                (*prev_pages.get(name, ()), *request.pages.get(name, ())))) for name in names})
            owner.pages = merged_pages
            self._index_update_owner(
                request.request_id, owner, owner.length, prev_pages, owner.length, merged_pages
            )
        # All layer/cache writes are potentially partial. Release requests no
        # longer referenced by remaining in-flight steps immediately, and defer
        # only those still in flight while poisoning the ledger. When
        # defer_reset is requested (e.g. another step is still executing on
        # device), avoid issuing synchronous device resets and poison instead.
        still_in_flight = self._in_flight_request_ids()
        affected = [r.request_id for r in step.requests]
        if defer_reset:
            deferred = affected
            releasable = []
        else:
            deferred = [key for key in affected if key in still_in_flight]
            releasable = [key for key in affected if key not in still_in_flight]
        if releasable:
            self.release(releasable, reset)
        if deferred:
            self.poisoned = True
        self.epoch += 1
