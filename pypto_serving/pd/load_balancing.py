# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode load estimates for PD reservation placement."""

from dataclasses import dataclass

from pypto_serving.serving.memory.reservation import GroupReservationState


def decode_partition_load(cache, requests, incoming_tokens=0):
    """Rank assigned load first, then use handoff progress to break ties.

    Every assigned request contributes to the primary count or KV length,
    including requests restoring KV before reservation. READY/IN_USE leases
    count fully toward imminent compute, while CONSTRUCTING leases contribute
    their confirmed Prefill fraction. Physical capacity is checked separately.
    """
    loads = _decode_loads(cache, requests)
    short = incoming_tokens * sum(row[2] for row in loads) <= sum(row[3] for row in loads)

    def score(row):
        imminent_count, imminent_tokens, assigned_count, assigned_tokens = row
        if short:
            return assigned_count, imminent_count, -assigned_tokens, -imminent_tokens
        return assigned_tokens, imminent_tokens, assigned_count, imminent_count

    return {partition: score(row) for partition, row in enumerate(loads)}


def _decode_loads(cache, requests):
    loads = [[0.0, 0.0, 0, 0] for _ in range(cache.group_partition_count)]
    reservations = {
        r.request_id: r for r in cache.reservations._group_reservations.values()
    }
    for request_id, partition, length in cache.iter_group_load():
        lease = reservations.get(request_id)
        if lease is None:
            # A restore without a cache owner has yet to receive a reservation.
            weight = float(request_id in cache._group_request_partitions)
        elif lease.state in (GroupReservationState.READY, GroupReservationState.IN_USE):
            weight = 1.0
        elif lease.state is GroupReservationState.CONSTRUCTING:
            entry = requests.get(request_id)
            end = getattr(entry, "end", 0)
            weight = min(1.0, max(0.0, end / lease.prompt_token_count))
        else:
            # Quarantined memory is not executable, but remains fully owned.
            weight = 0.0
        row = loads[partition]
        row[0] += weight
        row[1] += weight * length
        row[2] += 1
        row[3] += length
    return loads


def decode_prefix_score(cache, requests, chunk, *, soft_cap=None):
    """Prefer a short handoff unless it concentrates imminent Decode work."""
    return _DecodePrefixScore(
        _decode_loads(cache, requests), cache._next_group_partition, chunk, soft_cap=soft_cap
    )


def decode_soft_skew_score(
    cache,
    requests,
    *,
    max_skew: int = 4,
    penalty_tokens_per_excess: int = 8192,
):
    """Preserve long Decode prefix locality while shedding short turns from hot DP ranks."""
    loads = _decode_loads(cache, requests)
    min_assigned = min((row[2] for row in loads), default=0)
    return _DecodeSoftSkewScore(
        loads,
        cache._next_group_partition,
        min_assigned,
        max_skew,
        penalty_tokens_per_excess,
    )


@dataclass(frozen=True)
class _DecodeSoftSkewScore:
    loads: list
    first: int
    min_assigned: int
    max_skew: int
    penalty_tokens_per_excess: int

    def __call__(self, partition, hit, restore_bytes=0):
        return self.with_restore(partition, hit, restore_bytes, restore_bytes)

    def with_restore(self, partition, hit, restore_bytes, fresh_bytes):
        imminent, active_tokens, assigned, tokens = self.loads[partition]
        excess = max(0, assigned - (self.min_assigned + self.max_skew))
        penalty = excess * self.penalty_tokens_per_excess
        # Keep hot prefixes on their resident HBM DP rank instead of triggering
        # cross-DP DDR restores on minor load differences, while still preferring
        # any DDR hit over a cold miss (hit == 0).
        ddr_penalty = min(hit // 2, 32768) if restore_bytes > 0 else 0
        return (
            penalty + ddr_penalty - hit,
            restore_bytes > 0,
            assigned,
            imminent,
            restore_bytes,
            fresh_bytes,
            active_tokens,
            tokens,
            (partition - self.first) % len(self.loads),
        )


@dataclass(frozen=True)
class _DecodePrefixScore:
    loads: list
    first: int
    chunk: int
    soft_cap: int | None = None

    def __call__(self, partition, hit, restore_bytes=0):
        return self.with_restore(partition, hit, restore_bytes, restore_bytes)

    def with_restore(self, partition, hit, restore_bytes, fresh_bytes):
        imminent, active_tokens, assigned, tokens = self.loads[partition]
        # Avoid pushing a single partition past its per-partition soft request cap
        # while another partition still has headroom.
        overflow = 1 if (self.soft_cap is not None and assigned >= self.soft_cap) else 0
        # Count both reserved slots and their progress. Bound the price of
        # escaping congestion so a long local prefix still wins.
        penalty = min(1, max(0, assigned + imminent - 2)) * self.chunk
        # Preserve HBM locality first. For equal missing bytes, join an existing LOAD.
        # Only TP2 uses a soft cap. Break ties with coarse history buckets before request count.
        work = assigned + tokens // (256 * 1024) if self.soft_cap is not None else assigned
        return (overflow, penalty - hit, work, assigned, imminent, restore_bytes, fresh_bytes, active_tokens,
                tokens, (partition - self.first) % len(self.loads))
