# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode load estimates for PD reservation placement."""

from pypto_serving.serving.memory.reservation import GroupReservationState


def decode_partition_load(cache, requests, incoming_tokens=0, observation=None):
    """Rank assigned load first, then use handoff progress to break ties.

    Every assigned request contributes to the primary count or KV length,
    including requests restoring KV before reservation. READY/IN_USE leases
    count fully toward imminent compute, while CONSTRUCTING leases contribute
    their confirmed Prefill fraction. Physical capacity is checked separately.
    """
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
    short = incoming_tokens * sum(row[2] for row in loads) <= sum(row[3] for row in loads)
    if observation is not None:
        observation["short_sequence"] = short

    def score(row):
        imminent_count, imminent_tokens, assigned_count, assigned_tokens = row
        if short:
            return assigned_count, imminent_count, -assigned_tokens, -imminent_tokens
        return assigned_tokens, imminent_tokens, assigned_count, imminent_count

    return {partition: score(row) for partition, row in enumerate(loads)}
