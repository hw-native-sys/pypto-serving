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
    """Separate runnable work from future receivers without ignoring capacity.

    READY/IN_USE leases contribute fully to compute pressure. CONSTRUCTING
    leases contribute by confirmed Prefill progress, exposed by the existing
    handoff protocol. Their full ownership always constrains slots and pages;
    total owners/lengths also break compute ties to spread future arrivals.
    """
    loads = [[0.0, 0.0, 0, 0] for _ in range(cache.group_partition_count)]
    reservations = {
        r.request_id: r for r in cache.reservations._group_reservations.values()
    }
    for request_id, partition in cache._group_request_partitions.items():
        length = cache._group_request_tokens.get(request_id, 0)
        lease = reservations.get(request_id)
        if lease is None or lease.state in (GroupReservationState.READY, GroupReservationState.IN_USE):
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
    short = incoming_tokens * sum(row[0] for row in loads) <= sum(row[1] for row in loads)
    if observation is not None:
        observation["short_sequence"] = short
    return {
        p: (*((row[0], -row[1]) if short else (row[1], row[0])), row[2], row[3])
        for p, row in enumerate(loads)
    }
