# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for delta-encoded grouped page tables across engine-worker IPC."""

from __future__ import annotations

from pypto_serving.serving.engine.async_engine import ReplicaEngineCore
from pypto_serving.serving.sched.scheduler import Request, ScheduledRequest, SchedulerOutput
from pypto_serving.serving.server.ipc import decode_command, encode_command
from pypto_serving.serving.server.serving_worker import WorkerProcess


def test_grouped_page_table_ipc_deltas_and_worker_tuple_identity():
    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = set()
    core._worker_sent_pages = {}
    worker = WorkerProcess.__new__(WorkerProcess)

    req = Request(request_id="req-delta", prompt_token_ids=list(range(256)), max_new_tokens=16)

    # Step 1: initial prefill sends full grouped page tables.
    sr1 = ScheduledRequest(
        request=req,
        num_new_tokens=256,
        is_prefill=True,
        block_ids=[],
        block_ids_by_group={"window": [0, 1], "c2a": [10, 11], "c1a": [20, 21]},
        cache_partition=0,
    )
    cmd1 = decode_command(encode_command(core._build_step_command(SchedulerOutput([sr1]), [], step_id=1)))
    assert cmd1.prefill_requests[0].block_ids_by_group == {"window": [0, 1], "c2a": [10, 11], "c1a": [20, 21]}
    assert cmd1.prefill_requests[0].block_ids_delta_by_group == {}
    worker._resolve_step_page_tables(cmd1)
    first_c1a = cmd1.prefill_requests[0].block_ids_by_group["c1a"]
    assert first_c1a == (20, 21)

    # Step 2: steady decode with 0 new pages sends empty deltas and reuses exact tuple identity.
    req.output_token_ids.append(42)
    sr2 = ScheduledRequest(
        request=req,
        num_computed_tokens=256,
        num_new_tokens=1,
        is_prefill=False,
        block_ids=[],
        block_ids_by_group={"window": [0, 1], "c2a": [10, 11], "c1a": [20, 21]},
        cache_partition=0,
    )
    cmd2 = decode_command(encode_command(core._build_step_command(SchedulerOutput([sr2]), [], step_id=2)))
    assert cmd2.decode_requests[0].block_ids_by_group == {}
    assert cmd2.decode_requests[0].block_ids_delta_by_group == {"window": [], "c2a": [], "c1a": []}
    worker._resolve_step_page_tables(cmd2)
    assert cmd2.decode_requests[0].block_ids_by_group["c1a"] is first_c1a

    # Step 3: append 1 page to c2a/c1a and rotate window ring (sends full window, delta c2a/c1a).
    sr3 = ScheduledRequest(
        request=req,
        num_computed_tokens=257,
        num_new_tokens=1,
        is_prefill=False,
        block_ids=[],
        block_ids_by_group={"window": [2, 1], "c2a": [10, 11, 12], "c1a": [20, 21, 22]},
        cache_partition=0,
    )
    cmd3 = decode_command(encode_command(core._build_step_command(SchedulerOutput([sr3]), [], step_id=3)))
    assert cmd3.decode_requests[0].block_ids_by_group == {"window": [2, 1]}
    assert cmd3.decode_requests[0].block_ids_delta_by_group == {"c2a": [12], "c1a": [22]}
    worker._resolve_step_page_tables(cmd3)
    assert cmd3.decode_requests[0].block_ids_by_group == {
        "window": (2, 1),
        "c2a": (10, 11, 12),
        "c1a": (20, 21, 22),
    }

    # Step 4: finish + re-admit same request ID resets cached state cleanly.
    sr4 = ScheduledRequest(
        request=req,
        num_new_tokens=128,
        is_prefill=True,
        block_ids=[],
        block_ids_by_group={"window": [9], "c2a": [90], "c1a": [91]},
        cache_partition=0,
    )
    cmd4 = decode_command(
        encode_command(core._build_step_command(SchedulerOutput([sr4]), finished_ids=["req-delta"], step_id=4))
    )
    assert cmd4.prefill_requests[0].block_ids_by_group == {"window": [9], "c2a": [90], "c1a": [91]}
    assert cmd4.prefill_requests[0].block_ids_delta_by_group == {}
    worker._resolve_step_page_tables(cmd4)
    assert cmd4.prefill_requests[0].block_ids_by_group == {"window": (9,), "c2a": (90,), "c1a": (91,)}
