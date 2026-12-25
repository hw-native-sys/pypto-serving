# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for shared PD transfer/planner and async worker hooks."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd import hccs_native
from pypto_serving.pd.adapter import DeepSeekDSpark
from pypto_serving.pd.planner import Geometry, plan_chunk
from pypto_serving.pd.protocol import Binding, Component, Contract, Placement, digest
from pypto_serving.pd.transfer import Region, TransferWorker
from pypto_serving.pd.integration import Chunk
from pypto_serving.serving.server.ipc import PrefillRequest
from pypto_serving.serving.server.serving_worker import WorkerProcess


def test_deepseek_dspark_adapter_defaults_unchanged():
    assert DeepSeekDSpark.partial_pages is False
    assert DeepSeekDSpark.requires_speculative_pd is True
    assert DeepSeekDSpark.needs_prompt_history is False


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("src,dst,full,partial", [
    ((1, 2), (3, 4), 1, 1), ((2, 1), (4, 3), 1, 2), ((1, 2), (4, 3), 2, 2), ((2, 1), (3, 4), 2, 2),
])
def test_plan_chunk_partial_pages_trims_final_page_only_when_enabled(native, src, dst, full, partial):
    group = KVCacheGroupSpec(
        name="kv",
        layer_indices=(0,),
        spec=KVCacheSpec(block_size=128, page_size_bytes=128 * 64),
        max_blocks_per_seq=8,
        num_blocks=8,
        num_partitions=1,
    )
    contract = Contract(
        adapter="test",
        model="test",
        layout="v1",
        components=(Component("kv", "kv", "kv", False),),
    )
    geo = (Geometry("kv", (0,), 8, 128, 64, "torch.uint8"),)
    binding = Binding("req-1", ("p", "b", "r"), ("d", "b", "r"), "request")
    chunk = Chunk("req-1", 0, 0, 133, True, 7, {"kv": src}, 0, {})
    placement = Placement("req-1", 0, 0, {"kv": dst}, {})
    for clip, count in ((False, full), (True, partial)):
        plan = plan_chunk(binding, chunk, placement, contract, (group,), geo, geo, 0, ((0, 0),), "dig", {},
                          partial_pages=clip, native=hccs_native.load() if native else None)
        assert digest(plan) == digest(msgspec.to_builtins(plan))
        assert len(plan.copies) == count
        assert sum(c.length for c in plan.copies) == (133 if clip else 256) * 64
        # Compare every row pair, including the case where the short tail sorts first.
        actual = [(c.source_offset + i, c.destination_offset + i)
                  for c in plan.copies for i in range(0, c.length, 64)]
        expected = [(s * 8192 + i * 64, d * 8192 + i * 64)
                    for s, d, n in zip(src, dst, (128, 5 if clip else 128), strict=True) for i in range(n)]
        assert actual == sorted(expected)


def test_transfer_worker_reuses_backing_export_with_byte_offset():
    @dataclass
    class FakeExport:
        device_id: int
        nbytes: int

    worker = object.__new__(TransferWorker)
    worker.rank = 0
    worker.retained = []
    worker._exported_buffers = {}
    calls = []

    def fake_call(op, **kwargs):
        calls.append((op, kwargs))
        if op == "register":
            return msgspec.to_builtins(
                Region(
                    boot="boot",
                    rank=0,
                    name=kwargs["name"],
                    extent=kwargs["extent"],
                    handle={"addr": 1024 + kwargs["byte_offset"]},
                )
            )
        return None

    worker.call = fake_call
    runtime = Mock()
    runtime.export_buffer.side_effect = lambda tensor, worker_id: FakeExport(device_id=0, nbytes=4096)

    backing = object()
    view_a = SimpleNamespace(buffer=backing, byte_offset=0, nbytes=1024)
    view_b = SimpleNamespace(buffer=backing, byte_offset=1024, nbytes=2048)

    reg_a = worker.register(runtime, view_a, "comp_a")
    reg_b = worker.register(runtime, view_b, "comp_b")

    assert runtime.export_buffer.call_count == 1
    assert reg_a.handle["addr"] == 1024 and reg_a.extent == 1024
    assert reg_b.handle["addr"] == 2048 and reg_b.extent == 2048
    assert calls[0][1]["exported"] is not None
    assert calls[1][1]["exported"] is None
    assert calls[0][1]["buffer_key"] == calls[1][1]["buffer_key"]

    worker.release()
    assert worker._exported_buffers == {}
    assert runtime.release_export.call_count == 1


def test_worker_prefill_prefix_tokens_opt_in_and_async_prefill_loop():
    worker = object.__new__(WorkerProcess)
    worker._req_cache = {"r1": SimpleNamespace(prompt_token_ids=[10, 20, 30, 40, 50, 60])}
    pr = PrefillRequest(
        request_id="r1",
        chunk_tokens=[40, 50],
        num_computed_tokens=3,
        prefix_cache_hit_tokens=4,
        block_ids=[0],
    )
    runtime_model = SimpleNamespace(runtime=SimpleNamespace(device="cpu"))

    # Default executor does not populate prefix_token_ids.
    worker.executor = SimpleNamespace(supports_device_embedding=True)
    batch_default = worker._make_prefill_batch([pr], runtime_model)
    assert batch_default.prefix_token_ids == {}

    # Opt-in executor receives exact prefix tokens up to num_computed_tokens.
    worker.executor = SimpleNamespace(
        supports_device_embedding=True,
        requires_prefill_prefix_tokens=True,
    )
    batch_opt_in = worker._make_prefill_batch([pr], runtime_model)
    assert batch_opt_in.prefix_token_ids == {"r1": (10, 20, 30)}

    # Prefill-only async reclaim executor enters _pipelined_busy_loop.
    pipelined_called = []
    worker.config = SimpleNamespace(resolve_async_scheduling=lambda: True)
    worker.executor = SimpleNamespace(
        supports_async_decode_prepare=False,
        supports_async_prefill_reclaim=True,
    )
    worker._pipelined_busy_loop = lambda: pipelined_called.append(True)
    worker._serial_busy_loop = lambda: pipelined_called.append(False)
    WorkerProcess.busy_loop(worker)
    assert pipelined_called == [True]
