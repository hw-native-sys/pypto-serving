# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 target-only handoff at compressed-page and TP boundaries."""

from types import SimpleNamespace

import msgspec
import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd.adapter import select_adapter
from pypto_serving.pd.deepseek_v41_a3 import COMPONENTS
from pypto_serving.pd.integration import Chunk
from pypto_serving.pd.planner import Geometry, plan_chunk
from pypto_serving.pd.protocol import Binding, Continuation, Node, Placement, Topology, digest
from pypto_serving.pd.service import Request, Service


@pytest.mark.parametrize(("component", "change", "error"), [
    ("c2a_index", {"layers": (1, 1)}, "layer owners"),
    ("window_scale", {"blocks": 5}, "page ownership"),
    ("c1a_scale", {"row_bytes": 8}, "incompatible rows"),
    ("c1a_index", {"dtype": "torch.int8"}, "incompatible rows"),
    ("state", {"layers": (1, 0)}, "C2A layer order"),
])
def test_contract_rejects_inconsistent_native_components(component, change, error):
    rows = {"window": 128, "c1a": 128, "c2a": 64, "state": 16}
    geometry = [Geometry(c.name, (0, 1), 8, rows[c.group], 4, "torch.uint8") for c in COMPONENTS]
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    contract = adapter.contract("1017", geometry)
    assert contract == adapter.contract("1017", tuple(reversed(geometry)))
    wider_state_pool = [msgspec.structs.replace(g, blocks=16) if g.name == "state" else g for g in geometry]
    assert contract != adapter.contract("1017", wider_state_pool)
    changed = [msgspec.structs.replace(g, **change) if g.name == component else g for g in geometry]
    with pytest.raises(ValueError, match=error):
        adapter.contract("1017", changed)


@pytest.mark.parametrize("length", [127, 128, 129, 130, 255])
@pytest.mark.parametrize("dp", range(4))
def test_a3_partial_handoff(length, dp):
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    assert not adapter.requires_speculative_pd
    groups = tuple(KVCacheGroupSpec(name, (0,), KVCacheSpec(128, 16, ratio), 4,
                                    sliding_window=128 if name == "window" else None)
                   for name, ratio in (("window", 1), ("c2a", 2), ("c1a", 1)))
    rows = {"window": 128, "c1a": 128, "c2a": 64, "state": 16}
    geometry = tuple(Geometry(c.name, (0,), 8, rows[c.group], 4, "float32") for c in COMPONENTS)
    topology = Topology.for_tp(16, 4)
    contract = adapter.contract("1017", geometry)
    p, d = [Node(role, role, role, contract, role, topology) for role in ("prefill", "decode")]
    binding = Binding.create(p, d, {})
    rid = binding.request
    dst = {g.name: (5, 1) for g in groups}
    src = {g.name: (3, 2) for g in groups}
    placement = Placement(rid, 0, dp, dst, {"state": 3})
    continuation = Continuation(tuple(range(length)), {}, None, None)
    entry = Request(binding, continuation=continuation, normalized_digest=digest(continuation),
                    state_slots=placement.state_slots, reservation=SimpleNamespace(partition=dp,
                    block_ids_by_group=dst, writable_block_ids_by_group=dst, prefix_hit_tokens=0))
    service = object.__new__(Service)
    service.node, service.geometry, service.adapter = d, geometry, adapter
    service.cache = SimpleNamespace(group_specs=groups, group_prefix_cache_alignment=128)
    mapping = adapter.mapping(topology, topology, (dp + 1) % 4, dp)
    for index, start in enumerate(range(0, length, 128)):
        end = min(start + 128, length)
        final = end == length
        chunk = Chunk(rid, index, start, end, final, 17 if final else None, src, (dp + 1) % 4, {"state": 2})
        plan = plan_chunk(binding, chunk, placement, contract, groups, geometry, geometry, 0, mapping,
                          entry.normalized_digest, {}, partial_pages=True)
        service.validate_plan(entry, plan, geometry, 0, topology)
        slices = [c for c in plan.copies if c.destination_rank == dp * 4]
        assert sum(c.length for c in slices if c.component == "c2a_payload") == (end // 2 - start // 2) * 4
        assert sum(c.length for c in slices if c.component == "state") == (64 if final else 0)
        if final:
            copy = next(c for c in slices if c.component == "c1a_payload")
            oversized = msgspec.structs.replace(copy, length=copy.length + 4)
            invalid = msgspec.structs.replace(plan, copies=tuple(oversized if c == copy else c for c in plan.copies))
            with pytest.raises(ValueError):
                service.validate_plan(entry, invalid, geometry, 0, topology)
        entry.chunk += 1
        entry.end = end


def test_compressed_cache_round_trip_uses_private_slot_and_actual_row_count():
    import ctypes
    import torch
    from pypto_serving.pd.deepseek_v41_a3 import A3Extension

    class HostCopies:
        def copy_from(self, dst, src, size, *, worker_id, src_offset):
            ctypes.memmove(dst, src + src_offset, size)

        def copy_to(self, dst, src, size, *, worker_id, dst_offset):
            ctypes.memmove(dst + dst_offset, src, size)

    # One native page contains two compressed scheduler pages. Slot 1 starts
    # after three whole native pages for this odd-page context.
    extent = (4, 7, 128)
    native = [torch.zeros(extent, dtype=torch.uint8) for _ in range(4)]
    stage = [torch.full((3, 8, 64), 255, dtype=torch.uint8) for _ in range(4)]
    ext = object.__new__(A3Extension)
    ext.packed = SimpleNamespace(context=384)
    ext.graphs = SimpleNamespace(host_cache=[{"compressed_cache": native[0]}], runtime=HostCopies(),
                                 ranks=[[{"compressed_cache": SimpleNamespace(data_ptr=t.data_ptr())} for t in native]])
    ext._regions = {"c2a_payload": SimpleNamespace(shards=[SimpleNamespace(data_ptr=t.data_ptr()) for t in stage])}
    ext._geometry = [Geometry("c2a_payload", (2, 8, 14), 8, 64, 1, "torch.uint8")]
    ext._source_layers = {"c2a_payload": (0, 1, 2)}
    for rank, t in enumerate(native):
        t[:3, 3] = torch.arange(128, dtype=torch.uint8) + rank
    source = SimpleNamespace(slot=1, dp=0)
    destination = SimpleNamespace(slot=0, dp=0)
    tables = {"c2a": [5, 2]}
    ext.copy_pages(source, tables, 0, 128, final=False, publish=True)
    ext.copy_pages(source, tables, 128, 131, final=True, publish=True)
    ext.copy_pages(destination, tables, 0, 131, final=True, publish=False)
    for rank, t in enumerate(native):
        assert torch.equal(t[:3, 0, :65], t[:3, 3, :65])
        assert not t[:3, 0, 65:].any()
        assert not t[3].any()
        assert (stage[rank][:, 2, 1:] == 255).all()


def test_a3_sampling_requires_full_graph_logits_for_each_terminal_row():
    import torch
    from pypto_serving.model.deepseek_v41_a3.npu_executor import _A3Session

    logits = torch.tensor([1.0, 2.0, 3.0])
    batch = _A3Session._rows({"terminal": logits}, ["chunk", "terminal"], 3, intermediate={"chunk"})
    assert torch.equal(batch, torch.stack([torch.zeros_like(logits), logits]))
    with pytest.raises(ValueError, match="no logits"):
        _A3Session._rows({}, ["terminal"], 3)
    with pytest.raises(ValueError, match="expected 3"):
        _A3Session._rows({"terminal": logits[:2]}, ["terminal"], 3)


@pytest.mark.parametrize("first_draw", [True, False])
def test_seeded_sampler_continues_across_worker_handoff(first_draw):
    from queue import Queue
    import torch
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.model.common.executor.sampler import Sampler
    from pypto_serving.pd.protocol import Plan
    from pypto_serving.serving.server.ipc import (
        ControlCommand, NewRequestData, StepCommand, decode_control_result,
    )
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    config = GenerateConfig(temperature=0.8, top_k=19, top_p=0.9, seed=123)
    select_adapter("PyptoDeepSeekV41A3Executor").validate(config)
    params = Sampler.from_generate_config(config)
    logits = torch.arange(31, dtype=torch.float32) / 30
    source, destination = (object.__new__(WorkerProcess) for _ in range(2))
    source.sampler, destination.sampler = Sampler(), Sampler()
    registration = NewRequestData("r", [0], params.temperature, params.top_p, params.top_k, seed=params.seed)
    source._req_cache, destination._req_cache = {"r": registration}, {}
    source._services = object()
    source.profile_output_queue = Queue()
    if first_draw:
        source.sampler.sample(logits, params, "r")
    source._handle_control_command(ControlCommand(command_id=1, operation="snapshot_sampler",
                                                  payload=msgspec.msgpack.encode("r")))
    reply = decode_control_result(source.profile_output_queue.get_nowait())
    assert reply.error is None
    state = msgspec.msgpack.decode(reply.payload, type=bytes)
    binding = Binding("r", ("p", "boot", "registry"), ("d", "boot", "registry"), "request")
    plain = Plan(binding, "continuation", 0, 0, 1, True, (), (), (), 7)
    assert "sampler_state" not in msgspec.to_builtins(plain)
    plan = msgspec.structs.replace(plain, sampler_state=state)
    received = msgspec.msgpack.decode(msgspec.msgpack.encode(plan), type=Plan)
    assert digest(received) == digest(plan) != digest(plain)
    adopted = msgspec.structs.replace(registration, initialize_from_cache=True, sampler_state=received.sampler_state)
    destination._apply_command_lifecycle(StepCommand([adopted], [], [], []))
    for _ in range(12):
        assert destination.sampler.sample(logits, params, "r") == source.sampler.sample(logits, params, "r")
    with pytest.raises(ValueError, match="seed"):
        destination.sampler.restore_cpu_state("other", params.seed + 1, state)


def test_first_decode_restores_prompt_history_once():
    from unittest.mock import Mock
    from pypto_serving.pd.deepseek_v41_a3 import A3Extension

    ext = object.__new__(A3Extension)
    handle = SimpleNamespace(slot=1)
    tokens = [11, 23, 71]
    record = SimpleNamespace(committed=0)
    ext.runner = SimpleNamespace(_handles={"rid": handle})
    ext.pending = {"rid": tokens}
    ext.packed = SimpleNamespace(context=256, _lookup=lambda h: record)
    ext.graphs = SimpleNamespace(engram=Mock())
    ext.copy_pages = Mock()
    batch = SimpleNamespace(request_ids=["rid"], initial_request_ids=(), block_ids_by_group=[{}])
    with pytest.raises(ValueError, match="committed initial handoff"):
        ext.restore(batch)
    batch.initial_request_ids = ("rid",)
    ext.restore(batch)
    ext.restore(batch)
    ext.copy_pages.assert_called_once_with(handle, {}, 0, 3, final=True, publish=False)
    ext.graphs.engram.hash_ids.assert_called_once_with(tokens, request_id=handle)
    assert (record.committed, record.pages) == (3, [2])


def test_async_decode_binds_sampled_token_after_prepare_and_serializes_release(monkeypatch):
    from threading import Event
    from unittest.mock import Mock
    import torch
    from pypto_serving.config.types import DecodeBatch
    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor, _A3Session

    model = SimpleNamespace(config=SimpleNamespace(model_id="m"))
    handle = type("Handle", (), {"dp": 3})()
    record = SimpleNamespace(committed=128)
    session = object.__new__(_A3Session)
    session._handles = {"r": handle}
    session._request_dp = {"r": 3}
    session._vocab_size = 2
    session.extension = None
    session.close = Mock()
    entered, finish = Event(), Event()
    observed = []

    def advance(phase, queries):
        observed.append((phase, queries[0][1][0]))
        entered.set()
        assert finish.wait(5)
        record.committed += 1
        return {handle: torch.tensor([0.5, 1.0])}

    session._session = SimpleNamespace(_lookup=lambda h: record, advance_batch=advance,
                                        release=lambda h: observed.append(("release", h.dp)))
    def pack(packed, rows, decode):
        row, = rows
        assert row.partition == 3 and not row.tokens and decode
        return {3: row.start}
    monkeypatch.setattr("pypto_serving.model.deepseek_v41_a3.npu_executor.prepare_inputs", pack)
    def advance_prepared(phase, queries, layouts):
        assert layouts == {3: record.committed}
        return advance(phase, queries)
    session._session.advance_prepared = advance_prepared
    executor = DeepSeekV41A3PyptoExecutor(execution_role="decode")
    executor._sessions["m"] = session
    batch = DecodeBatch(["r"], torch.tensor([[0]]), None, torch.tensor([129]), cache_partitions=[3])
    try:
        first = executor.prepare_decode(model, batch, buffer_slot=0)
        assert executor.prepared_decode_requires_token(first)
        batch.token_ids = torch.tensor([[71]])
        pending = executor.dispatch_prepared_decode(model, batch, first)
        assert entered.wait(5)
        following = DecodeBatch(["r"], torch.tensor([[0]]), None, torch.tensor([130]), cache_partitions=[3])
        second = executor.prepare_decode(model, following, buffer_slot=1)
        assert not pending.done()
        finish.set()
        assert executor.reclaim_prepared_decode(pending).logits.tolist() == [[0.5, 1.0]]
        following.token_ids = torch.tensor([[23]])
        pending = executor.dispatch_prepared_decode(model, following, second)
        executor.release_finished_requests(["r"])
        assert pending.done()
        assert observed == [("decode", 71), ("decode", 23), ("release", 3)]
    finally:
        finish.set()
        executor.close()


def test_prepared_prefill_keeps_only_new_rows_of_partial_source_page():
    import torch
    from pypto_serving.pd.deepseek_v41_a3 import A3Extension
    from pypto_serving.model.deepseek_v41_a3.npu_executor import _A3Session

    ext = object.__new__(A3Extension)
    ext._regions = {"c2a_payload": object()}
    geometry = Geometry("c2a_payload", (0,), 8, 64, 4, "float32")
    ext._geometry = [geometry]
    session = object.__new__(_A3Session)
    session.extension = ext
    table = {"c2a": [5, 2]}
    tokens = torch.arange(5)
    batch = SimpleNamespace(request_ids=["r"], chunk_lens=[5], chunk_starts=[127], seq_lens=[132],
                            prompt_lens=[160], block_ids_by_group=[table], token_ids=tokens)
    plan = session.prepare_prefill(batch)
    tokens.zero_()
    table["c2a"][0] = 0
    assert plan.chunks == ((0, 1, 2, 3, 4),)
    assert plan.page_spans["r"] == ((geometry, 63, 383, 1), (geometry, 64, 128, 2))


def test_partial_reset_leaves_prefix_pages_and_valid_rows_untouched():
    import ctypes
    import torch
    from pypto_serving.pd.deepseek_v41_a3 import A3Extension

    ext = object.__new__(A3Extension)
    stage = [torch.full((2, 3, 64), 42, dtype=torch.uint8) for _ in range(8)]
    ext._geometry = [Geometry("c2a_index_scale", (2, 8), 3, 64, 1, "torch.uint8")]
    ext._regions = {"c2a_index_scale": SimpleNamespace(shards=[SimpleNamespace(data_ptr=t.data_ptr())
                                                               for t in stage])}
    def copy(dst, src, size, *, worker_id, dst_offset):
        assert 4 <= worker_id < 8
        ctypes.memmove(dst + dst_offset, src, size)
    initial = torch.full((128,), 127, dtype=torch.uint8)
    ext.graphs = SimpleNamespace(runtime=SimpleNamespace(copy_to=copy), host_io={"reset_index_scales": initial})
    ext.reset_partial_pages(1, 133, {"c2a": 2})
    for rank, shard in enumerate(stage):
        expected = torch.full_like(shard, 42)
        if rank >= 4:
            expected[:, 2, 2:] = 127
        assert torch.equal(shard, expected)


def test_prefill_checkpoint_moves_private_state_and_replays_after_eviction():
    import ctypes
    from collections import OrderedDict
    from unittest.mock import Mock
    import torch
    from pypto_serving.pd.deepseek_v41_a3 import A3Extension

    ext = object.__new__(A3Extension)
    ext.tp = ext.ranks = 1
    native = {name: torch.zeros((2, blocks, 2), dtype=torch.uint8)
              for name, blocks in (("window_cache", 6), ("window_scales", 6), ("state_cache", 2))}
    def read(dst, src, size, *, worker_id, src_offset):
        ctypes.memmove(dst, src + src_offset, size)
    def write(dst, src, size, *, worker_id, dst_offset):
        ctypes.memmove(dst + dst_offset, src, size)
    ext.graphs = SimpleNamespace(host_cache=[native], runtime=SimpleNamespace(copy_from=read, copy_to=write),
                                 ranks=[[{name: SimpleNamespace(data_ptr=t.data_ptr()) for name,t in native.items()}]],
                                 engram=Mock())
    ext.checkpoints = OrderedDict()
    record = SimpleNamespace()
    ext.packed = SimpleNamespace(context=384, slots=1, capacities=(64,16), _lookup=lambda h: record,
                                 advance_batch=Mock())
    source, dest = (SimpleNamespace(dp=0, slot=i) for i in (1,0))
    tables = {"c1a": [4, 1]}
    ext.copy_pages = Mock()
    for name,t in native.items():
        t[:, 1 if name == "state_cache" else 4] = torch.tensor([[1,2],[3,4]])
    ext._publish_checkpoint(source, tables, 128, 256)
    tokens = tuple(range(256))
    ext.restore_prefix(dest, tokens, tables)
    assert (record.committed, record.pages) == (256, [0,1])
    for name,t in native.items():
        assert t[:, 0 if name == "state_cache" else 1].tolist() == [[1,2],[3,4]]
    ext.copy_pages.assert_called_once_with(dest, tables, 0, 256, final=False, publish=False)
    ext.graphs.engram.hash_ids.assert_called_once_with(tokens, request_id=dest)
    # Reassigning a physical page invalidates its checkpoint even if the new
    # prompt has only populated one row of it.
    ext._publish_checkpoint(source, {"c1a":[1]}, 0, 1)
    ext.restore_prefix(dest, tokens, tables)
    assert [c.args[1][0][1] for c in ext.packed.advance_batch.call_args_list] == [
        tokens[i:i+64] for i in range(0,256,64)]
    assert ext.copy_pages.call_count == 1
