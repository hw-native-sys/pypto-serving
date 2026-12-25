# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 target-only handoff at compressed-page, zero-copy RDMA, and async boundaries."""

import ctypes
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    KVCacheGroupSpec,
    KVCacheSpec,
)
from pypto_serving.pd.adapter import select_adapter
from pypto_serving.model.deepseek_v41_a3.pd_adapter import A3Extension, COMPONENTS
from pypto_serving.pd.integration import Chunk
from pypto_serving.pd.planner import Geometry, plan_chunk
from pypto_serving.pd.protocol import Binding, Continuation, Node, Placement, Topology, digest
from pypto_serving.pd.service import Request, Service


@pytest.mark.parametrize(("component", "change", "error"), [
    ("c2a_index", {"layers": (1, 1)}, "layer owners"),
    ("window_scale", {"blocks": 5}, "page ownership"),
    ("c1a_scale", {"row_bytes": 8}, "incompatible rows"),
    ("c1a_index", {"dtype": "torch.int8"}, "incompatible rows"),
    ("c2a_payload", {"rows": 64}, "page stride"),
    ("state", {"layers": (1, 0)}, "C2A layer order"),
])
def test_contract_rejects_inconsistent_native_components(component, change, error):
    rows = {"window": 128, "c1a": 128, "c2a": 128, "state": 8}
    geometry = [Geometry(c.name, (0, 1), 8, rows[c.group], 4, "torch.uint8") for c in COMPONENTS]
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    assert adapter.state_slot_capacity(geometry) == 8
    contract = adapter.contract("1017", geometry)
    assert contract == adapter.contract("1017", tuple(reversed(geometry)))
    wider_state_pool = [msgspec.structs.replace(g, blocks=16) if g.name == "state" else g for g in geometry]
    # P and D may have independent per-DP slot capacities (e.g., TP4/DP4 vs TP1/DP16).
    assert contract == adapter.contract("1017", wider_state_pool)
    changed = [msgspec.structs.replace(g, **change) if g.name == component else g for g in geometry]
    with pytest.raises(ValueError, match=error):
        adapter.contract("1017", changed)


@pytest.mark.parametrize("tokens", [0, 5])
@pytest.mark.parametrize("provider", ["mooncake", "hccs"])
def test_a3_pd_deployment(tokens, provider):
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    engine = SimpleNamespace(runtime_config=SimpleNamespace(num_speculative_tokens=tokens))
    config = SimpleNamespace(provider=provider)
    assert adapter.needs_prompt_history and adapter.partial_pages and not adapter.commit_received_state
    for role, expected in (("prefill", 0), ("decode", tokens)):
        count, kwargs = adapter.deployment(engine, config, role)
        assert count == kwargs["num_speculative_tokens"] == expected
        assert kwargs["capture_prefill_tail"] == (role == "prefill" and tokens > 0)
    with pytest.raises(ValueError, match="Mooncake"):
        adapter.deployment(engine, SimpleNamespace(provider="fabric_v2"), "decode")


def test_a3_pd_cache_model_ready_requires_offload():
    ext = object.__new__(A3Extension)
    ext.runner = SimpleNamespace(cache_offload=None)
    with pytest.raises(RuntimeError, match="cache offload is not configured"):
        ext.model_ready()
    ext.runner.cache_offload = Mock()
    ext.model_ready()
    ext.runner.cache_offload.model_ready.assert_called_once_with()


def test_asymmetric_pd_mapping_tp4_prefill_to_tp1_decode():
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    p_topo = Topology.for_tp(16, 4)
    d_topo = Topology.for_tp(16, 1)
    for p_part in range(4):
        for d_part in range(16):
            mapping = adapter.mapping(p_topo, d_topo, p_part, d_part)
            assert mapping == ((p_part * 4 + (d_part % 4), d_part),)
            adapter.validate_mapping(p_topo, d_topo, SimpleNamespace(partition=d_part), mapping)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("length", [127, 128, 129, 255, 256, 385])
@pytest.mark.parametrize("dp", range(4))
def test_a3_partial_handoff(length, dp, native):
    from pypto_serving.pd import hccs_native

    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    assert not adapter.requires_speculative_pd
    groups = (
        KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16, 1), 4, sliding_window=128, prefix_cacheable=False),
        KVCacheGroupSpec("c2a", (0,), KVCacheSpec(256, 16, 2), 4),
        KVCacheGroupSpec("c1a", (0,), KVCacheSpec(128, 16, 1), 4),
    )
    rows = {"window": 128, "c1a": 128, "c2a": 128, "state": 8}
    geometry = tuple(Geometry(c.name, (0,), 8, rows[c.group], 4, "float32") for c in COMPONENTS)
    topology = Topology.for_tp(16, 4)
    contract = adapter.contract("1017", geometry)
    p, d = [Node(role, role, role, contract, role, topology) for role in ("prefill", "decode")]
    binding = Binding.create(p, d, {})
    rid = binding.request
    dst = {"window": (5, 1, 6, 7), "c2a": (5, 1), "c1a": (5, 1, 6, 7)}
    src = {"window": (3, 2, 4, 0), "c2a": (3, 2), "c1a": (3, 2, 4, 0)}
    placement = Placement(rid, 0, dp, dst, {"state": 3})
    continuation = Continuation(tuple(range(length)), {}, None, None)
    entry = Request(
        binding,
        continuation=continuation,
        normalized_digest=digest(continuation),
        state_slots=placement.state_slots,
        reservation=SimpleNamespace(
            partition=dp,
            block_ids_by_group=dst,
            writable_block_ids_by_group=dst,
            prefix_hit_tokens=0,
        ),
    )
    service = object.__new__(Service)
    service.native = hccs_native.load() if native else None
    service.node, service.geometry, service.adapter = d, geometry, adapter
    service.cache = SimpleNamespace(group_specs=groups, group_prefix_cache_alignment=256)
    mapping = adapter.mapping(topology, topology, (dp + 1) % 4, dp)
    total_c2a_bytes = 0
    for index, start in enumerate(range(0, length, 128)):
        end = min(start + 128, length)
        final = end == length
        chunk = Chunk(rid, index, start, end, final, 17 if final else None, src, (dp + 1) % 4, {"state": 2})
        plan = plan_chunk(
            binding, chunk, placement, contract, groups, geometry, geometry, 0, mapping,
            entry.normalized_digest, {}, partial_pages=True, native=service.native,
        )
        service.validate_plan(entry, plan, geometry, 0, topology)
        slices = [c for c in plan.copies if c.destination_rank == dp * 4]
        total_c2a_bytes += sum(c.length for c in slices if c.component == "c2a_payload")
        assert sum(c.length for c in slices if c.component == "state") == (32 if final else 0)
        if final:
            assert plan.valid_from == {"window": max(0, length - 128) // 128 * 128}
            if length == 256:
                # Older Prefill sent both pages even though Decode needs only the second.
                old_groups = (replace(groups[0], prefix_cacheable=True), *groups[1:])
                old = plan_chunk(binding, chunk, placement, contract, old_groups, geometry, geometry,
                                 0, mapping, entry.normalized_digest, {}, partial_pages=True)
                assert old.valid_from == {"window": 0}
                service.validate_plan(entry, old, geometry, 0, topology)
                with pytest.raises(ValueError, match="cover"):
                    service.validate_plan(entry, msgspec.structs.replace(plan, valid_from=old.valid_from),
                                          geometry, 0, topology)
            copy = next(c for c in slices if c.component == "c1a_payload")
            with pytest.raises(ValueError, match="overlap|aliases"):
                duplicate = msgspec.structs.replace(plan, copies=(*plan.copies, copy))
                service.validate_plan(entry, duplicate, geometry, 0, topology)
            oversized = msgspec.structs.replace(copy, length=copy.length + 4)
            invalid = msgspec.structs.replace(
                plan, copies=tuple(oversized if c == copy else c for c in plan.copies)
            )
            with pytest.raises(ValueError):
                service.validate_plan(entry, invalid, geometry, 0, topology)
        entry.chunk += 1
        entry.end = end
    assert total_c2a_bytes == (length // 2) * 4


def test_transfer_worker_deduplicates_shared_buffer_and_registers_subregions():
    from dataclasses import dataclass
    from pypto_serving.pd.transfer import Region, TransferWorker

    worker = object.__new__(TransferWorker)
    worker.boot = "boot"
    worker.rank = 0
    worker.retained = []
    worker._exported_buffers = {}

    backing = object()
    exported_count = []

    @dataclass
    class FakeExport:
        device_id: int
        nbytes: int

    class FakeRuntime:
        def export_buffer(self, tensor, *, worker_id):
            exported_count.append((worker_id, tensor.byte_offset))
            return FakeExport(0, 1024)

        def release_export(self, exported):
            pass

    calls = []

    def fake_call(op, **payload):
        calls.append((op, payload))
        if op == "register":
            return msgspec.to_builtins(
                Region("boot", 0, payload["name"], payload["extent"], {"address": 4096 + payload["byte_offset"]})
            )
        return None

    worker.call = fake_call
    runtime = FakeRuntime()

    c2a_view = SimpleNamespace(buffer=backing, byte_offset=0, nbytes=768)
    c1a_view = SimpleNamespace(buffer=backing, byte_offset=768, nbytes=256)
    r1 = worker.register(runtime, c2a_view, "c2a_payload")
    r2 = worker.register(runtime, c1a_view, "c1a_payload")
    assert len(exported_count) == 1
    assert len(worker.retained) == 1
    assert calls[0][1]["exported"] is not None and calls[0][1]["byte_offset"] == 0
    assert calls[1][1]["exported"] is None and calls[1][1]["byte_offset"] == 768
    assert calls[0][1]["buffer_key"] == calls[1][1]["buffer_key"]
    assert (r1.handle["address"], r1.extent) == (4096, 768)
    assert (r2.handle["address"], r2.extent) == (4096 + 768, 256)


def test_a3_extract_outputs_supports_device_greedy_and_host_logits():
    from pypto_serving.model.deepseek_v41_a3.npu_runner import _extract_outputs

    logits_buf = torch.zeros((4, 16, 3), dtype=torch.float32)
    logits_buf[0, 0] = torch.tensor([1.0, 2.0, 3.0])
    sampled_buf = torch.zeros((4, 16, 8), dtype=torch.int32)
    sampled_buf[0, 0, 0] = 2

    logits, sampled = _extract_outputs(
        logits_buf, sampled_buf, [None, (0, 0)], 3, allow_device_greedy=False
    )
    assert sampled is None
    assert torch.equal(logits, torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))

    logits_g, sampled_g = _extract_outputs(
        logits_buf, sampled_buf, [None, (0, 0)], 3, allow_device_greedy=True
    )
    assert logits_g is None
    assert sampled_g.tolist() == [0, 2]

    with pytest.raises(ValueError, match="expected 4"):
        _extract_outputs(logits_buf, sampled_buf, [(0, 0)], 4, allow_device_greedy=False)


def test_first_decode_restores_prompt_history_once_zero_copy():
    ext = object.__new__(A3Extension)
    tokens = (11, 23, 71)
    committed = []
    engram = Mock()
    ext.runner = SimpleNamespace(
        engram=engram,
        seed_handoff_request=lambda rid, toks, first_token=None: (
            engram.hash_ids(toks, request_id=rid),
            committed.append((rid, len(toks))),
        ),
    )
    ext.pending = {"rid": tokens}
    batch = SimpleNamespace(request_ids=["rid"], prefill_first_tokens=(), block_ids_by_group=[{}])
    with pytest.raises(ValueError, match="committed initial handoff"):
        ext.restore(batch)
    batch.prefill_first_tokens = (("rid", 99),)
    ext.restore(batch)
    ext.restore(batch)
    ext.runner.engram.hash_ids.assert_called_once_with(tokens, request_id="rid")
    assert committed == [("rid", 3)]


def test_partial_reset_writes_native_c2a_256_and_c1a_128_pages():
    ext = object.__new__(A3Extension)
    ext.tp = 4
    packed = [torch.full((3, 3, 128), 42, dtype=torch.uint8) for _ in range(8)]
    c2a_stage = [t[:2] for t in packed]
    c1a_stage = [t[2:] for t in packed]
    c1a_byte_offset = 2 * 3 * 128
    geometries = (
        Geometry("c2a_index_scale", (2, 8), 3, 128, 1, "torch.uint8"),
        Geometry("c1a_index_scale", (20,), 3, 128, 1, "torch.uint8"),
    )
    regions = {
        "c2a_index_scale": SimpleNamespace(
            shards=[SimpleNamespace(data_ptr=t.data_ptr(), byte_offset=0) for t in packed]
        ),
        "c1a_index_scale": SimpleNamespace(
            shards=[
                SimpleNamespace(data_ptr=t.data_ptr() + c1a_byte_offset, byte_offset=c1a_byte_offset)
                for t in packed
            ]
        ),
    }

    def copy(dst, src, size, *, worker_id, dst_offset):
        assert 4 <= worker_id < 8
        assert dst == packed[worker_id].data_ptr()
        ctypes.memmove(dst + dst_offset, src, size)

    ext.runner = SimpleNamespace(
        worker=SimpleNamespace(copy_to=copy),
        cache_pools=SimpleNamespace(
            pd_geometry=geometries,
            pd_regions=regions,
            reset_templates={"index_scales": torch.full((128,), 127, dtype=torch.uint8)},
        ),
    )
    # Prompt length 133: C2A tail = 133 % 256 = 133 -> first unused row = 66;
    # C1A tail = 133 % 128 = 5 -> first unused row = 5.
    ext.reset_partial_pages(1, 133, {"c2a": 2, "c1a": 1})
    for rank in range(8):
        exp_c2a = torch.full_like(c2a_stage[rank], 42)
        exp_c1a = torch.full_like(c1a_stage[rank], 42)
        if rank >= 4:
            exp_c2a[:, 2, 66:] = 127
            exp_c1a[:, 1, 5:] = 127
        assert torch.equal(c2a_stage[rank], exp_c2a)
        assert torch.equal(c1a_stage[rank], exp_c1a)


def test_only_completed_prefills_publish_live_state_and_draft_slots():
    ext = object.__new__(A3Extension)
    ext._state_lock = threading.Lock()
    ext.ready_states, ext.pending = {}, {}
    ext.runner = SimpleNamespace(has_draft_cache=True, request_state=Mock(return_value=SimpleNamespace(state_slot=2)))
    ext.publish(SimpleNamespace(request_ids=["mid", "last"], seq_lens=[256, 384], prompt_lens=[8192, 384]))
    ext.runner.request_state.assert_called_once_with("last")
    assert ext.ready_states == {"last": 2}
    assert ext.source_state("last") == {"state": 2, "draft_kv": 2}
    ext.release_request("last")
    assert not ext.ready_states


def test_async_decode_two_slot_ping_pong_and_release_drain():
    from threading import Event
    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, RequestState

    runner = object.__new__(A3ModelRunner)
    runner.enable_dplb = False
    runner.dp_size = 4
    runner.tp_size = 4
    runner.ep_size = 16
    runner.request_slots = 4
    runner.decode_capacity = 16
    runner.c2a_table_pages = 2
    runner.c1a_table_pages = 2
    runner.vocab_size = 2
    runner._lock = threading.RLock()
    runner._requests = {"r": RequestState("r", dp=3, state_slot=1, prompt_len=128, committed=128)}
    runner._free_slots = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 2, 3]]
    runner._in_flight_prefill = None
    runner._in_flight_decode = {}
    runner.extension = None
    runner.run_config = None
    runner.programs = {"decode": SimpleNamespace(compiled="decode_prog")}
    runner._decode_host_slots = [runner._alloc_decode_host_slot(), runner._alloc_decode_host_slot()]
    runner._decode_bound_args = [(0,), (1,)]
    runner.weights = SimpleNamespace(lookup_rows=lambda ids: torch.ones((ids.numel(), 5120), dtype=torch.bfloat16))
    runner.engram = SimpleNamespace(
        lookup=lambda toks, cap, start_pos=0, request_id=0: torch.zeros((2, cap, 6144), dtype=torch.bfloat16),
        release=Mock(),
    )
    runner.cache_pools = SimpleNamespace(reset_state_slot=Mock())

    submitted = []
    finish_first = Event()
    finish_second = Event()

    class FakeHandle:
        def __init__(self, slot, event):
            self.slot = slot
            self.event = event
            self.done = False

        def result(self):
            assert self.event.wait(5)
            self.done = True

    def submit(prog, slot_id, *, config):
        submitted.append(slot_id)
        runner._decode_host_slots[slot_id]["logits"][12, 0] = torch.tensor([0.5, 1.0 + slot_id])
        runner._decode_host_slots[slot_id]["sampled_ids"][12, 0, 0] = 1
        return FakeHandle(slot_id, finish_first if len(submitted) == 1 else finish_second)

    runner.worker = SimpleNamespace(submit=submit, close=Mock())

    executor = DeepSeekV41A3PyptoExecutor(execution_role="decode")
    executor._runners["m"] = runner
    model = SimpleNamespace(config=SimpleNamespace(model_id="m"))
    tables = [{"window": (0, 1), "c2a": (0,), "c1a": (0, 1)}]

    b1 = DecodeBatch(
        ["r"], torch.tensor([[0]]), None, torch.tensor([129]),
        block_ids_by_group=tables, cache_partitions=[3],
    )
    first = executor.prepare_decode(model, b1, buffer_slot=0)
    assert executor.prepared_decode_requires_token(first)
    b1.token_ids = torch.tensor([[71]])
    pending1 = executor.dispatch_prepared_decode(model, b1, first)
    assert submitted == [0]

    # Second slot prepares concurrently without disturbing slot 0.
    b2 = DecodeBatch(
        ["r"], torch.tensor([[0]]), None, torch.tensor([130]),
        block_ids_by_group=tables, cache_partitions=[3], allow_device_greedy_sampling=True,
    )
    second = executor.prepare_decode(model, b2, buffer_slot=1)
    assert not pending1.handle.done

    finish_first.set()
    res1 = executor.reclaim_prepared_decode(pending1)
    assert res1.logits.tolist() == [[0.5, 1.0]]
    assert res1.sampled_token_ids is None

    b2.token_ids = torch.tensor([[23]])
    pending2 = executor.dispatch_prepared_decode(model, b2, second)
    assert submitted == [0, 1]
    finish_second.set()
    res2 = executor.reclaim_prepared_decode(pending2)
    assert res2.logits is None
    assert res2.sampled_token_ids.tolist() == [1]

    executor.release_finished_requests(["r"])
    runner.engram.release.assert_called_once_with("r")
    runner.cache_pools.reset_state_slot.assert_called_once_with(3, 1, tp_size=4)
    executor.close()


def test_a3_dspark_12_component_pd_contract_and_draft_kv_handoff():
    from pypto_serving.model.deepseek_v41_a3.pd_adapter import DSPARK_COMPONENTS, DSPARK_DRAFT_KV_ROWS

    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    groups = (
        KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16, 1), 4, sliding_window=128),
        KVCacheGroupSpec("c2a", (0,), KVCacheSpec(256, 16, 2), 4),
        KVCacheGroupSpec("c1a", (0,), KVCacheSpec(128, 16, 1), 4),
    )
    rows = {"window": 128, "c1a": 128, "c2a": 128, "state": 8, "draft_kv": DSPARK_DRAFT_KV_ROWS}
    dtypes = {c.name: ("torch.bfloat16" if c.group == "draft_kv" else "torch.uint8") for c in DSPARK_COMPONENTS}
    row_bytes = {c.name: (1024 if c.group == "draft_kv" else 4) for c in DSPARK_COMPONENTS}
    p_geom = tuple(
        Geometry(c.name, (0,), 4 if c.group in ("state", "draft_kv") else 8, rows[c.group], row_bytes[c.name], dtypes[c.name])
        for c in DSPARK_COMPONENTS
    )
    d_geom = tuple(
        Geometry(c.name, (0,), 16 if c.group in ("state", "draft_kv") else 8, rows[c.group], row_bytes[c.name], dtypes[c.name])
        for c in DSPARK_COMPONENTS
    )
    p_contract = adapter.contract("1017", p_geom)
    d_contract = adapter.contract("1017", d_geom)
    assert p_contract.adapter == "deepseek-v41-a3-dspark-k5"
    assert p_contract == d_contract
    # Target-only contract must not match DSpark contract.
    target_geom = tuple(g for g in p_geom if g.name != "draft_kv")
    assert adapter.contract("1017", target_geom) != p_contract

    # Plan a final chunk across asymmetric TP4->TP1 topology and verify draft_kv RDMA copy bytes.
    p_topo = Topology.for_tp(16, 4)
    d_topo = Topology.for_tp(16, 1)
    p_node = Node("p", "prefill", "p", p_contract, "prefill", p_topo)
    d_node = Node("d", "decode", "d", d_contract, "decode", d_topo)
    binding = Binding.create(p_node, d_node, {})
    rid = binding.request
    dst = {"window": (1, 2), "c2a": (1,), "c1a": (1, 2)}
    src = {"window": (3, 4), "c2a": (3,), "c1a": (3, 4)}
    placement = Placement(rid, 0, 5, dst, {"state": 7, "draft_kv": 7})
    continuation = Continuation(tuple(range(200)), {}, None, None)
    entry = Request(
        binding,
        continuation=continuation,
        normalized_digest=digest(continuation),
        state_slots=placement.state_slots,
        reservation=SimpleNamespace(
            partition=5,
            block_ids_by_group=dst,
            writable_block_ids_by_group=dst,
            prefix_hit_tokens=0,
        ),
    )
    service = object.__new__(Service)
    service.node, service.geometry, service.adapter = d_node, d_geom, adapter
    service.cache = SimpleNamespace(group_specs=groups, group_prefix_cache_alignment=256)
    mapping = adapter.mapping(p_topo, d_topo, 2, 5)
    chunk = Chunk(rid, 0, 0, 200, True, 42, src, 2, {"state": 3, "draft_kv": 3})
    plan = plan_chunk(
        binding, chunk, placement, p_contract, groups, p_geom, d_geom, 0, mapping,
        entry.normalized_digest, {}, partial_pages=True,
    )
    service.validate_plan(entry, plan, d_geom, 0, p_topo)
    draft_copies = [c for c in plan.copies if c.component == "draft_kv"]
    assert len(draft_copies) == 1
    assert draft_copies[0].length == DSPARK_DRAFT_KV_ROWS * 1024
    assert draft_copies[0].source_offset == 3 * DSPARK_DRAFT_KV_ROWS * 1024
    assert draft_copies[0].destination_offset == 7 * DSPARK_DRAFT_KV_ROWS * 1024


def test_asymmetric_pd_mapping_tp4_prefill_to_tp2_decode_and_dspark_handoff():
    from pypto_serving.model.deepseek_v41_a3.pd_adapter import DSPARK_COMPONENTS, DSPARK_DRAFT_KV_ROWS

    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    p_topo = Topology.for_tp(16, 4)
    d_topo = Topology.for_tp(16, 2)
    for p_part in range(4):
        for d_part in range(8):
            mapping = adapter.mapping(p_topo, d_topo, p_part, d_part)
            d0, d1 = d_part * 2, d_part * 2 + 1
            assert mapping == (
                (p_part * 4 + (d0 % 4), d0),
                (p_part * 4 + (d1 % 4), d1),
            )
            adapter.validate_mapping(p_topo, d_topo, SimpleNamespace(partition=d_part), mapping)

    groups = (
        KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16, 1), 4, sliding_window=128),
        KVCacheGroupSpec("c2a", (0,), KVCacheSpec(256, 16, 2), 4),
        KVCacheGroupSpec("c1a", (0,), KVCacheSpec(128, 16, 1), 4),
    )
    rows = {"window": 128, "c1a": 128, "c2a": 128, "state": 8, "draft_kv": DSPARK_DRAFT_KV_ROWS}
    dtypes = {
        c.name: ("torch.bfloat16" if c.group == "draft_kv" else "torch.uint8")
        for c in DSPARK_COMPONENTS
    }
    row_bytes = {c.name: (1024 if c.group == "draft_kv" else 4) for c in DSPARK_COMPONENTS}
    p_geom = tuple(
        Geometry(c.name, (0,), 8, rows[c.group], row_bytes[c.name], dtypes[c.name])
        for c in DSPARK_COMPONENTS
    )
    d_geom = tuple(
        Geometry(c.name, (0,), 8, rows[c.group], row_bytes[c.name], dtypes[c.name])
        for c in DSPARK_COMPONENTS
    )
    p_contract = adapter.contract("1017", p_geom)
    d_contract = adapter.contract("1017", d_geom)
    assert p_contract == d_contract

    p_node = Node("p", "prefill", "p", p_contract, "prefill", p_topo)
    d_node = Node("d", "decode", "d", d_contract, "decode", d_topo)
    binding = Binding.create(p_node, d_node, {})
    rid = binding.request
    dst = {"window": (1, 2), "c2a": (1,), "c1a": (1, 2)}
    src = {"window": (3, 4), "c2a": (3,), "c1a": (3, 4)}
    placement = Placement(rid, 0, 5, dst, {"state": 6, "draft_kv": 6})
    continuation = Continuation(tuple(range(200)), {}, None, None)
    entry = Request(
        binding,
        continuation=continuation,
        normalized_digest=digest(continuation),
        state_slots=placement.state_slots,
        reservation=SimpleNamespace(
            partition=5,
            block_ids_by_group=dst,
            writable_block_ids_by_group=dst,
            prefix_hit_tokens=0,
        ),
    )
    service = object.__new__(Service)
    service.node, service.geometry, service.adapter = d_node, d_geom, adapter
    service.cache = SimpleNamespace(group_specs=groups, group_prefix_cache_alignment=256)
    mapping = adapter.mapping(p_topo, d_topo, 2, 5)
    chunk = Chunk(rid, 0, 0, 200, True, 42, src, 2, {"state": 3, "draft_kv": 3})
    plan = plan_chunk(
        binding,
        chunk,
        placement,
        p_contract,
        groups,
        p_geom,
        d_geom,
        0,
        mapping,
        entry.normalized_digest,
        {},
        partial_pages=True,
    )
    service.validate_plan(entry, plan, d_geom, 0, p_topo)
    # Both TP peers in DP partition 5 (ranks 10 and 11) must receive draft_kv and state copies.
    draft_copies = sorted(
        (c for c in plan.copies if c.component == "draft_kv"),
        key=lambda c: c.destination_rank,
    )
    assert [c.destination_rank for c in draft_copies] == [10, 11]
    assert [c.source_rank for c in draft_copies] == [10, 11]
    for copy in draft_copies:
        assert copy.length == DSPARK_DRAFT_KV_ROWS * 1024
        assert copy.source_offset == 3 * DSPARK_DRAFT_KV_ROWS * 1024
        assert copy.destination_offset == 6 * DSPARK_DRAFT_KV_ROWS * 1024


def test_a3_decode_score_supports_tp2_dp8_and_tp1_dp16():
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")

    def _cache(partitions: int):
        return SimpleNamespace(
            group_partition_count=partitions,
            enable_prefix_cache=True,
            enable_dplb=False,
            _next_group_partition=0,
            _group_request_partitions={},
            reservations=SimpleNamespace(_group_reservations={}),
            iter_group_load=lambda: (),
        )

    def _cfg(max_reqs: int, width=None):
        return SimpleNamespace(
            max_num_running_reqs=max_reqs,
            runtime_config=SimpleNamespace(num_speculative_tokens=5, max_decode_requests_per_partition=width),
        )

    # TP1 keeps its scoring order with or without the dedicated Decode step limit.
    for max_reqs, width in ((64, None), (512, None), (128, 5), (256, 5), (320, 5)):
        scorer = adapter.decode_score(_cache(16), {}, _cfg(max_reqs, width))
        assert scorer is not None and scorer.soft_cap is None
    # TP=2 / DP=8 with C64, C96, C128 applies soft_cap=12 to avoid >12-req sync fallback.
    for max_reqs in (64, 96, 128):
        scorer = adapter.decode_score(_cache(8), {}, _cfg(max_reqs))
        assert scorer is not None
        assert len(scorer.loads) == 8
        assert scorer.soft_cap == 12
    for max_reqs, width in ((16, 2), (32, 4), (512, 12)):
        assert adapter.decode_score(_cache(8), {}, _cfg(max_reqs, width)).soft_cap == width
    # Hot-prefix overflow: a DP partition at >=12 assigned requests must lose to a <12 partition.
    congested = _cache(8)
    congested.iter_group_load = lambda: [(f"r{i}", 0, 1024) for i in range(12)]
    congested._group_request_partitions = {f"r{i}": 0 for i in range(12)}
    c128_scorer = adapter.decode_score(congested, {}, _cfg(128))
    assert c128_scorer is not None
    assert c128_scorer(1, 0) < c128_scorer(0, 65536)
    # Without a fused width, the legacy TP1 gate still applies.
    assert adapter.decode_score(_cache(4), {}, _cfg(64)) is None
    assert adapter.decode_score(_cache(16), {}, _cfg(128)) is None

