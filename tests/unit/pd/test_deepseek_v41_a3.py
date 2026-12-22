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
from collections import OrderedDict
import threading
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
def test_a3_pd_deployment(tokens):
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    engine = SimpleNamespace(runtime_config=SimpleNamespace(num_speculative_tokens=tokens))
    config = SimpleNamespace(provider="mooncake")
    assert adapter.needs_prompt_history and adapter.partial_pages and not adapter.commit_received_state
    for role, expected in (("prefill", 0), ("decode", tokens)):
        count, kwargs = adapter.deployment(engine, config, role)
        assert count == kwargs["num_speculative_tokens"] == expected
        assert kwargs["capture_prefill_tail"] == (role == "prefill" and tokens > 0)
    with pytest.raises(ValueError, match="Mooncake"):
        adapter.deployment(engine, SimpleNamespace(provider="fabric_v2"), "decode")


def test_asymmetric_pd_mapping_tp4_prefill_to_tp1_decode():
    adapter = select_adapter("PyptoDeepSeekV41A3Executor")
    p_topo = Topology.for_tp(16, 4)
    d_topo = Topology.for_tp(16, 1)
    for p_part in range(4):
        for d_part in range(16):
            mapping = adapter.mapping(p_topo, d_topo, p_part, d_part)
            assert mapping == ((p_part * 4 + (d_part % 4), d_part),)
            adapter.validate_mapping(p_topo, d_topo, SimpleNamespace(partition=d_part), mapping)


@pytest.mark.parametrize("length", [127, 128, 129, 255, 256, 385])
@pytest.mark.parametrize("dp", range(4))
def test_a3_partial_handoff(length, dp):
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
            entry.normalized_digest, {}, partial_pages=True,
        )
        service.validate_plan(entry, plan, geometry, 0, topology)
        slices = [c for c in plan.copies if c.destination_rank == dp * 4]
        total_c2a_bytes += sum(c.length for c in slices if c.component == "c2a_payload")
        assert sum(c.length for c in slices if c.component == "state") == (32 if final else 0)
        if final:
            if length == 256:
                assert plan.valid_from == {"window": 0}
            copy = next(c for c in slices if c.component == "c1a_payload")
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


def test_prefill_checkpoint_restores_window_and_state_and_signals_eviction():
    ext = object.__new__(A3Extension)
    ext.tp = ext.ranks = 1
    ext.checkpoints = OrderedDict()
    ext._state_lock = threading.Lock()
    native = {
        "window_cache": torch.zeros((2, 6, 2), dtype=torch.uint8),
        "window_scales": torch.zeros((2, 6, 2), dtype=torch.uint8),
        "state_cache": torch.zeros((2, 2, 2), dtype=torch.uint8),
    }

    def read(dst, src, size, *, worker_id, src_offset):
        ctypes.memmove(dst, src + src_offset, size)

    def write(dst, src, size, *, worker_id, dst_offset):
        ctypes.memmove(dst + dst_offset, src, size)

    layout = SimpleNamespace(
        prefill_specs=lambda: {k: (tuple(v.shape), v.dtype) for k, v in native.items()}
    )
    pools = SimpleNamespace(
        layout=layout,
        prefill_shards={k: [SimpleNamespace(data_ptr=v.data_ptr())] for k, v in native.items()},
        reset_templates={k: torch.zeros((2,), dtype=torch.uint8) for k in native},
    )
    engram = Mock()
    ext.runner = SimpleNamespace(
        worker=SimpleNamespace(copy_from=read, copy_to=write),
        cache_pools=pools,
        engram=engram,
        _commit_engram_history=lambda toks, start, rid: engram.hash_ids(toks, request_id=rid),
        prefix_alignment=256,
        request_slots=1,
    )
    tables = {"window": [4, 1], "c1a": [4, 1]}
    for name, tensor in native.items():
        tensor[:, 1] = torch.tensor([[1, 2], [3, 4]], dtype=torch.uint8)

    ext.runner.prefill_capacity = 8192
    ext._publish_checkpoints_batch([(0, 1, tables, 128, 256, 256)])
    tokens = tuple(range(256))
    assert ext.restore_prefix("req-2", 0, 0, tokens, tables) is True
    for name, tensor in native.items():
        target_block = 0 if name == "state_cache" else 1
        assert tensor[:, target_block].tolist() == [[1, 2], [3, 4]]
    ext.runner.engram.hash_ids.assert_called_once_with(tokens, request_id="req-2")

    # Reassigning a physical page invalidates its checkpoint -> restore returns False for replay.
    ext._publish_checkpoints_batch([(0, 1, {"window": [1], "c1a": [1]}, 0, 1, 1)])
    assert ext.restore_prefix("req-3", 0, 0, tokens, tables) is False


@pytest.mark.parametrize("aligned", [False, True])
def test_checkpoint_invalidation_follows_prefill_write_mask(aligned):
    ext = A3Extension.__new__(A3Extension)
    ext.aligned_replay = aligned
    ext.cache_prefix = True
    ext.runner = SimpleNamespace(
        prefix_alignment=256, prefill_capacity=8192, request_slots=2,
        request_state=lambda rid: SimpleNamespace(dp=0, state_slot=0),
    )
    ext.checkpoints = OrderedDict.fromkeys([(0, 1), (0, 3), (0, 5)], object())
    # [256, 512) is read-only on aligned replay. [512, 768) is always overwritten.
    ext.publish(SimpleNamespace(
        request_ids=["branch"], chunk_starts=[256], seq_lens=[768], prompt_lens=[10240],
        prefix_cache_hit_tokens=[512], block_ids_by_group=[{"c1a": range(6), "window": range(6)}],
    ))
    assert list(ext.checkpoints) == ([(0, 1), (0, 3)] if aligned else [(0, 1)])


@pytest.mark.parametrize("end", [32768, 33024])
def test_sparse_checkpoint_uses_live_swa_at_first_aligned_end_across_32k(end):
    ext = A3Extension.__new__(A3Extension)
    ext.cache_prefix = ext.aligned_replay = True
    ext.checkpoints = OrderedDict.fromkeys((1, i) for i in range(1280))
    state = SimpleNamespace(dp=0, state_slot=2, prompt_len=65536, window_tail=77)
    ext.runner = SimpleNamespace(
        prefix_alignment=256, prefill_capacity=8192, request_slots=8,
        request_state=lambda rid: state, _commit_engram_history=Mock(),
        shared_window=True, cache_layout=SimpleNamespace(window_usable_blocks=40),
    )
    tables = {"c1a": range(512), "window": (1, 2, 3, 4, 5)}
    ext._checkpoint_images = Mock(return_value={"swa": 77})
    for start, stop in [(0, 256), (end - 8192, end), (end, end + 256)]:
        ext.publish(SimpleNamespace(
            request_ids=["a"], chunk_starts=[start], seq_lens=[stop],
            prompt_lens=[state.prompt_len], block_ids_by_group=[tables],
        ))
    ext._checkpoint_images.assert_called_once_with(0, 2, 77)
    assert len(ext.checkpoints) == 1280 and (1, 0) not in ext.checkpoints
    assert next(reversed(ext.checkpoints)) == (0, end // 128 - 1)
    assert tables["window"] == (1, 2, 3, 4, 5)
    assert ext.restore_prefix_partial("b", 0, 2, range(40960), tables) == end
    ext._checkpoint_images.assert_called_with(0, 2, 44, {"swa": 77})
    ext.aligned_replay = False
    assert ext._checkpoint_limit() == 512


def test_async_decode_two_slot_ping_pong_and_release_drain():
    from threading import Event
    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor
    from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner, RequestState

    runner = object.__new__(A3ModelRunner)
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


def test_a3_extension_checkpoints_include_draft_cache_when_enabled():
    ext = object.__new__(A3Extension)
    ext.tp = 2
    ext.ranks = 16
    ext.cache_prefix = True
    ext.checkpoints = OrderedDict()
    ext._state_lock = threading.Lock()
    ext.ready_states = {"req": 1}
    ext.pending = {}

    copied = []

    class FakeWorker:
        def copy_from(self, dst_ptr, src_ptr, nbytes, *, worker_id, src_offset=0):
            copied.append(("from", worker_id, src_ptr, src_offset, nbytes))

        def copy_to(self, dst_ptr, src_ptr, nbytes, *, worker_id, dst_offset=0):
            copied.append(("to", worker_id, dst_ptr, dst_offset, nbytes))

    fake_worker = FakeWorker()
    ext.worker = lambda: fake_worker
    specs = {
        "window_cache": ((2, 4, 128, 1, 512), torch.uint8),
        "window_scales": ((2, 4, 128, 1, 16), torch.bfloat16),
        "state_cache": ((3, 4, 8, 1024), torch.float32),
        "draft_cache": ((1, 4, 1152, 512), torch.bfloat16),
    }
    templates = {k: torch.zeros(shape[2:], dtype=dtype) for k, (shape, dtype) in specs.items()}
    shards = {
        k: [SimpleNamespace(data_ptr=1000 * (idx + 1) + r) for r in range(16)]
        for idx, k in enumerate(specs)
    }
    engram = SimpleNamespace(hash_ids=Mock())
    ext.runner = SimpleNamespace(
        has_draft_cache=True,
        prefix_alignment=256,
        request_slots=4,
        engram=engram,
        _commit_engram_history=lambda toks, start, rid: engram.hash_ids(toks, request_id=rid),
        cache_pools=SimpleNamespace(
            layout=SimpleNamespace(prefill_specs=lambda: specs),
            reset_templates=templates,
            prefill_shards=shards,
        ),
    )

    assert ext.source_state("req") == {"state": 1, "draft_kv": 1}
    tables = {"window": (0, 1, 2), "c2a": (0,), "c1a": (0, 1)}
    ext.runner.prefill_capacity = 8192
    ext._publish_checkpoints_batch([(1, 2, tables, 0, 256, 256)])
    saved_keys = set(ext.checkpoints[(1, 1)].keys())
    assert (2, "draft_cache") in saved_keys and (3, "draft_cache") in saved_keys

    copied.clear()
    assert ext.restore_prefix("req2", dp_rank=1, state_slot=3, tokens=tuple(range(256)), tables=tables) is True
    assert any(op == "to" and nbytes == templates["draft_cache"].nbytes for op, _w, _p, _o, nbytes in copied)

    # An aligned P restart needs just the SWA page at each boundary, not the terminal state.
    ext.aligned_replay = True
    tables = {"window": (0, 1, 2, 3), "c1a": (0, 1, 2, 3)}
    ext._publish_checkpoints_batch([(1, 2, tables, 0, 512, 512)])
    expected = {(rank, part) for rank in (2, 3) for part in ("window_cache", "window_scales")}
    assert list(ext.checkpoints) == [(1, 3), (1, 1)]
    assert all(set(images) == expected for images in ext.checkpoints.values())
    assert ext.restore_prefix_partial("next", 1, 3, range(256), tables) == 256
    assert ext.source_state("req") == {"state": 1, "draft_kv": 1}
    ext.checkpoints.clear()
    fake_worker.copy_from = Mock(side_effect=RuntimeError("copy failed"))
    with pytest.raises(RuntimeError, match="copy failed"):
        ext._publish_checkpoints_batch([(1, 2, tables, 0, 512, 512)])
    assert not ext.checkpoints



def test_snapshot_save_only_skips_confirmed_local_failures():
    from itertools import count
    from pypto_serving.pd.maintenance import TransferGate
    from pypto_serving.pd.transfer import TransferError

    ext = A3Extension.__new__(A3Extension)
    ext.tp = ext.ranks = 1
    ext._window_snapshots, ext._image_counts, ext._image_ids = True, {}, count()
    ext.checkpoints = OrderedDict()
    ext.runner = SimpleNamespace(request_slots=1, cache_pools=SimpleNamespace(
        layout=SimpleNamespace(window_layers=[0], window_pages=2),
        reset_templates={k: SimpleNamespace(nbytes=64) for k in ("window_cache", "window_scales")},
    ))
    owner = Mock(uncertain=False)
    ext.transfer = Mock(owners=[owner], gate=TransferGate(1), uncertain=False)
    owner.call.side_effect = TransferError("no pinned memory")
    ext._save_checkpoints({(0, i): (0, 0, i, {}) for i in range(2)})
    assert not ext.checkpoints and ext.transfer.gate.reserve("next")
    with pytest.raises(TransferError):
        ext._checkpoint_images(0, 0, 0, {"id": 1})
    owner.uncertain = True
    owner.call.side_effect = TransferError("sync failed", uncertain=True)
    with pytest.raises(TransferError):
        ext._save_checkpoints({(0, 0): (0, 0, 0, {})})
    assert not ext.checkpoints and ext.transfer.uncertain and ext.transfer.gate.failure


def test_rank_window_snapshots_recycle_strided_pages_and_drain_partial_copies():
    from pypto_serving.pd.checkpoint import WindowSnapshots
    from pypto_serving.serving.utils.native_buffers import DeviceContext

    acl = Mock()
    host = ctypes.create_string_buffer(40)
    acl.aclrtMallocHost.side_effect = lambda p, size: setattr(p._obj, "value", ctypes.addressof(host)) or 0
    for name in ("CreateStream", "DestroyStream", "SynchronizeStream", "FreeHost"):
        getattr(acl, "aclrt" + name).return_value = 0

    def copy(dst, dp, src, sp, width, rows, kind, stream):
        for i in range(rows):
            ctypes.memmove(dst + i * dp, src + i * sp, width)
        return 0

    acl.aclrtMemcpy2dAsync.side_effect = copy
    buffers = {"window_payload": bytearray(range(96)), "window_scale": bytearray(range(24))}
    regions = {k: SimpleNamespace(handle={"address": ctypes.addressof(ctypes.c_char.from_buffer(v))},
                                  extent=len(v)) for k, v in buffers.items()}
    context = SimpleNamespace(acl=acl, check=DeviceContext.check)
    layout = (4, 3, 8, 2)
    store = WindowSnapshots(context, regions, layout)
    store.copy(layout, [(1, 2)], [])
    store.copy(layout, [(1, 0)], None)
    for buffer, width in zip(buffers.values(), (8, 2), strict=True):
        for start in range(0, len(buffer), 3 * width):
            point = start + 2 * width
            assert buffer[start:start + width] == bytes(range(point, point + width))
            assert buffer[start + width:point + width] == bytes(range(start + width, point + width))
    assert acl.aclrtMemcpy2dAsync.call_count == 4
    store.copy(layout, [(2, 1)], [])
    assert acl.aclrtMallocHost.call_count == 1
    with pytest.raises(ValueError):
        store.copy(layout, [(1, 0)], None)
    with pytest.raises(ValueError):
        store.copy(layout, [(2, 3)], None)
    acl.aclrtMemcpy2dAsync.side_effect = [0, 1]
    with pytest.raises(RuntimeError):
        store.copy(layout, [(2, 1)], None)
    assert acl.aclrtSynchronizeStream.call_count == 4
    assert not store.pending
    acl.aclrtFreeHost.return_value = 1
    store.close()
    assert acl.aclrtFreeHost.call_count == 1
    acl.aclrtDestroyStream.assert_called_once()

    store = WindowSnapshots(context, regions, layout)
    acl.aclrtMemcpy2dAsync.side_effect = [0, 0]
    acl.aclrtSynchronizeStream.return_value = 1
    with pytest.raises(RuntimeError):
        store.copy(layout, [(3, 0)], [])
    with pytest.raises(RuntimeError, match="unknown copy"):
        store.close()
    assert store.pending and acl.aclrtFreeHost.call_count == 1
