# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for V4.1 startup prefetch and parallel per-rank upload."""

import ctypes
from contextlib import closing
from types import SimpleNamespace
import threading

import pytest
import torch
from pypto.runtime import DeviceTensor

from pypto_serving.model.deepseek_v41.resident_resources import (
    ResidentDSparkEmbedding,
    ResidentDSparkWeights,
)
from pypto_serving.model.deepseek_v41.npu_runner import _prefetch_layer_slices
from pypto_serving.model.deepseek_v41.weight_loader import (
    _ALL,
    _SINGLE,
    DecodeWeightLayout,
    DecodeWeightSlice,
    ResidentFullDecodeWeights,
)


class _FakeWorker:
    def __init__(self):
        self._lock = threading.Lock()
        self.allocs = []
        self.freed = []
        self.copy_calls = []
        self._backing = {}

    def alloc_tensor(self, shape, dtype, *, worker_id=0):
        backing = torch.empty(shape, dtype=dtype)
        shard = DeviceTensor(backing.data_ptr(), tuple(shape), dtype)
        with self._lock:
            self.allocs.append((worker_id, shard))
            self._backing[(worker_id, shard.data_ptr)] = backing
        return shard

    def backing(self, shard, *, worker_id):
        return self._backing[(worker_id, shard.data_ptr)]

    def alloc_stacked_tensor(self, host):
        shards = [self.alloc_tensor(tuple(host.shape[1:]), host.dtype, worker_id=r)
                  for r in range(host.shape[0])]
        for r, shard in enumerate(shards):
            self._backing[(r, shard.data_ptr)].copy_(host[r])
        return SimpleNamespace(shards=tuple(shards), shape=tuple(host.shape))

    def copy_to(self, dst_ptr, src_ptr, nbytes, *, dst_offset=0, worker_id=0):
        with self._lock:
            backing = self._backing[(worker_id, dst_ptr)]
            self.copy_calls.append((worker_id, dst_offset, nbytes))
        ctypes.memmove(backing.data_ptr() + dst_offset, src_ptr, nbytes)

    def free_tensor(self, tensor, *, worker_id=0):
        with self._lock:
            self.freed.append((worker_id, tensor))

    def free_stacked_tensor(self, tensor):
        for r, shard in enumerate(tensor.shards):
            self.free_tensor(shard, worker_id=r)


def test_prefetch_layer_slices_preserves_order_and_overlaps():
    produced = []
    started_second = threading.Event()
    release_first = threading.Event()

    def gen():
        for i in range(4):
            produced.append(i)
            if i == 1:
                started_second.set()
            yield i

    consumed = []
    with closing(_prefetch_layer_slices(gen(), max_buffered_slices=2)) as it:
        first = next(it)
        consumed.append(first)
        # Producer should run ahead to item 1 while consumer pauses on item 0.
        assert started_second.wait(timeout=2.0)
        release_first.set()
        consumed.extend(it)

    assert consumed == [0, 1, 2, 3]
    assert produced == [0, 1, 2, 3]


def test_prefetch_layer_slices_propagates_error_and_closes_cleanly():
    def failing():
        yield 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        list(_prefetch_layer_slices(failing(), max_buffered_slices=2))

    closed = threading.Event()

    def infinite():
        try:
            i = 0
            while True:
                yield i
                i += 1
        finally:
            closed.set()

    with closing(_prefetch_layer_slices(infinite(), max_buffered_slices=2)) as it:
        assert next(it) == 0
    assert closed.wait(timeout=2.0)


def test_resident_full_decode_weights_parallel_rank_copy_exact_bytes():
    worker = _FakeWorker()
    layout = DecodeWeightLayout(world=4, layers=2, kv_sources=1, index_sources=1, c2a_sources=1)
    expected = {}
    slices = []
    for idx, name in enumerate(sorted(_ALL)):
        if name in _SINGLE:
            tensor = torch.full((4, 4), idx + 1, dtype=torch.float32)
            expected[name] = tensor.clone()
            slices.append(DecodeWeightSlice(name, 0, tensor))
        else:
            slots = layout.slots(name)
            # Make one field >= 64 KiB per rank to exercise the parallel copy path.
            cols = 4096 if name == "routed_w1" else 4
            per_slot = []
            for slot in range(slots):
                t = torch.stack([
                    torch.full((4, cols), float(idx * 100 + slot * 10 + r), dtype=torch.float32)
                    for r in range(4)
                ])
                per_slot.append(t)
                slices.append(DecodeWeightSlice(name, slot, t))
            expected[name] = per_slot

    resident = ResidentFullDecodeWeights(worker, layout, tuple(_ALL), slices)
    try:
        for name, target in resident._full.items():
            if name in _SINGLE:
                for r in range(4):
                    assert torch.equal(worker.backing(target.shards[r], worker_id=r), expected[name][r])
            else:
                for slot, slot_tensor in enumerate(expected[name]):
                    for r in range(4):
                        actual = worker.backing(target.shards[r], worker_id=r)
                        if actual.ndim == 3:
                            assert torch.equal(actual[slot], slot_tensor[r])
                        else:
                            rows = slot_tensor.shape[1]
                            assert torch.equal(actual[slot * rows:(slot + 1) * rows], slot_tensor[r])
    finally:
        resident.close()


def test_resident_dspark_embedding_reads_once_and_replicates(monkeypatch):
    vocab, hidden, world = 12, 8, 4
    full_embed = torch.arange(vocab * hidden, dtype=torch.bfloat16).reshape(vocab, hidden)
    read_calls = []

    class _FakeLoader:
        def __init__(self, model_dir, **kwargs):
            self.config = SimpleNamespace(vocab_size=vocab, hidden_size=hidden)

        def load_rows(self, name, start, stop):
            read_calls.append((name, start, stop))
            return SimpleNamespace(weight=full_embed[start:stop].clone())

    import pypto_serving.model.deepseek_v41.weight_loader as wl

    monkeypatch.setattr(wl, "V41WeightLoader", _FakeLoader)
    worker = _FakeWorker()
    emb = ResidentDSparkEmbedding(worker, "/fake", world, chunk_rows=5)
    try:
        # 12 rows with chunk_rows=5 -> 3 reads total (NOT 3 * world = 12).
        assert read_calls == [
            ("embed.weight", 0, 5),
            ("embed.weight", 5, 10),
            ("embed.weight", 10, 12),
        ]
        assert len(emb.tensor.shards) == world
        for rank in range(world):
            assert torch.equal(worker.backing(emb.tensor.shards[rank], worker_id=rank), full_embed)
    finally:
        emb.close()


def test_resident_dspark_weights_parallel_layers_and_heads(monkeypatch):
    world = 4

    class _FakeLoader:
        def __init__(self, model_dir, *, ep_rank=0, **kwargs):
            self.ep_rank = ep_rank

    class _FakeContract:
        def __init__(self, loader):
            self.rank = loader.ep_rank

        def load_heads(self):
            return SimpleNamespace(tensors={
                "draft_head": torch.full((2, 4), 7.0, dtype=torch.bfloat16),
            })

        def load_layer_packed(self, layer):
            val = float(self.rank * 10 + layer + 1)
            return SimpleNamespace(tensors={
                "draft_w": torch.full((2, 4), val, dtype=torch.bfloat16),
            })

    import pypto_serving.model.deepseek_v41.dspark_weights as dw
    import pypto_serving.model.deepseek_v41.weight_loader as wl

    monkeypatch.setattr(wl, "V41WeightLoader", _FakeLoader)
    monkeypatch.setattr(dw, "V41DSparkWeightContract", _FakeContract)

    worker = _FakeWorker()
    weights = ResidentDSparkWeights(worker, "/fake", world)
    try:
        head = weights.full("draft_head")
        for rank in range(world):
            assert torch.equal(
                worker.backing(head.shards[rank], worker_id=rank),
                torch.full((2, 4), 7.0, dtype=torch.bfloat16),
            )
        draft_w = weights.full("draft_w")
        for rank in range(world):
            for layer in range(3):
                expected = torch.full((2, 4), float(rank * 10 + layer + 1), dtype=torch.bfloat16)
                assert torch.equal(worker.backing(draft_w.shards[rank], worker_id=rank)[layer], expected)
    finally:
        weights.close()
