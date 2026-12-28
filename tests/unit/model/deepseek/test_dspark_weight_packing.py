# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark weight packing against the real store pipeline.

This file lives beside the DeepSeek V4 tests on purpose: it consumes the shared
synthetic W8A8 checkpoint fixture (both families read the same checkpoint
contract), wrapping it in a :class:`DSparkWeightStore` to exercise the real
load -> pack -> stack path end to end. The fixtures span at least two NZ column
blocks per weight, so unpacked round-trips verify the actual byte order rather
than coinciding with an unpacked slab.
"""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path

import pytest
import torch

from pypto_serving.model.common.eplb.state import Placement
from pypto_serving.model.common.weights.nz import unpack_nz
from pypto_serving.model.deepseek.weight_loader import deepseek_v4_local_expert_ids
from pypto_serving.model.deepseek_dspark.prepacked import PREFILL_PREFIX
from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore
from pypto_serving.tools.prepack_deepseek_dspark import _write_sidecar, build_sidecar

_RANKS = 4


def _assert_same_banks(actual, expected):
    for field in ("tensors", "prefill_tensors"):
        left, right = getattr(actual, field), getattr(expected, field)
        assert tuple(left) == tuple(right)
        for name, tensor in left.items():
            assert tensor.shape == right[name].shape, name
            assert tensor.dtype == right[name].dtype, name
            assert tensor.stride() == right[name].stride(), name
            assert torch.equal(tensor.view(torch.uint8), right[name].view(torch.uint8)), name


def _mapping_permissions(tensor):
    address = tensor.data_ptr()
    for line in Path("/proc/self/maps").read_text().splitlines():
        span, permissions, *_ = line.split()
        start, end = (int(value, 16) for value in span.split("-"))
        if start <= address < end:
            return permissions
    pytest.fail("tensor address is not mapped")


@pytest.mark.parametrize("workers", [2, 4])
def test_dspark_parallel_packing_matches_serial(deepseek_checkpoint, monkeypatch, workers):
    checkpoint = deepseek_checkpoint(compress_ratios=(0, 4, 128, 4, 128), ranks=4)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    layout = dict(ranks=4, n_routed_experts=4, compress_ratios=checkpoint.compress_ratios, num_hash_layers=1)
    monkeypatch.delenv("PYPTO_DSPARK_PACK_WORKERS", raising=False)
    serial = store.load_stacked_layer_weights(**layout)
    pack = store.load_packed_layer_weights
    barrier = threading.Barrier(workers, timeout=10)

    def concurrent_pack(layer_id, **kwargs):
        if 1 <= layer_id <= workers:
            barrier.wait()
        return pack(layer_id, **kwargs)

    monkeypatch.setattr(store, "load_packed_layer_weights", concurrent_pack)
    monkeypatch.setenv("PYPTO_DSPARK_PACK_WORKERS", str(workers))
    actual = store.load_stacked_layer_weights(**layout, shared_expert_weights=workers == 4)
    _assert_same_banks(actual, serial)


def test_dspark_parallel_failure_joins_workers_before_retry(deepseek_checkpoint, monkeypatch):
    checkpoint = deepseek_checkpoint(ranks=4)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    layout = dict(ranks=4, n_routed_experts=4, compress_ratios=checkpoint.compress_ratios, num_hash_layers=1)
    monkeypatch.setenv("PYPTO_DSPARK_PACK_WORKERS", "1")
    serial = store.load_stacked_layer_weights(**layout)
    pack = store.load_packed_layer_weights
    threads = []
    barrier = threading.Barrier(2, timeout=10)

    def fail_pack(layer_id, **kwargs):
        if layer_id in (1, 2):
            threads.append(threading.current_thread())
            barrier.wait()
        if layer_id == 1:
            raise RuntimeError("packing failed")
        return pack(layer_id, **kwargs)

    monkeypatch.setenv("PYPTO_DSPARK_PACK_WORKERS", "2")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with monkeypatch.context() as scoped:
            scoped.setattr(store, "load_packed_layer_weights", fail_pack)
            with pytest.raises(RuntimeError, match="packing failed"):
                store.load_stacked_layer_weights(**layout)
        assert len(threads) == 2 and not any(thread.is_alive() for thread in threads)
        assert torch.get_num_threads() == 2
        _assert_same_banks(store.load_stacked_layer_weights(**layout), serial)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("value", ["0", "3", "8", "auto", ""])
def test_dspark_invalid_pack_workers_before_checkpoint_read(monkeypatch, tmp_path, value):
    store = DSparkWeightStore(model_dir=tmp_path, weight_map={})
    monkeypatch.setenv("PYPTO_DSPARK_PACK_WORKERS", value)
    with pytest.raises(ValueError, match="PYPTO_DSPARK_PACK_WORKERS"):
        store.load_stacked_layer_weights(ranks=4, n_routed_experts=4, compress_ratios=(0,), num_hash_layers=1)


def test_dspark_prepacked_weights_match_online_layout(deepseek_checkpoint, tmp_path, monkeypatch, caplog):
    checkpoint = deepseek_checkpoint(compress_ratios=(0, 4, 128), ranks=4)
    model_dir = checkpoint.model_dir
    config = {
        "num_hidden_layers": len(checkpoint.compress_ratios),
        "compress_ratios": (*checkpoint.compress_ratios, 0),
        "n_routed_experts": checkpoint.n_routed_experts,
        "num_hash_layers": checkpoint.num_hash_layers,
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": checkpoint.weight_map}))
    for filename in set(checkpoint.weight_map.values()):
        os.chmod(model_dir / filename, 0o640)
    path = tmp_path / "sidecar.safetensors"
    build_sidecar(model_dir, ranks=4, tp_size=4, output=path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    with pytest.raises(FileExistsError):
        build_sidecar(model_dir, ranks=4, tp_size=4, output=path)

    store = DSparkWeightStore(model_dir=model_dir, weight_map=checkpoint.weight_map)
    layout = dict(
        ranks=4, tp_size=4, n_routed_experts=checkpoint.n_routed_experts,
        compress_ratios=checkpoint.compress_ratios, num_hash_layers=checkpoint.num_hash_layers,
    )
    online = store.load_stacked_layer_weights(**layout)
    with monkeypatch.context() as scoped:
        def fail_online(*args, **kwargs):
            pytest.fail("valid DSpark sidecar should skip all per-layer packing")

        scoped.setattr(store, "load_packed_layer_weights", fail_online)
        scoped.setenv("PYPTO_DSPARK_PACK_WORKERS", "invalid")
        mapped = store.load_stacked_layer_weights(**layout, prepacked_path=path)
        _assert_same_banks(mapped, online)
        assert _mapping_permissions(mapped.tensors["routed_w1"]) == "r--s"
        assert _mapping_permissions(mapped.prefill_tensors["wo_a"]) == "r--s"

    # An otherwise valid sidecar for a different attention TP must miss.
    different_tp = {**layout, "tp_size": 2}
    fallback = store.load_stacked_layer_weights(**different_tp, prepacked_path=path)
    assert "parallel layout mismatch" in caplog.text
    assert fallback.tensors["wo_a"].shape[1] == 2 * online.tensors["wo_a"].shape[1]

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"truncated")
    _assert_same_banks(store.load_stacked_layer_weights(**layout, prepacked_path=corrupt), online)

    # A valid header checksum does not make a wrong kernel dtype compatible.
    wrong_dtype = tmp_path / "wrong-dtype.safetensors"
    tensors = {
        **online.tensors,
        **{f"{PREFILL_PREFIX}{name}": tensor for name, tensor in online.prefill_tensors.items()},
        "routed_w1_scale": online.tensors["routed_w1_scale"].view(torch.int32),
    }
    source_layout = {key: value for key, value in layout.items() if key != "tp_size"}
    fingerprint = store.packed_stacked_layer_weights_fingerprint(**source_layout)
    with wrong_dtype.open("wb") as output:
        _write_sidecar(output, tensors, source_fingerprint=fingerprint, tp_size=4)
    _assert_same_banks(store.load_stacked_layer_weights(**layout, prepacked_path=wrong_dtype), online)
    assert "invalid shape or dtype for routed_w1_scale" in caplog.text

    # Incompatible trailing expert dimensions must also fall back even with a valid layout checksum.
    wrong_expert_shape = tmp_path / "wrong-expert-shape.safetensors"
    routed_w1 = online.tensors["routed_w1"]
    bad_tail = (routed_w1.shape[0], routed_w1.shape[1], routed_w1.shape[2] // 2, routed_w1.shape[3] * 2)
    bad_expert_tensors = {
        **online.tensors,
        **{f"{PREFILL_PREFIX}{name}": tensor for name, tensor in online.prefill_tensors.items()},
        "routed_w1": routed_w1.reshape(bad_tail).contiguous(),
    }
    with wrong_expert_shape.open("wb") as output:
        _write_sidecar(output, bad_expert_tensors, source_fingerprint=fingerprint, tp_size=4)
    _assert_same_banks(store.load_stacked_layer_weights(**layout, prepacked_path=wrong_expert_shape), online)
    assert "invalid shape or dtype for routed_w1" in caplog.text

    # A TP4 sidecar mislabeled as TP2 must fail shape validation and fall back.
    mislabeled_tp = tmp_path / "mislabeled-tp.safetensors"
    valid_tensors = {
        **online.tensors,
        **{f"{PREFILL_PREFIX}{name}": tensor for name, tensor in online.prefill_tensors.items()},
    }
    with mislabeled_tp.open("wb") as output:
        _write_sidecar(output, valid_tensors, source_fingerprint=fingerprint, tp_size=2)
    tp2_fallback = store.load_stacked_layer_weights(**different_tp, prepacked_path=mislabeled_tp)
    assert tp2_fallback.tensors["wo_a"].shape[1] == 2 * online.tensors["wo_a"].shape[1]
    assert "invalid shape or dtype for wo_a" in caplog.text

    # The fixed sidecar placement cannot supply replicas for an EPLB launch.
    placement = Placement.initial(layers=3, logical_experts=4, ranks=4, redundant_experts=4)
    with caplog.at_level("INFO"), monkeypatch.context() as scoped:
        scoped.setenv("PYPTO_DSPARK_PACK_WORKERS", "invalid")
        balanced = store.load_stacked_layer_weights(**layout, prepacked_path=path, expert_placement=placement)
    assert "EPLB requires online expert placement" in caplog.text
    assert balanced.tensors["routed_w1"].numel() == 2 * online.tensors["routed_w1"].numel()

    store_with_missing_shard = DSparkWeightStore(
        model_dir=model_dir, weight_map={**checkpoint.weight_map, "unused.weight": "missing.safetensors"},
    )
    fallback = store_with_missing_shard.load_stacked_layer_weights(**layout, prepacked_path=path)
    _assert_same_banks(fallback, online)
    assert "Cannot fingerprint checkpoint for DSpark prepacked weights" in caplog.text

    # Mixed source shard permissions must produce the most restrictive mode.
    shard_names = sorted(set(checkpoint.weight_map.values()))
    assert len(shard_names) >= 2
    os.chmod(model_dir / shard_names[0], 0o644)
    os.chmod(model_dir / shard_names[1], 0o600)
    restricted = tmp_path / "restricted.safetensors"
    build_sidecar(model_dir, ranks=4, tp_size=4, output=restricted)
    assert stat.S_IMODE(restricted.stat().st_mode) == 0o600

    # A checkpoint update also invalidates the artifact even at the same TP.
    shard = model_dir / next(iter(checkpoint.weight_map.values()))
    shard_stat = shard.stat()
    os.utime(shard, ns=(shard_stat.st_atime_ns, shard_stat.st_mtime_ns - 1_000_000_000))
    _assert_same_banks(store.load_stacked_layer_weights(**layout, prepacked_path=path), online)
    assert caplog.text.count("parallel layout mismatch") == 2


def test_dspark_prepack_defaults_n_routed_experts_to_256(tmp_path, monkeypatch):
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()
    shard = model_dir / "model.safetensors"
    shard.write_bytes(b"")
    (model_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 1, "compress_ratios": [0]}))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.attn_norm.weight": shard.name}})
    )
    seen = []

    def fake_fingerprint(self, **kwargs):
        seen.append(kwargs["n_routed_experts"])
        return "fp"

    def fake_load(self, **kwargs):
        seen.append(kwargs["n_routed_experts"])
        raise RuntimeError("stop after layout capture")

    monkeypatch.setattr(DSparkWeightStore, "packed_stacked_layer_weights_fingerprint", fake_fingerprint)
    monkeypatch.setattr(DSparkWeightStore, "load_stacked_layer_weights", fake_load)
    with pytest.raises(RuntimeError, match="stop after layout capture"):
        build_sidecar(model_dir, ranks=4, tp_size=4, output=tmp_path / "out.safetensors")
    assert seen == [256, 256]


def test_dspark_missing_sidecar_can_pack_into_shared_expert_slabs(deepseek_checkpoint, tmp_path):
    checkpoint = deepseek_checkpoint(compress_ratios=(0,), ranks=4)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    layout = dict(ranks=4, tp_size=4, n_routed_experts=4, compress_ratios=(0,), num_hash_layers=1)
    online = store.load_stacked_layer_weights(**layout)
    fallback = store.load_stacked_layer_weights(
        **layout, prepacked_path=tmp_path / "missing.safetensors", shared_expert_weights=True
    )
    _assert_same_banks(fallback, online)
    for name in ("routed_w1", "routed_w3", "routed_w2"):
        assert _mapping_permissions(fallback.tensors[name]) == "rw-s"
    assert _mapping_permissions(fallback.tensors["routed_w1_scale"]) == "rw-p"


def test_dspark_prepack_rejects_dangling_symlink_before_loading(tmp_path):
    dangling = tmp_path / "dangling.safetensors"
    dangling.symlink_to(tmp_path / "missing-target.safetensors")
    with pytest.raises(FileExistsError):
        build_sidecar(tmp_path / "missing-checkpoint", ranks=4, tp_size=4, output=dangling)
    assert dangling.is_symlink()


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_dspark_stacked_weights_nz_round_trip(deepseek_checkpoint, tp_size):
    checkpoint = deepseek_checkpoint(
        compress_ratios=(0, 4, 128, 4),
        n_routed_experts=4,
        num_hash_layers=1,
        ranks=_RANKS,
    )
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    weights = store.load_stacked_layer_weights(
        ranks=_RANKS,
        tp_size=tp_size,
        n_routed_experts=4,
        compress_ratios=(0, 4, 128, 4),
        num_hash_layers=1,
    )
    tensors = weights.tensors
    layers = range(4)
    local_groups = 8 // tp_size

    # A missing NZ pass would leave these bytes equal to their own unpacking.
    # Both output projections are covered, in both packed dtypes.
    for name in ("wo_a", "wo_b", "wq_a", "shared_w2"):
        assert not torch.equal(tensors[name], unpack_nz(tensors[name])), name

    # New-layer-axis NZ banks: a layer is an index, and every rank holds the
    # same (replicated) checkpoint tensor once unpacked.
    for name, suffix, transpose in (
        ("wq_a", "attn.wq_a.weight", True),
        ("wq_b", "attn.wq_b.weight", True),
        ("shared_w2", "ffn.shared_experts.w2.weight", False),
    ):
        slab = tensors[name]
        assert slab.shape[1] == 4, name  # the new layer axis, not merged rows
        unpacked = unpack_nz(slab)
        for layer in layers:
            expected = store.load_tensor(f"layers.{layer}.{suffix}")
            if transpose:
                expected = expected.t().contiguous()
            assert torch.equal(unpacked[0, layer], expected), (name, layer)

    # Group-merged NZ banks (wo_a / wo_b): a layer is a group window on axis 1 and
    # each TP rank owns its own two groups.
    for layer in layers:
        wo_a = store.load_tensor(f"layers.{layer}.attn.wo_a.weight").reshape(8, 16, 32)
        wo_b = (
            store.load_tensor(f"layers.{layer}.attn.wo_b.weight")
            .reshape(16, 8, 64)
            .permute(1, 0, 2)
            .contiguous()
        )
        for rank in range(_RANKS):
            tp = rank % tp_size
            groups = slice(tp * local_groups, (tp + 1) * local_groups)
            assert torch.equal(
                unpack_nz(tensors["wo_a"])[rank, layer * local_groups : (layer + 1) * local_groups],
                wo_a[groups],
            ), ("wo_a", rank, layer)
            assert torch.equal(
                unpack_nz(tensors["wo_b"])[rank, layer * local_groups : (layer + 1) * local_groups],
                wo_b[groups],
            ), ("wo_b", rank, layer)

    # Expert-merged NZ banks: a layer is a window on the local-expert axis.
    unpacked = unpack_nz(tensors["routed_w1"])
    for rank in range(_RANKS):
        local_ids = deepseek_v4_local_expert_ids(rank=rank, ranks=_RANKS, n_routed_experts=4)
        for layer in layers:
            for local_index, expert in enumerate(local_ids):
                expected = store.load_tensor(f"layers.{layer}.ffn.experts.{expert}.w1.weight")
                assert torch.equal(unpacked[rank, layer * len(local_ids) + local_index], expected)

    # The DSpark-ND names must stay row-major: comparing without unpacking is the
    # assertion -- an NZ-packed wkv would only match after unpack_nz. wkv merges
    # its layers on the row axis (ND, so a row window is addressable).
    for layer in (0, 2):
        expected = store.load_tensor(f"layers.{layer}.attn.wkv.weight").t().contiguous()
        rows = int(expected.shape[0])
        assert torch.equal(tensors["wkv"][0, layer * rows : (layer + 1) * rows], expected)

    # Prefill reads the o-projection pair ND: its bytes equal the *unpacked*
    # decode bytes, and applying unpack_nz to the prefill side would scramble
    # them -- the inverse goes on the decode side only.
    assert torch.equal(weights.prefill_tensors["wo_a"], unpack_nz(tensors["wo_a"]))
    assert torch.equal(weights.prefill_tensors["wo_b"], unpack_nz(tensors["wo_b"]))

    # Prefill's CSA indexer projection is NZ on a new layer axis while decode's
    # stays the flat ND row window; both unpack to the same per-layer matrices.
    prefill_csa = unpack_nz(weights.prefill_tensors["csa_weights_proj"])
    decode_csa = tensors["csa_weights_proj"]
    assert prefill_csa.shape[1] == 2  # the two ratio-4 layers
    rows = int(decode_csa.shape[1]) // 2
    for layer in range(2):
        assert torch.equal(prefill_csa[0, layer], decode_csa[0, layer * rows : (layer + 1) * rows])

    # Upload-once: the prefill slabs are popped and re-keyed to the kernel arg
    # names, so no `prefill_` rule name survives in either dict -- a survivor
    # would mean the runner uploads that slab a second time under its rule name.
    for name in ("prefill_wo_a", "prefill_wo_b", "prefill_csa_weights_proj"):
        assert name not in tensors, name
        assert name not in weights.prefill_tensors, name
    for name in ("wo_a", "wo_b", "csa_weights_proj"):
        assert name in weights.prefill_tensors, name


def test_resident_routed_weights_skip_reads_and_keep_other_banks(deepseek_checkpoint):
    layout = dict(compress_ratios=(0, 4, 128), n_routed_experts=4, num_hash_layers=1, ranks=_RANKS)
    checkpoint = deepseek_checkpoint(**layout)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    full = store.load_stacked_layer_weights(**layout)
    # Removing these index entries makes any attempt to read a resident payload fail.
    available = {
        key: shard
        for key, shard in checkpoint.weight_map.items()
        if not (".ffn.experts." in key and key.endswith(".weight"))
    }
    partial = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=available)
    actual = partial.load_stacked_layer_weights(**layout, include_routed_weights=False)
    assert actual.tensors.keys() == full.tensors.keys() - {"routed_w1", "routed_w2", "routed_w3"}
    assert actual.prefill_tensors.keys() == full.prefill_tensors.keys()
    for key, bank in actual.tensors.items():
        assert torch.equal(bank, full.tensors[key]), key
    for key, bank in actual.prefill_tensors.items():
        assert torch.equal(bank, full.prefill_tensors[key]), key


@pytest.mark.parametrize(("tp_size", "replicas", "load_routed"), [(4, 0, False), (2, 8, False), (4, 0, True)])
def test_rank_local_decode_banks_match_world_slices(deepseek_checkpoint, tp_size, replicas, load_routed):
    layout = dict(compress_ratios=(0, 4, 128), n_routed_experts=8, num_hash_layers=1, ranks=8)
    checkpoint = deepseek_checkpoint(**layout)
    placement = (
        Placement.initial(layers=3, logical_experts=8, ranks=8, redundant_experts=replicas) if replicas else None
    )
    options = dict(**layout, tp_size=tp_size, expert_placement=placement, include_routed_weights=load_routed)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    world = store.load_stacked_layer_weights(**options)
    # Cover rank zero and two ranks that share a TP shard but own different EP slots.
    for rank in (0, 3, 7):
        available = {}
        for key, shard in checkpoint.weight_map.items():
            if ".ffn.experts." in key:
                prefix, expert_suffix = key.split(".ffn.experts.")
                layer = int(prefix.split(".")[-1])
                expert = int(expert_suffix.split(".")[0])
                owned = placement.physical_to_logical[layer].reshape(8, -1)[rank] if placement else (rank,)
                if expert not in owned or (not load_routed and key.endswith(".weight")):
                    continue
            available[key] = shard
        worker = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=available)
        local = worker.load_stacked_layer_weights(**options, local_rank=rank)
        assert local.tensors.keys() == world.tensors.keys()
        for key, bank in local.tensors.items():
            assert torch.equal(bank, world.tensors[key][rank : rank + 1]), (rank, key)
        for key, bank in local.prefill_tensors.items():
            assert torch.equal(bank, world.prefill_tensors[key][rank : rank + 1]), (rank, key)


def test_rank_local_drafter_banks_match_world_slices(dspark_drafter_checkpoint):
    model_dir, index = dspark_drafter_checkpoint
    options = dict(ranks=8, tp_size=4, n_routed_experts=8)
    full = DSparkWeightStore(model_dir=model_dir, weight_map=index).load_drafter_weights(**options)
    for rank in (0, 2, 6, 7):
        # Keep the complete checkpoint index, but make another rank's expert payload unreadable.
        partial = {name: ("absent.safetensors" if ".experts." in name and f".experts.{rank}." not in name else shard)
                   for name, shard in index.items()}
        store = DSparkWeightStore(model_dir=model_dir, weight_map=partial)
        local = store.load_drafter_weights(**options, local_rank=rank)
        assert local.tensors.keys() == full.tensors.keys()
        for name, bank in local.tensors.items():
            assert torch.equal(bank, full.tensors[name][rank : rank + 1]), (rank, name)


@pytest.mark.parametrize("bad_rank", [False, True, 1.5, -1, 8])
def test_main_invalid_physical_rank(deepseek_checkpoint, bad_rank):
    layout = dict(compress_ratios=(0, 4, 128), n_routed_experts=8, num_hash_layers=1, ranks=8)
    checkpoint = deepseek_checkpoint(**layout)
    store = DSparkWeightStore(model_dir=checkpoint.model_dir, weight_map=checkpoint.weight_map)
    with pytest.raises(ValueError, match="DSpark weight rank"):
        store.load_stacked_layer_weights(**layout, tp_size=4, local_rank=bad_rank)


@pytest.mark.parametrize("bad_rank", [False, True, 1.5, -1, 8])
def test_drafter_invalid_physical_rank(dspark_drafter_checkpoint, bad_rank):
    model_dir, index = dspark_drafter_checkpoint
    store = DSparkWeightStore(model_dir=model_dir, weight_map=index)
    with pytest.raises(ValueError, match="DSpark weight rank"):
        store.load_drafter_weights(ranks=8, n_routed_experts=8, tp_size=4, local_rank=bad_rank)
