# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for Phase 2b V4.1 startup, weight loading, and /dev/shm optimizations."""

from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.model.deepseek_v41.resident_resources import ResidentDSparkWeights
from pypto_serving.model.deepseek_v41.weight_loader import (
    _ALL,
    _SINGLE,
    DecodeWeightBank,
    DecodeWeightLayout,
    DecodeWeightSlice,
    ResidentFullDecodeWeights,
    _RankTensorGroup,
    _V41SafetensorsStore,
    _pack_rank_values,
    _qkv_replicated_across_ranks,
    pack_megamoe_routed_panels,
    pack_megamoe_routed_scales,
    pack_native_expert,
    stack_bytes,
)

from tests.unit.model.deepseek_v41.test_startup_parallel_upload import _FakeWorker


def _write_minimal_safetensors(path, tensors: dict[str, torch.Tensor]):
    header = {}
    chunks = []
    offset = 0
    dtype_names = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.float8_e8m0fnu: "F8_E8M0",
    }
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_names[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def test_direct_slice_session_contiguous_row_slices_and_load_many(tmp_path):
    shard = tmp_path / "model-00001.safetensors"
    embed = torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8)
    vec = torch.arange(10, dtype=torch.float32)
    _write_minimal_safetensors(shard, {"embed.weight": embed, "norm.weight": vec})

    store = _V41SafetensorsStore(
        model_dir=tmp_path,
        weight_map={"embed.weight": shard.name, "norm.weight": shard.name},
    )
    # Fail loudly if _DirectSliceSession falls back to safe_open on contiguous row slices.
    def _forbid_safe_open(*args, **kwargs):
        raise AssertionError("contiguous leading-axis slice must not fall back to safe_open")

    store._safe_open_fn = _forbid_safe_open

    with store.slice_session() as session:
        part1 = session.load_slice(
            "embed.weight", (slice(3, 9), slice(0, 8)), shape=(16, 8), dtype="BF16",
        )
        part2 = session.load_slice(
            "embed.weight", (slice(10, 16), slice(0, 8)), shape=(16, 8), dtype="BF16",
        )
        part1d = session.load_slice(
            "norm.weight", (slice(2, 7),), shape=(10,), dtype="F32",
        )
        loaded = session.load_many(["embed.weight", "norm.weight"])
        assert len(session.files) == 1

    assert torch.equal(part1, embed[3:9])
    assert torch.equal(part2, embed[10:16])
    assert torch.equal(part1d, vec[2:7])
    assert torch.equal(loaded["embed.weight"], embed)
    assert torch.equal(loaded["norm.weight"], vec)


@pytest.mark.parametrize("is_w2", [False, True])
def test_pack_native_expert_single_pass_bit_exact(is_w2):
    n = 512
    half_k = 256  # k = 512
    weight = torch.randint(-128, 128, (n, half_k), dtype=torch.int8)
    scale = torch.randint(0, 240, (n, half_k // 16), dtype=torch.uint8).view(torch.float8_e8m0fnu)

    # Reference 3-pass implementation
    ref_packed = weight.contiguous().view(torch.uint8).unflatten(-1, (-1, 16))
    ref_packed = ref_packed.transpose(-3, -2).contiguous()
    ref_packed = pack_megamoe_routed_panels(
        ref_packed, k=2 * half_k, n=n, is_w2=is_w2,
    ).reshape(n * half_k // 128, 128)
    ref_codes = scale.contiguous().view(torch.uint8)
    ref_scaled_kn = torch.where(ref_codes == 255, ref_codes, ref_codes + 6).T.contiguous().view(scale.dtype)
    ref_scale = pack_megamoe_routed_scales(
        ref_scaled_kn, k=2 * half_k, n=n, is_w2=is_w2,
    ).reshape(2 * half_k // 32, n)

    actual_packed, actual_scale = pack_native_expert(weight, scale, is_w2=is_w2)
    assert torch.equal(actual_packed, ref_packed)
    assert torch.equal(actual_scale.view(torch.uint8), ref_scale.view(torch.uint8))


def test_replicated_view_and_rank_tensor_group_upload_parity():
    t0 = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    replicated = stack_bytes([t0, t0, t0, t0])
    assert replicated.shape == (4, 4, 4)
    assert replicated.stride(0) == 0
    assert _qkv_replicated_across_ranks((replicated,))

    distinct = [torch.full((4, 4), float(r + 1), dtype=torch.float32) for r in range(4)]
    grouped = _pack_rank_values(distinct, stack_ranks=False)
    assert isinstance(grouped, _RankTensorGroup)
    assert grouped.shape == (4, 4, 4)
    assert not _qkv_replicated_across_ranks((grouped,))

    # Verify ResidentFullDecodeWeights uploads replicated views (including _SINGLE) and _RankTensorGroup identically.
    worker = _FakeWorker()
    layout = DecodeWeightLayout(world=4, layers=1, kv_sources=1, index_sources=1, c2a_sources=1)
    expected = {}
    slices = []
    for idx, name in enumerate(sorted(_ALL)):
        if name in _SINGLE:
            base = torch.full((4, 4), float(idx + 1), dtype=torch.bfloat16)
            rep = stack_bytes([base] * 4)
            expected[name] = [base] * 4
            slices.append(DecodeWeightSlice(name, 0, rep))
        elif name.startswith("routed_"):
            per_rank = [torch.full((4, 4), float(idx * 10 + r), dtype=torch.float32) for r in range(4)]
            expected[name] = per_rank
            slices.append(DecodeWeightSlice(name, 0, _RankTensorGroup(tuple(per_rank))))
        else:
            base = torch.full((4, 4), float(idx + 2), dtype=torch.float32)
            rep = stack_bytes([base] * 4)
            expected[name] = [base] * 4
            slices.append(DecodeWeightSlice(name, 0, rep))

    resident = ResidentFullDecodeWeights(worker, layout, tuple(_ALL), slices)
    try:
        for name, target in resident._full.items():
            for r in range(4):
                actual = worker.backing(target.shards[r], worker_id=r)
                if name in _SINGLE:
                    assert torch.equal(actual, expected[name][r])
                elif actual.ndim == 3:
                    assert torch.equal(actual[0], expected[name][r])
                else:
                    assert torch.equal(actual[:4], expected[name][r])
    finally:
        resident.close()

    # Verify DecodeWeightBank also accepts replicated views (stride(0) == 0).
    bank = DecodeWeightBank(layout)
    rep_item = DecodeWeightSlice("hc_attn_fn", 0, stack_bytes([t0] * 4))
    bank.preallocate([rep_item])
    bank.append(rep_item)
    for r in range(4):
        assert torch.equal(bank.tensors["hc_attn_fn"][0, r], t0)


def test_checkpoint_metadata_cache_revalidates_shard_symlinks(tmp_path, monkeypatch):
    import pypto_serving.model.deepseek_v41.weight_loader as wl

    model_dir = tmp_path / "model"
    outside_dir = tmp_path / "outside"
    model_dir.mkdir()
    outside_dir.mkdir()
    shard = model_dir / "model-00001.safetensors"
    shard.write_bytes(b"ok")
    outside_shard = outside_dir / "escape.safetensors"
    outside_shard.write_bytes(b"escape")

    (model_dir / "config.json").write_text(
        json.dumps({"text_config": {"n_routed_experts": 4}}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w0": shard.name}}),
        encoding="utf-8",
    )

    parse_calls = 0
    orig_from_dict = wl.V41TextConfig.from_dict

    def _fake_from_dict(_raw):
        nonlocal parse_calls
        parse_calls += 1
        return SimpleNamespace()

    monkeypatch.setattr(wl, "_CHECKPOINT_METADATA_CACHE", {})
    monkeypatch.setattr(wl.V41TextConfig, "from_dict", staticmethod(_fake_from_dict))
    monkeypatch.setattr(wl, "backbone_weight_specs", lambda _raw: {"w0": object()})
    monkeypatch.delenv("PYPTO_V41_SHARED_SHARD_DIR", raising=False)

    entry1 = wl.V41WeightLoader._load_checkpoint_metadata(model_dir)
    entry2 = wl.V41WeightLoader._load_checkpoint_metadata(model_dir)
    assert entry1 is entry2
    assert parse_calls == 1

    # Repointing the shard symlink outside model_dir without touching config/index
    # must still be rejected even when metadata is served from cache.
    shard.unlink()
    shard.symlink_to(outside_shard)
    with pytest.raises(ValueError, match="must stay inside model or shared shard directory"):
        wl.V41WeightLoader._load_checkpoint_metadata(model_dir)
    assert orig_from_dict is not None


def test_resident_dspark_weights_split_contract_reads_shared_once(monkeypatch):
    world = 4
    shared_calls = []
    routed_calls = []

    class _FakeLoader:
        def __init__(self, model_dir, *, ep_rank=0, **kwargs):
            self.ep_rank = ep_rank

    class _SplitContract:
        def __init__(self, loader):
            self.rank = loader.ep_rank

        def load_heads(self):
            return SimpleNamespace(tensors={
                "draft_head": torch.full((2, 4), 3.0, dtype=torch.bfloat16),
            })

        def load_layer_shared_packed(self, layer):
            shared_calls.append((self.rank, layer))
            return {"shared_w": torch.full((2, 4), float(100 + layer), dtype=torch.bfloat16)}

        def load_layer_routed_packed(self, layer):
            routed_calls.append((self.rank, layer))
            return {"routed_w": torch.full((2, 4), float(self.rank * 10 + layer), dtype=torch.bfloat16)}

    import pypto_serving.model.deepseek_v41.dspark_weights as dw
    import pypto_serving.model.deepseek_v41.weight_loader as wl

    monkeypatch.setattr(wl, "V41WeightLoader", _FakeLoader)
    monkeypatch.setattr(dw, "V41DSparkWeightContract", _SplitContract)

    worker = _FakeWorker()
    weights = ResidentDSparkWeights(worker, "/fake", world)
    try:
        # Shared non-expert layer weights must be loaded ONLY once per draft layer (rank 0).
        assert shared_calls == [(0, 0), (0, 1), (0, 2)]
        assert sorted(routed_calls) == [(r, l) for r in range(world) for l in range(3)]
        shared_w = weights.full("shared_w")
        routed_w = weights.full("routed_w")
        for rank in range(world):
            for layer in range(3):
                assert torch.equal(
                    worker.backing(shared_w.shards[rank], worker_id=rank)[layer],
                    torch.full((2, 4), float(100 + layer), dtype=torch.bfloat16),
                )
                assert torch.equal(
                    worker.backing(routed_w.shards[rank], worker_id=rank)[layer],
                    torch.full((2, 4), float(rank * 10 + layer), dtype=torch.bfloat16),
                )
    finally:
        weights.close()


def test_prefill_metadata_skips_full_embedding_and_lazy_main_buffers():
    from pypto_serving.model.deepseek_v41.metadata import PrefillMetadataResources
    from pypto_serving.model.deepseek_v41.task_args import RequestLedger
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topo = SegmentTopology.for_prefill(dp=4, max_tokens=64, lm_head_tp=4)
    cos = torch.zeros((256, 32), dtype=torch.float32)
    sin = torch.zeros((256, 32), dtype=torch.float32)
    meta = PrefillMetadataResources(
        topo, max_seq_len=256, max_requests=4,
        window_pages=8, c2a_pages=8, c1a_pages=8,
        rope_tables=(cos, sin), compressed_rope_tables=(cos, sin),
        full_hidden_size=128, allocate_full_embedding=False,
    )
    assert "full_embedding" not in meta.fields
    assert "embedding" not in meta.full_arguments()
    assert bool((meta._history_slots_view == -1).all())
    assert bool((meta._main_slots_view == -1).all())
    assert bool((meta._main_map_view == -1).all())

    ledger = RequestLedger(max_requests=4, max_seq_len=256, partitions=4, sliding_groups=("window",))
    step = ledger.begin_prefill([
        ("r0", 0, 0, (1, 2, 3, 4), 4, {"window": (0,), "c2a": (0,), "c1a": (0,)}),
    ])
    with pytest.raises(ValueError, match="embedding buffer was not allocated"):
        meta.stage_full(step, embeddings=torch.zeros((4, 128), dtype=torch.bfloat16))
    counts = meta.stage_full(step, embeddings=None)
    assert counts == (4, 0, 0, 0)
    assert torch.equal(
        meta.fields["full_embedding_ids"][0, :4],
        torch.tensor([1, 2, 3, 4], dtype=torch.int64),
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_pack_qkv_proj_weights_raw_bit_exact_with_nz_roundtrip(indexed):
    from pypto_serving.model.deepseek_v41.weight_loader import pack_nz
    from pypto_serving.model.deepseek_v41.weight_spec import (
        fp8_input_major,
        pack_qkv_proj_weights,
        pack_qkv_proj_weights_raw,
    )

    def _rand_fp8(n, k):
        w = torch.randint(0, 200, (n, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
        s = torch.randint(1, 240, (n // 32, k // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return w, s

    wq_a, wq_a_s = _rand_fp8(64, 128)
    wq_b, wq_b_s = _rand_fp8(96, 64)
    wkv, wkv_s = _rand_fp8(32, 128)
    q_norm = torch.randn(64, dtype=torch.bfloat16)

    wq_a_nz, wq_a_ps = fp8_input_major(wq_a, wq_a_s)
    wq_b_nz, wq_b_ps = fp8_input_major(wq_b, wq_b_s)
    wkv_nz, wkv_ps = fp8_input_major(wkv, wkv_s)
    wq_a_nz = pack_nz(wq_a_nz)
    wq_b_nz = pack_nz(wq_b_nz)
    wkv_nz = pack_nz(wkv_nz)

    if indexed:
        idx_w, idx_s = _rand_fp8(64, 64)
        idx_nz, idx_ps = fp8_input_major(idx_w, idx_s)
        idx_nz = pack_nz(idx_nz)
        expected = pack_qkv_proj_weights(
            wq_a_nz, wq_a_ps, wq_b_nz, wq_b_ps, wkv_nz, wkv_ps, q_norm,
            index_wq_b=idx_nz, index_wq_b_scale=idx_ps,
        )
        actual = pack_qkv_proj_weights_raw(
            wq_a, wq_a_s, wq_b, wq_b_s, wkv, wkv_s, q_norm,
            index_wq_b=idx_w, index_wq_b_scale=idx_s,
        )
    else:
        expected = pack_qkv_proj_weights(
            wq_a_nz, wq_a_ps, wq_b_nz, wq_b_ps, wkv_nz, wkv_ps, q_norm,
        )
        actual = pack_qkv_proj_weights_raw(
            wq_a, wq_a_s, wq_b, wq_b_s, wkv, wkv_s, q_norm,
        )

    assert actual.dtype == expected.dtype == torch.uint8
    assert torch.equal(actual, expected)


def test_packed_engram_shard_stream_bit_exact_and_edge_cases(tmp_path):
    import numpy as np
    from pypto_serving.model.deepseek_v41.engram import _PackedEngramShardStream

    payload_bytes = 256
    scale_bytes = 8
    row_bytes = payload_bytes + scale_bytes
    shard_rows = 400
    # Layer 0 has full shard + extra rows; layer 1 has fewer rows than shard_rows (zero-padded tail).
    l0_rows = 600
    l1_rows = 310
    p0 = np.random.default_rng(1).integers(0, 256, size=(l0_rows, payload_bytes), dtype=np.uint8)
    s0 = np.random.default_rng(2).integers(0, 256, size=(l0_rows, scale_bytes), dtype=np.uint8)
    p1 = np.random.default_rng(3).integers(0, 256, size=(l1_rows, payload_bytes), dtype=np.uint8)
    s1 = np.random.default_rng(4).integers(0, 256, size=(l1_rows, scale_bytes), dtype=np.uint8)

    # Layer 0 shares one file for payload+scale with non-zero offsets; layer 1 uses separate files.
    f0 = tmp_path / "l0.bin"
    f0_p_off = 16
    f0_s_off = f0_p_off + p0.nbytes + 24
    f0.write_bytes(b"\xaa" * f0_p_off + p0.tobytes() + b"\xbb" * 24 + s0.tobytes())
    f1p = tmp_path / "l1_p.bin"
    f1s = tmp_path / "l1_s.bin"
    f1p.write_bytes(b"\xcc" * 8 + p1.tobytes())
    f1s.write_bytes(b"\xdd" * 8 + s1.tobytes())

    payload_spans = [
        (f0, f0_p_off, (l0_rows, payload_bytes), torch.float8_e4m3fn),
        (f1p, 8, (l1_rows, payload_bytes), torch.float8_e4m3fn),
    ]
    scale_spans = [
        (f0, f0_s_off, (l0_rows, scale_bytes), torch.float8_e8m0fnu),
        (f1s, 8, (l1_rows, scale_bytes), torch.float8_e8m0fnu),
    ]

    expected_l0 = np.concatenate([p0[:shard_rows], s0[:shard_rows]], axis=1).tobytes()
    expected_l1_live = np.concatenate([p1[:l1_rows], s1[:l1_rows]], axis=1).tobytes()
    expected_l1 = expected_l1_live + bytes((shard_rows - l1_rows) * row_bytes)
    expected = expected_l0 + expected_l1

    # Read with odd chunk size that forces unaligned leading/trailing partial rows + MT full rows.
    with _PackedEngramShardStream(
        payload_spans, scale_spans, rank=0, shard_rows=shard_rows,
        payload_bytes=payload_bytes, scale_bytes=scale_bytes,
    ) as stream:
        out = bytearray(len(expected))
        mv = memoryview(out)
        pos = 0
        # 80_003 bytes -> >300 rows (exercises MT path) and not divisible by 264 or 8!
        chunk_sz = 80_003
        while pos < len(expected):
            n = stream.readinto(mv[pos:min(pos + chunk_sz, len(expected))])
            assert n > 0
            pos += n
        assert bytes(out) == expected

        # Seek back to unaligned offset in layer 0 and verify layer switch + reread.
        stream.seek(13)
        reread = bytearray(1000)
        got = stream.readinto(reread)
        assert bytes(reread[:got]) == expected[13:13 + got]

    # Truncated file must raise EOFError.
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"\x00" * 100)
    with _PackedEngramShardStream(
        [(trunc, 0, (10, payload_bytes), torch.float8_e4m3fn)],
        [(trunc, 0, (10, scale_bytes), torch.float8_e8m0fnu)],
        rank=0, shard_rows=10, payload_bytes=payload_bytes, scale_bytes=scale_bytes,
    ) as stream:
        with pytest.raises(EOFError, match="truncated Engram checkpoint shard"):
            stream.readinto(bytearray(row_bytes * 2))


def test_pack_native_expert_scale_validation():
    n, half_k = 256, 128
    weight = torch.zeros((n, half_k), dtype=torch.int8)
    # Valid boundary codes 0, 248, and 255 sentinel must succeed.
    scale_valid = torch.zeros((n, half_k // 16), dtype=torch.uint8)
    scale_valid[0, 0] = 248
    scale_valid[0, 1] = 255
    packed_w, packed_s = pack_native_expert(
        weight, scale_valid.view(torch.float8_e8m0fnu), is_w2=False,
    )
    assert packed_w.shape == (n * half_k // 128, 128)
    assert packed_s.shape == (2 * half_k // 32, n)
    # Invalid exponent codes 249..254 must fail loudly.
    scale_bad = torch.zeros((n, half_k // 16), dtype=torch.uint8)
    scale_bad[1, 1] = 249
    with pytest.raises(ValueError, match="scale exponent must be 0..248 or 255"):
        pack_native_expert(weight, scale_bad.view(torch.float8_e8m0fnu), is_w2=False)


def test_direct_slice_session_caches_safetensors_header(tmp_path, monkeypatch):
    import pypto_serving.model.deepseek_v41.weight_loader as wl

    shard = tmp_path / "model-cache.safetensors"
    tensor = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    _write_minimal_safetensors(shard, {"x.weight": tensor})
    store = _V41SafetensorsStore(model_dir=tmp_path, weight_map={"x.weight": shard.name})

    monkeypatch.setattr(wl, "_SAFETENSORS_HEADER_CACHE", {})
    parse_calls = 0
    orig_loads = wl.json.loads

    def _counting_loads(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_loads(*args, **kwargs)

    monkeypatch.setattr(wl.json, "loads", _counting_loads)
    for _ in range(3):
        with store.slice_session() as session:
            loaded = session.load_tensor("x.weight")
            assert torch.equal(loaded, tensor)
    assert parse_calls == 1


def test_direct_slice_session_invalidates_replaced_shard_with_same_mtime_and_size(tmp_path, monkeypatch):
    import os
    import pypto_serving.model.deepseek_v41.weight_loader as wl

    shard = tmp_path / "model-replace.safetensors"
    t1 = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
    t2 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    _write_minimal_safetensors(shard, {"a.weight": t1, "b.weight": t2})
    orig_st = shard.stat()

    store = _V41SafetensorsStore(
        model_dir=tmp_path,
        weight_map={"a.weight": shard.name, "b.weight": shard.name},
    )
    monkeypatch.setattr(wl, "_SAFETENSORS_HEADER_CACHE", {})
    with store.slice_session() as session:
        assert torch.equal(session.load_tensor("a.weight"), t1)
        assert torch.equal(session.load_tensor("b.weight"), t2)

    # Atomically replace the shard with swapped tensor order, identical size and mtime.
    replacement = tmp_path / "model-replace.tmp"
    _write_minimal_safetensors(replacement, {"b.weight": t2, "a.weight": t1})
    os.utime(replacement, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    os.replace(replacement, shard)
    assert shard.stat().st_size == orig_st.st_size
    assert shard.stat().st_mtime_ns == orig_st.st_mtime_ns

    with store.slice_session() as session:
        assert torch.equal(session.load_tensor("a.weight"), t1)
        assert torch.equal(session.load_tensor("b.weight"), t2)


def test_packed_engram_shard_stream_releases_mmap_views_even_if_pool_retains_args(tmp_path):
    from concurrent.futures import Future
    import numpy as np
    from pypto_serving.model.deepseek_v41.engram import _PackedEngramShardStream

    class _RetainingPool:
        """Simulates CPython _WorkItem retaining submit args after future.set_result()."""

        def __init__(self):
            self.retained = []

        def submit(self, fn, *args, **kwargs):
            self.retained.append((fn, args, kwargs))
            fut = Future()
            fut.set_result(fn(*args, **kwargs))
            return fut

        def shutdown(self, wait=True):
            pass

    payload_bytes, scale_bytes = 256, 8
    row_bytes = payload_bytes + scale_bytes
    shard_rows = 300  # >= _MT_MIN_ROWS (256)
    p0 = np.full((shard_rows, payload_bytes), 7, dtype=np.uint8)
    s0 = np.full((shard_rows, scale_bytes), 3, dtype=np.uint8)
    p1 = np.full((shard_rows, payload_bytes), 9, dtype=np.uint8)
    s1 = np.full((shard_rows, scale_bytes), 5, dtype=np.uint8)
    f0 = tmp_path / "layer0.bin"
    f1 = tmp_path / "layer1.bin"
    f0.write_bytes(p0.tobytes() + s0.tobytes())
    f1.write_bytes(p1.tobytes() + s1.tobytes())

    pool = _RetainingPool()
    with _PackedEngramShardStream(
        [(f0, 0, (shard_rows, payload_bytes), torch.float8_e4m3fn),
         (f1, 0, (shard_rows, payload_bytes), torch.float8_e4m3fn)],
        [(f0, p0.nbytes, (shard_rows, scale_bytes), torch.float8_e8m0fnu),
         (f1, p1.nbytes, (shard_rows, scale_bytes), torch.float8_e8m0fnu)],
        rank=0, shard_rows=shard_rows, payload_bytes=payload_bytes, scale_bytes=scale_bytes,
    ) as stream:
        stream._pool = pool
        buf0 = bytearray(shard_rows * row_bytes)
        buf1 = bytearray(shard_rows * row_bytes)
        # Layer 0 pooled read followed immediately by layer 1 switch (closes layer 0 mmap).
        assert stream.readinto(buf0) == len(buf0)
        assert stream.readinto(buf1) == len(buf1)
        assert len(pool.retained) > 0
    assert bytes(buf0) == np.concatenate([p0, s0], axis=1).tobytes()
    assert bytes(buf1) == np.concatenate([p1, s1], axis=1).tobytes()


def test_packed_engram_shard_stream_exception_unwind_preserves_original_error(tmp_path):
    from concurrent.futures import Future
    import numpy as np
    from pypto_serving.model.deepseek_v41.engram import _PackedEngramShardStream

    class _FailingPool:
        def submit(self, fn, *args, **kwargs):
            fut = Future()
            fut.set_exception(RuntimeError("boom"))
            return fut

        def shutdown(self, wait=True):
            pass

    payload_bytes, scale_bytes = 256, 8
    row_bytes = payload_bytes + scale_bytes
    shard_rows = 300
    f0 = tmp_path / "layer0.bin"
    f0.write_bytes(np.zeros((shard_rows, row_bytes), dtype=np.uint8).tobytes())

    stream = _PackedEngramShardStream(
        [(f0, 0, (shard_rows, payload_bytes), torch.float8_e4m3fn)],
        [(f0, shard_rows * payload_bytes, (shard_rows, scale_bytes), torch.float8_e8m0fnu)],
        rank=0, shard_rows=shard_rows, payload_bytes=payload_bytes, scale_bytes=scale_bytes,
    )
    stream._pool = _FailingPool()
    with pytest.raises(RuntimeError, match="boom"):
        with stream:
            stream.readinto(bytearray(shard_rows * row_bytes))
    assert stream.closed
    assert stream._active_mms == ()


def test_direct_routed_loader_bit_exact_and_guards(tmp_path):
    import os
    from pypto_serving.model.deepseek_v41.weight_loader import (
        V41WeightLoader,
        _load_routed_projection,
        _prepare_direct_routed_jobs,
        _run_direct_routed_task,
    )

    ep_size = 4
    experts_per_rank = 2
    n_experts = ep_size * experts_per_rank
    n, half_k = 256, 128  # k = 256 (minimum complete 256x256 FP4 tile)
    shard = tmp_path / "routed.safetensors"
    tensors = {}
    weight_map = {}
    specs = {}
    rng = torch.Generator().manual_seed(123)
    for expert in range(n_experts):
        for proj in ("w1", "w2", "w3"):
            w_name = f"layers.0.ffn.experts.{expert}.{proj}.weight"
            s_name = f"layers.0.ffn.experts.{expert}.{proj}.scale"
            tensors[w_name] = torch.randint(-128, 128, (n, half_k), dtype=torch.int8, generator=rng)
            tensors[s_name] = torch.randint(
                0, 240, (n, half_k // 16), dtype=torch.uint8, generator=rng,
            ).view(torch.float8_e8m0fnu)
            weight_map[w_name] = shard.name
            weight_map[s_name] = shard.name
            specs[w_name] = SimpleNamespace(shape=(n, half_k), dtype="I8", conversion=())
            specs[s_name] = SimpleNamespace(shape=(n, half_k // 16), dtype="F8_E8M0", conversion=())
    _write_minimal_safetensors(shard, tensors)

    def _make_loaders(custom_specs=None, custom_weight_map=None):
        s_map = specs if custom_specs is None else custom_specs
        w_map = weight_map if custom_weight_map is None else custom_weight_map
        result = []
        for rank in range(ep_size):
            ld = object.__new__(V41WeightLoader)
            ld.model_dir = tmp_path
            ld.tp_size = 1
            ld.tp_rank = 0
            ld.ep_size = ep_size
            ld.ep_rank = rank
            ld.native_moe = True
            ld.max_load_bytes = 64 << 20
            ld.text = {"n_routed_experts": n_experts}
            ld.specs = s_map
            ld.store = _V41SafetensorsStore(model_dir=tmp_path, weight_map=w_map)
            result.append((rank, ld))
        return tuple(result)

    ranked_loaders = _make_loaders()
    out_w, out_s, tasks, open_fds, retained = _prepare_direct_routed_jobs(
        ranked_loaders, 0, ep_size, 64 << 20, target_workers=24,
    )
    try:
        assert retained > 0
        for task in tasks:
            _run_direct_routed_task(task)
    finally:
        for fd in open_fds.values():
            os.close(fd)

    # Verify bit-exact parity with fallback _load_routed_projection on every rank & projection.
    for rank, ld in ranked_loaders:
        for proj in ("w1", "w2", "w3"):
            _, _, ref_w, ref_s, _ = _load_routed_projection(ld, 0, rank, ep_size, proj)
            assert torch.equal(out_w[(rank, proj)], ref_w)
            assert torch.equal(
                out_s[(rank, proj)].flatten(0, 1).view(torch.uint8),
                ref_s.view(torch.uint8),
            )

    # 1. Fail-fast aggregate budget check: fits one projection (3x single proj) but fails total retained.
    single_proj_bytes = experts_per_rank * (n * half_k + n * (half_k // 16))
    with pytest.raises(ValueError, match="stacked layer weight budget exceeded"):
        _prepare_direct_routed_jobs(
            ranked_loaders, 0, ep_size, 3 * single_proj_bytes + 1, target_workers=12,
        )

    # 2. Scale spec mismatch check.
    bad_specs = dict(specs)
    bad_specs["layers.0.ffn.experts.0.w1.scale"] = SimpleNamespace(
        shape=(n, half_k // 16 + 1), dtype="F8_E8M0", conversion=(),
    )
    with pytest.raises(ValueError, match="checkpoint shape/dtype mismatch: layers.0.ffn.experts.0.w1.scale"):
        _prepare_direct_routed_jobs(
            _make_loaders(custom_specs=bad_specs), 0, ep_size, 64 << 20, target_workers=12,
        )

    # 3. Missing shard preserves LazySafetensorsStore diagnostic.
    missing_map = dict(weight_map)
    missing_map["layers.0.ffn.experts.0.w1.weight"] = "missing-shard.safetensors"
    with pytest.raises(FileNotFoundError, match="missing-shard.safetensors"):
        _prepare_direct_routed_jobs(
            _make_loaders(custom_weight_map=missing_map), 0, ep_size, 64 << 20, target_workers=12,
        )

    # 4. Non-finite E8M0 scale (255) is rejected during direct pread task.
    nonfinite_shard = tmp_path / "routed-nonfinite.safetensors"
    bad_tensors = dict(tensors)
    bad_scale = tensors["layers.0.ffn.experts.0.w1.scale"].view(torch.uint8).clone()
    bad_scale[0, 0] = 255
    bad_tensors["layers.0.ffn.experts.0.w1.scale"] = bad_scale.view(torch.float8_e8m0fnu)
    _write_minimal_safetensors(nonfinite_shard, bad_tensors)
    nf_map = {k: nonfinite_shard.name for k in weight_map}
    _, _, nf_tasks, nf_fds, _ = _prepare_direct_routed_jobs(
        _make_loaders(custom_weight_map=nf_map), 0, ep_size, 64 << 20, target_workers=12,
    )
    try:
        with pytest.raises(ValueError, match="non-finite E8M0 scale: layers.0.ffn.experts.0.w1.scale"):
            for task in nf_tasks:
                _run_direct_routed_task(task)
    finally:
        for fd in nf_fds.values():
            os.close(fd)
