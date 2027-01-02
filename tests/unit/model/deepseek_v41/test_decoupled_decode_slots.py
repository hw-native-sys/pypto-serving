# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for decoupling Decode resident state slots from per-step decode_batch."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.types import DecodeBatch, KVCacheGroupSpec, KVCacheSpec, RuntimeConfig
from pypto_serving.model.deepseek_v41 import npu_runner, precompile, serving_config
from pypto_serving.model.deepseek_v41.dspark_resources import (
    DSparkResourceLayout,
    allocate_dspark_host_resources,
)
from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources
from pypto_serving.model.deepseek_v41.task_args import RequestLedger
from pypto_serving.model.deepseek_v41.topology import SegmentTopology
from pypto_serving.model.serving_config import ServingOptions
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig


def _make_grouped_scheduler(
    *, num_partitions: int = 2, request_slots: int = 4, decode_batch: int = 2,
    policy: str = "fifo", async_scheduling: bool = False, spec_tokens: int = 0,
) -> Scheduler:
    spec = KVCacheSpec(block_size=128, page_size_bytes=1024)
    groups = (
        KVCacheGroupSpec(
            "window", (0,), spec, 3, num_blocks=request_slots * 3, sliding_window=256,
            num_partitions=num_partitions, max_requests_per_partition=request_slots,
        ),
        KVCacheGroupSpec(
            "c2a", (0,), spec, 8, num_blocks=64,
            num_partitions=num_partitions, max_requests_per_partition=request_slots,
        ),
    )
    kv = KvCacheManager(block_size=128, num_blocks=request_slots * 3, enable_prefix_cache=True)
    kv.init_groups(groups, max_batch_size=request_slots * num_partitions)
    cfg = SchedulerConfig(
        max_num_running_reqs=request_slots * num_partitions, max_num_scheduled_tokens=4096,
        max_num_scheduled_tokens_per_partition=2048, max_decode_requests_per_partition=decode_batch,
        decode_scheduling_policy=policy, max_seq_len=1024, enable_prefix_cache=True,
        requires_homogeneous_prefill_decode=True, async_scheduling=async_scheduling,
        num_speculative_tokens=spec_tokens,
        speculative_prefix_cache_replay_tokens=256 if spec_tokens else 0,
    )
    return Scheduler(cfg, kv)


def _add_running_decode(
    sched: Scheduler, req_id: str, partition: int, *, max_new_tokens: int = 16,
) -> Request:
    req = Request(req_id, [1] * 64, max_new_tokens=max_new_tokens)
    req.status, req.cache_partition, req.num_computed_tokens, req.output_token_ids = (
        RequestStatus.RUNNING, partition, 64, [2],
    )
    blocks = sched.kv_cache_manager.ensure_group_blocks(req_id, 65, partition=partition)
    req.allocated_group_block_ids = {k: [int(b) for b in v] for k, v in blocks.items()}
    sched.requests[req_id] = req
    sched.running.append(req)
    return req


def test_scheduler_decode_batch_policies_and_tail_held_bubble_fill():
    sched = _make_grouped_scheduler(num_partitions=2, request_slots=4, decode_batch=2, policy="fifo")
    r0 = _add_running_decode(sched, "p0-a", 0)
    _add_running_decode(sched, "p0-b", 0)
    r2 = _add_running_decode(sched, "p0-c", 0)
    _add_running_decode(sched, "p1-a", 1)
    for _ in range(2):
        ids = [s.request.request_id for s in sched.schedule().scheduled_requests]
        assert ids == ["p0-a", "p0-b", "p1-a"] and r2 in sched.running
    r0.status = RequestStatus.FINISHED_EOS
    sched.running.remove(r0)
    sched.kv_cache_manager.release_request(r0.request_id)
    assert [s.request.request_id for s in sched.schedule().scheduled_requests] == ["p0-b", "p0-c", "p1-a"]

    rr = _make_grouped_scheduler(num_partitions=1, request_slots=4, decode_batch=2, policy="round_robin")
    for name in ("p0-a", "p0-b", "p0-c"):
        _add_running_decode(rr, name, 0)
    assert [s.request.request_id for s in rr.schedule().scheduled_requests] == ["p0-a", "p0-b"]
    assert [s.request.request_id for s in rr.schedule().scheduled_requests] == ["p0-c", "p0-a"]

    af = _make_grouped_scheduler(
        num_partitions=1, request_slots=4, decode_batch=2,
        policy="fifo", async_scheduling=True, spec_tokens=5,
    )
    a0 = _add_running_decode(af, "p0-a", 0, max_new_tokens=2)
    _add_running_decode(af, "p0-b", 0)
    _add_running_decode(af, "p0-c", 0)
    out1 = af.schedule()
    assert [s.request.request_id for s in out1.scheduled_requests] == ["p0-a", "p0-b"]
    af.advance_after_schedule(out1)
    assert af._is_tail_held(a0)
    assert [s.request.request_id for s in af.schedule().scheduled_requests] == ["p0-b", "p0-c"]


def test_dspark_direct_resident_state_slots_and_validation():
    dp, decode_batch, request_slots = 4, 2, 6
    layout = DSparkResourceLayout(
        dp_size=dp, max_seq_len=1024, vocab_size=256, draft_tokens=5,
        max_batch_per_dp=decode_batch, max_state_slots=request_slots,
    )
    assert layout.state_slots == request_slots
    assert layout.state_shapes["slot_ids"] == (dp, decode_batch)
    assert layout.state_shapes["state_tokens"] == (dp, request_slots, 6)
    host = allocate_dspark_host_resources(layout, pipeline_slots=2)
    assert tuple(host.decode_slot(0).init_slot_mask.shape) == (dp, request_slots)

    ledger = RequestLedger(
        max_requests=request_slots, max_seq_len=1024, partitions=dp, sliding_groups=("window",),
    )
    res = object.__new__(V41ResidentResources)
    res.dspark_host_resources = host
    res.dspark_programs, res.dspark_param_names = {"decode": object()}, {"decode": ()}
    res.dspark_buffers = res.engram_host = None
    res.ledger = ledger
    fg = SimpleNamespace(window="window", c2a="c2a", c1a="c1a")
    res.cache = SimpleNamespace(
        plan=SimpleNamespace(request_slots=request_slots, family_groups=fg),
        reset_request=lambda owner: None,
    )
    res._dspark_table_stage_cache, res._step, res._group_counts, res._output_rows = {}, None, None, None

    for i in range(4):
        rid = f"req-{i}"
        owner = ledger.reserve_import(rid, 0, 128)
        assert owner is not None and owner.slot == i
        ledger.commit_import(
            rid, 128, {"window": (i * 3,), "c2a": (10 + i,), "c1a": (20 + i,)}, prefix_hit=0,
        )
        res.initialize_dspark_prefill(ledger, (rid,), (42 + i,))
        assert int(host.state.tokens[0, i, 0]) == 42 + i

    batch = DecodeBatch(
        request_ids=["req-2", "req-3"], hidden_states=None,
        token_ids=torch.tensor([44, 45], dtype=torch.int32),
        seq_lens=torch.tensor([129, 129], dtype=torch.int32),
        cache_partitions=[0, 0],
        block_ids_by_group=[
            {"window": [6], "c2a": [12], "c1a": [22]},
            {"window": [9], "c2a": [13], "c1a": [23]},
        ],
    )
    assert res._stage_dspark_decode(host, batch, buffer_slot=0, async_mode=True) == ((0, 0), (0, 1))
    sb = host.decode_slot(0)
    assert sb.slot_ids[0, :2].tolist() == [2, 3]
    assert [sb.workspace["state_block_table"][0, r, 0].item() for r in (0, 1)] == [2, 3]
    assert sb.cache_tables["draft"][0, 0, 0].tolist() == [6, 7, 8]
    assert sb.cache_tables["draft"][0, 0, 1].tolist() == [9, 10, 11]

    rt = RuntimeConfig(max_decode_requests_per_partition=8, decode_scheduling_policy="fifo")
    assert rt.decode_scheduling_policy == "fifo"
    with pytest.raises(ValueError, match="max_decode_requests_per_partition"):
        RuntimeConfig(max_decode_requests_per_partition=0)
    with pytest.raises(ValueError, match="decode_scheduling_policy"):
        RuntimeConfig(decode_scheduling_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_state_slots"):
        DSparkResourceLayout(
            dp_size=8, max_seq_len=1024, vocab_size=256, max_batch_per_dp=8, max_state_slots=4,
        )


def _write_fake_v41_lib(tmp_path, *, dynamic_decode_batch: bool = True, dynamic_state_slots: bool = False):
    model_dir = tmp_path / "models" / "deepseek_v4_1_flash"
    model_dir.mkdir(parents=True)
    cfg = (
        "BLOCK_SIZE = 128\nC2A_STORAGE_ROWS = 64\nC1A_STORAGE_ROWS = 128\n"
        "COMPRESSED_POOL_UNIT_ROWS = 64\nMAX_SLIDING_WINDOW_PAGES = 18\nC2A_WINDOW = 2048\n"
        "C2A_COMPRESS_RATIO = 8\nC1A_COMPRESS_RATIO = 64\nDECODE_BATCH = 16\nDECODE_SEQ = 4\n"
        "DSPARK_SPEC_TOKENS = DECODE_SEQ - 1\nDSPARK_SUPPORTED_K = (3, 5)\n"
        + ("def _apply_runtime_decode_batch():\n    pass\n" if dynamic_decode_batch else "")
    )
    (model_dir / "config.py").write_text(cfg, encoding="utf-8")
    (model_dir / "decode_fwd.py").write_text("", encoding="utf-8")
    (model_dir / "decode_fwd_dspark.py").write_text(
        "from .decode_metadata import STATE_SLOTS_DYN\n" if dynamic_state_slots else "X = 1\n",
        encoding="utf-8",
    )
    return tmp_path


def test_topology_guard_serving_config_and_precompile_width(monkeypatch, tmp_path):
    old_lib = _write_fake_v41_lib(tmp_path / "old", dynamic_decode_batch=True, dynamic_state_slots=False)
    sel = npu_runner.selected_decode_topology
    assert sel(old_lib, dp_size=8, lm_head_tp=1, request_slots=5, decode_batch=5).decode_batch == 5
    assert sel(old_lib, dp_size=8, lm_head_tp=1, request_slots=4).decode_batch == 16
    with pytest.raises(npu_runner.MissingCompositeInterface, match="STATE_SLOTS_DYN"):
        sel(old_lib, dp_size=8, lm_head_tp=1, request_slots=16, decode_batch=5)
    new_lib = _write_fake_v41_lib(tmp_path / "new", dynamic_decode_batch=True, dynamic_state_slots=True)
    assert sel(new_lib, dp_size=8, lm_head_tp=1, request_slots=16, decode_batch=5).decode_batch == 5
    assert npu_runner.supports_dynamic_state_slots(new_lib) is True
    assert npu_runner.supports_dynamic_state_slots(old_lib) is False
    monkeypatch.setenv("PYPTO_LIB_ROOT", str(new_lib))
    assert npu_runner.supports_dynamic_state_slots() is True

    model = tmp_path / "ckpt"
    model.mkdir()
    ckpt_raw = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 1, "head_dim": 8, "max_position_embeddings": 2048, "hc_mult": 1,
            "rms_norm_eps": 1e-6, "compress_ratios": [0],
            "kv_source_layer_ids": [], "index_source_layer_ids": [],
        },
    }
    (model / "config.json").write_text(json.dumps(ckpt_raw), encoding="utf-8")
    group = KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16), 8, num_partitions=8)
    calls = []

    def fake_load(*_a, **kw):
        calls.append(kw)
        db = kw.get("decode_batch") or kw["request_slots"]
        return SimpleNamespace(
            cache_groups=(group,),
            segment_topology=SegmentTopology.for_decode(dp=8, lm_head_tp=1, max_requests=db),
            require=lambda _p: None,
        )

    monkeypatch.setattr(npu_runner, "load_composite_bindings", fake_load)
    monkeypatch.setattr(npu_runner, "supports_dynamic_state_slots", lambda *_a, **_kw: True)
    common = dict(
        model_dir=str(model), checkpoint=ckpt_raw, platform="a5", devices=tuple(range(8)),
        dp_size=8, tp_size=1, ep_size=8, data_parallel_routing="least_pending_tokens", lm_head_tp=1,
        pd_role="decode", enable_chunked_prefill=True, long_prefill_token_threshold=4096,
        enable_prefix_caching=True, eplb=None,
    )
    for max_batch, expected_cap, expected_policy in ((5, 5, "fifo"), (64, None, "round_robin")):
        rt = RuntimeConfig(
            page_size=128, max_batch_size=max_batch, max_seq_len=1024, max_num_batched_tokens=4096,
        )
        cfg = serving_config.configure(ServingOptions(runtime=rt, **common))
        assert calls[-1]["request_slots"] == 64 and calls[-1]["decode_batch"] == max_batch
        assert cfg.runtime.max_batch_size == 64 * 8
        assert cfg.runtime.max_decode_requests_per_partition == expected_cap
        assert cfg.runtime.decode_scheduling_policy == expected_policy
    # Non-decode roles keep request_slots == --max-num-seqs without auto-expansion.
    prefill_rt = RuntimeConfig(
        page_size=128, max_batch_size=16, max_seq_len=1024, max_num_batched_tokens=4096,
    )
    prefill_cfg = serving_config.configure(ServingOptions(runtime=prefill_rt, **{**common, "pd_role": "prefill"}))
    assert calls[-1]["request_slots"] == 16 and "decode_batch" not in calls[-1]
    assert prefill_cfg.runtime.max_batch_size == 16 * 8 and prefill_cfg.runtime.decode_scheduling_policy == "round_robin"

    fixed_lib = _write_fake_v41_lib(tmp_path / "fixed", dynamic_decode_batch=False, dynamic_state_slots=False)
    captured = {}
    orig_for_prefill = precompile.SegmentTopology.for_prefill

    def fake_load_segments(_r, dt):
        captured["decode_batch"] = dt.decode_batch
        raise RuntimeError("stop")

    def spy_for_prefill(*a, **kw):
        captured["prefill_max_requests"] = kw.get("max_requests")
        return orig_for_prefill(*a, **kw)

    monkeypatch.setattr(precompile, "load_segment_modules", fake_load_segments)
    monkeypatch.setattr(precompile.SegmentTopology, "for_prefill", staticmethod(spy_for_prefill))
    monkeypatch.setattr(precompile, "KernelCompiler", lambda **_kw: SimpleNamespace())
    with pytest.raises(RuntimeError, match="stop"):
        precompile._precompile(
            platform="a5", dp=8, max_num_batched_tokens=4096, max_num_seqs=2, num_speculative_tokens=3,
            chip_runtime="host_build_graph", lm_head_tp=1, lib_root=fixed_lib, skip_if_uncacheable=False,
        )
    assert captured == {"decode_batch": 16, "prefill_max_requests": 16}
