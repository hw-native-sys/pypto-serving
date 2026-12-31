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

from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.types import (
    DecodeBatch,
    KVCacheGroupSpec,
    KVCacheSpec,
    RuntimeConfig,
)
from pypto_serving.model.deepseek_v41.dspark_resources import (
    DSparkResourceLayout,
    allocate_dspark_host_resources,
)
from pypto_serving.model.deepseek_v41.resident_resources import V41ResidentResources
from pypto_serving.model.deepseek_v41.task_args import RequestLedger
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.sched.scheduler import Request, RequestStatus, Scheduler, SchedulerConfig


def _make_grouped_scheduler(
    *,
    num_partitions: int = 2,
    request_slots: int = 4,
    decode_batch: int = 2,
    decode_scheduling_policy: str = "fifo",
    async_scheduling: bool = False,
    num_speculative_tokens: int = 0,
) -> Scheduler:
    groups = (
        KVCacheGroupSpec(
            name="window",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_blocks=request_slots * 3,
            max_blocks_per_seq=3,
            sliding_window=256,
            num_partitions=num_partitions,
            max_requests_per_partition=request_slots,
        ),
        KVCacheGroupSpec(
            name="c2a",
            layer_indices=(0,),
            spec=KVCacheSpec(block_size=128, page_size_bytes=1024),
            num_blocks=64,
            max_blocks_per_seq=8,
            num_partitions=num_partitions,
            max_requests_per_partition=request_slots,
        ),
    )
    kv = KvCacheManager(
        block_size=128,
        num_blocks=request_slots * 3,
        enable_prefix_cache=True,
    )
    kv.init_groups(groups, max_batch_size=request_slots * num_partitions)
    cfg = SchedulerConfig(
        max_num_running_reqs=request_slots * num_partitions,
        max_num_scheduled_tokens=4096,
        max_num_scheduled_tokens_per_partition=2048,
        max_decode_requests_per_partition=decode_batch,
        decode_scheduling_policy=decode_scheduling_policy,
        max_seq_len=1024,
        enable_prefix_cache=True,
        requires_homogeneous_prefill_decode=True,
        async_scheduling=async_scheduling,
        num_speculative_tokens=num_speculative_tokens,
        speculative_prefix_cache_replay_tokens=256 if num_speculative_tokens else 0,
    )
    return Scheduler(cfg, kv)


def _add_running_decode_request(sched: Scheduler, req_id: str, partition: int) -> Request:
    req = Request(
        request_id=req_id,
        prompt_token_ids=[1] * 64,
        max_new_tokens=16,
    )
    req.status = RequestStatus.RUNNING
    req.cache_partition = partition
    req.num_computed_tokens = 64
    req.output_token_ids = [2]
    blocks_by_group = sched.kv_cache_manager.ensure_group_blocks(req_id, 65, partition=partition)
    req.allocated_group_block_ids = {
        name: [int(b) for b in blocks] for name, blocks in blocks_by_group.items()
    }
    sched.requests[req_id] = req
    sched.running.append(req)
    return req


def test_scheduler_caps_active_decode_fifo_without_time_slicing():
    """Only the oldest decode_batch runnable requests per partition run; staged requests promote on EOS."""
    sched = _make_grouped_scheduler(
        num_partitions=2, request_slots=4, decode_batch=2, decode_scheduling_policy="fifo",
    )
    r0 = _add_running_decode_request(sched, "p0-a", partition=0)
    r1 = _add_running_decode_request(sched, "p0-b", partition=0)
    r2 = _add_running_decode_request(sched, "p0-c", partition=0)
    r3 = _add_running_decode_request(sched, "p1-a", partition=1)

    for _ in range(2):
        out = sched.schedule()
        ids = [sr.request.request_id for sr in out.scheduled_requests]
        assert ids == ["p0-a", "p0-b", "p1-a"]
        assert len(sched.running) == 4
        assert r2 in sched.running

    r0.status = RequestStatus.FINISHED_EOS
    sched.running.remove(r0)
    sched.kv_cache_manager.release_request(r0.request_id)

    out2 = sched.schedule()
    ids2 = [sr.request.request_id for sr in out2.scheduled_requests]
    assert ids2 == ["p0-b", "p0-c", "p1-a"]
    assert r1 in sched.running and r3 in sched.running


def test_scheduler_round_robin_policy_rotates_dispatched_decode_requests():
    """Default round_robin policy continues rotating dispatched requests across resident slots."""
    sched = _make_grouped_scheduler(
        num_partitions=1, request_slots=4, decode_batch=2, decode_scheduling_policy="round_robin",
    )
    _add_running_decode_request(sched, "p0-a", partition=0)
    _add_running_decode_request(sched, "p0-b", partition=0)
    _add_running_decode_request(sched, "p0-c", partition=0)

    out1 = sched.schedule()
    assert [sr.request.request_id for sr in out1.scheduled_requests] == ["p0-a", "p0-b"]
    out2 = sched.schedule()
    assert [sr.request.request_id for sr in out2.scheduled_requests] == ["p0-c", "p0-a"]


def test_scheduler_fills_tail_held_bubble_directly_with_resident_state_slots():
    """With direct resident state slots, a staged request can immediately fill a tail-held step bubble."""
    sched = _make_grouped_scheduler(
        num_partitions=1,
        request_slots=4,
        decode_batch=2,
        decode_scheduling_policy="fifo",
        async_scheduling=True,
        num_speculative_tokens=5,
    )
    r0 = _add_running_decode_request(sched, "p0-a", partition=0)
    r0.max_new_tokens = 2
    _r1 = _add_running_decode_request(sched, "p0-b", partition=0)
    _r2 = _add_running_decode_request(sched, "p0-c", partition=0)

    out1 = sched.schedule()
    assert [sr.request.request_id for sr in out1.scheduled_requests] == ["p0-a", "p0-b"]
    sched.advance_after_schedule(out1)
    assert sched._is_tail_held(r0)

    # p0-a is tail-held in flight, so p0-c can immediately use the freed step slot using its own owner.slot.
    out2 = sched.schedule()
    assert [sr.request.request_id for sr in out2.scheduled_requests] == ["p0-b", "p0-c"]


def test_dspark_direct_resident_state_slots_exceed_decode_batch():
    """Resident owner.slot in [0, request_slots) directly indexes state_tokens/state_meta/init_slot_mask."""
    dp = 4
    decode_batch = 2
    request_slots = 6
    layout = DSparkResourceLayout(
        dp_size=dp,
        max_seq_len=1024,
        vocab_size=256,
        draft_tokens=5,
        max_batch_per_dp=decode_batch,
        max_state_slots=request_slots,
    )
    assert layout.state_slots == request_slots
    assert layout.state_shapes["slot_ids"] == (dp, decode_batch)
    assert layout.state_shapes["state_tokens"] == (dp, request_slots, 6)
    assert layout.state_shapes["state_meta"] == (dp, request_slots, layout.state_meta_width)

    host = allocate_dspark_host_resources(layout, pipeline_slots=2)
    assert tuple(host.decode_slot(0).init_slot_mask.shape) == (dp, request_slots)
    assert tuple(host.decode_slot(0).init_state_tokens.shape) == (dp, request_slots, 6)
    assert tuple(host.decode_slot(0).init_state_meta.shape) == (dp, request_slots, layout.state_meta_width)

    ledger = RequestLedger(
        max_requests=request_slots,
        max_seq_len=1024,
        partitions=dp,
        sliding_groups=("window",),
    )
    res = object.__new__(V41ResidentResources)
    res.dspark_host_resources = host
    res.dspark_programs = {"decode": object()}
    res.dspark_param_names = {"decode": ()}
    res.dspark_buffers = None
    res.engram_host = None
    res.ledger = ledger
    res.cache = SimpleNamespace(
        plan=SimpleNamespace(
            request_slots=request_slots,
            family_groups=SimpleNamespace(window="window", c2a="c2a", c1a="c1a"),
        ),
        reset_request=lambda owner: None,
    )
    res._dspark_table_stage_cache = {}
    res._step = None
    res._group_counts = None
    res._output_rows = None

    # Reserve, commit, and initialize 4 requests on partition 0 (owner slots 0..3, exceeding decode_batch=2).
    for i in range(4):
        rid = f"req-{i}"
        owner = ledger.reserve_import(rid, 0, 128)
        assert owner is not None
        assert owner.slot == i
        ledger.commit_import(
            rid,
            128,
            {"window": (i * 3,), "c2a": (10 + i,), "c1a": (20 + i,)},
            prefix_hit=0,
        )
        res.initialize_dspark_prefill(ledger, (rid,), (42 + i,))
        assert int(host.state.tokens[0, i, 0]) == 42 + i

    # Stage req-2 and req-3 (owner.slot 2 and 3 >= decode_batch=2) directly with zero indirection!
    batch = DecodeBatch(
        request_ids=["req-2", "req-3"],
        hidden_states=None,
        token_ids=torch.tensor([44, 45], dtype=torch.int32),
        seq_lens=torch.tensor([129, 129], dtype=torch.int32),
        cache_partitions=[0, 0],
        block_ids_by_group=[
            {"window": [6], "c2a": [12], "c1a": [22]},
            {"window": [9], "c2a": [13], "c1a": [23]},
        ],
    )
    ranks, rows = res._stage_dspark_decode(host, batch, buffer_slot=0, async_mode=True)
    assert ranks == (0, 0)
    assert rows == (0, 1)

    slot_buf = host.decode_slot(0)
    assert slot_buf.slot_ids[0, :2].tolist() == [2, 3]
    assert slot_buf.workspace["state_block_table"][0, 0, 0].item() == 2
    assert slot_buf.workspace["state_block_table"][0, 1, 0].item() == 3
    assert slot_buf.cache_tables["draft"][0, 0, 0].tolist() == [6, 7, 8]
    assert slot_buf.cache_tables["draft"][0, 0, 1].tolist() == [9, 10, 11]


def test_runtime_config_and_layout_validation():
    cfg = RuntimeConfig(max_decode_requests_per_partition=8, decode_scheduling_policy="fifo")
    assert cfg.max_decode_requests_per_partition == 8
    assert cfg.decode_scheduling_policy == "fifo"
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
    cfg_lines = [
        "BLOCK_SIZE = 128",
        "C2A_STORAGE_ROWS = 64",
        "C1A_STORAGE_ROWS = 128",
        "COMPRESSED_POOL_UNIT_ROWS = 64",
        "MAX_SLIDING_WINDOW_PAGES = 18",
        "C2A_WINDOW = 2048",
        "C2A_COMPRESS_RATIO = 8",
        "C1A_COMPRESS_RATIO = 64",
        "DECODE_BATCH = 16",
        "DECODE_SEQ = 4",
        "DSPARK_SPEC_TOKENS = DECODE_SEQ - 1",
        "DSPARK_SUPPORTED_K = (3, 5)",
    ]
    if dynamic_decode_batch:
        cfg_lines.append("def _apply_runtime_decode_batch():\n    pass\n")
    (model_dir / "config.py").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
    if dynamic_state_slots:
        (model_dir / "decode_fwd_dspark.py").write_text(
            "from .decode_metadata import STATE_SLOTS_DYN\n", encoding="utf-8",
        )
    else:
        (model_dir / "decode_fwd_dspark.py").write_text("X = 1\n", encoding="utf-8")
    return tmp_path


def test_selected_decode_topology_guards_dynamic_state_slots(tmp_path):
    from pypto_serving.model.deepseek_v41.npu_runner import (
        MissingCompositeInterface,
        selected_decode_topology,
    )

    old_lib = _write_fake_v41_lib(tmp_path / "old", dynamic_decode_batch=True, dynamic_state_slots=False)
    # request_slots <= decode_batch remains allowed on older pypto-lib without STATE_SLOTS_DYN.
    topo_eq = selected_decode_topology(old_lib, dp_size=8, lm_head_tp=1, request_slots=5, decode_batch=5)
    assert topo_eq.decode_batch == 5
    topo_small = selected_decode_topology(old_lib, dp_size=8, lm_head_tp=1, request_slots=4)
    assert topo_small.decode_batch == 16

    # request_slots > decode_batch must fail fast before weight loading when STATE_SLOTS_DYN is absent.
    with pytest.raises(MissingCompositeInterface, match="STATE_SLOTS_DYN"):
        selected_decode_topology(old_lib, dp_size=8, lm_head_tp=1, request_slots=16, decode_batch=5)

    # With STATE_SLOTS_DYN present (pypto-lib#2431), decoupled request_slots > decode_batch succeeds.
    new_lib = _write_fake_v41_lib(tmp_path / "new", dynamic_decode_batch=True, dynamic_state_slots=True)
    topo_decoupled = selected_decode_topology(
        new_lib, dp_size=8, lm_head_tp=1, request_slots=16, decode_batch=5,
    )
    assert topo_decoupled.decode_batch == 5


def test_serving_config_preserves_explicit_equal_decode_batch(monkeypatch, tmp_path):
    import json
    from pypto_serving.model.deepseek_v41 import npu_runner, serving_config
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology
    from pypto_serving.model.serving_config import ServingOptions

    model = tmp_path / "ckpt"
    model.mkdir()
    ckpt_raw = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": 32, "hidden_size": 8,
            "num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 8,
            "max_position_embeddings": 2048, "hc_mult": 1, "rms_norm_eps": 1e-6,
            "compress_ratios": [0], "kv_source_layer_ids": [], "index_source_layer_ids": [],
        },
    }
    (model / "config.json").write_text(json.dumps(ckpt_raw), encoding="utf-8")
    group = KVCacheGroupSpec("window", (0,), KVCacheSpec(128, 16), 8, num_partitions=8)
    calls = []

    def fake_load(*args, **kwargs):
        calls.append(kwargs)
        db = kwargs.get("decode_batch") or kwargs["request_slots"]
        return SimpleNamespace(
            cache_groups=(group,),
            segment_topology=SegmentTopology.for_decode(dp=8, lm_head_tp=1, max_requests=db),
            require=lambda _placement: None,
        )

    monkeypatch.setattr(npu_runner, "load_composite_bindings", fake_load)
    monkeypatch.setenv("PYPTO_V41_DECODE_BATCH", "5")
    monkeypatch.setenv("PYPTO_V41_ALLOW_SMALL_DECODE_BATCH", "1")
    common_opts = dict(
        model_dir=str(model),
        checkpoint=ckpt_raw,
        platform="a5",
        devices=tuple(range(8)),
        dp_size=8,
        tp_size=1,
        ep_size=8,
        data_parallel_routing="least_pending_tokens",
        lm_head_tp=1,
        pd_role="decode",
        enable_chunked_prefill=True,
        long_prefill_token_threshold=4096,
        enable_prefix_caching=True,
        eplb=None,
    )
    opts = ServingOptions(
        runtime=RuntimeConfig(
            page_size=128, max_batch_size=5, max_seq_len=1024, max_num_batched_tokens=4096,
        ),
        **common_opts,
    )
    cfg = serving_config.configure(opts)
    assert calls[-1]["decode_batch"] == 5
    assert cfg.runtime.max_decode_requests_per_partition == 5
    assert cfg.runtime.decode_scheduling_policy == "round_robin"

    opts_decoupled = ServingOptions(
        runtime=RuntimeConfig(
            page_size=128, max_batch_size=16, max_seq_len=1024, max_num_batched_tokens=4096,
        ),
        **common_opts,
    )
    cfg_decoupled = serving_config.configure(opts_decoupled)
    assert cfg_decoupled.runtime.max_decode_requests_per_partition == 5
    assert cfg_decoupled.runtime.decode_scheduling_policy == "fifo"


def test_precompile_uses_resolved_decode_topology_for_prefill_width(monkeypatch, tmp_path):
    from pypto_serving.model.deepseek_v41 import precompile

    fixed_lib = _write_fake_v41_lib(tmp_path / "fixed", dynamic_decode_batch=False, dynamic_state_slots=False)
    monkeypatch.setenv("PYPTO_V41_ALLOW_SMALL_DECODE_BATCH", "1")
    captured = {}

    def fake_load_segments(_root, decode_topology):
        captured["decode_batch"] = decode_topology.decode_batch
        raise RuntimeError("stop-after-topology")

    orig_for_prefill = precompile.SegmentTopology.for_prefill

    def spy_for_prefill(*args, **kwargs):
        captured["prefill_max_requests"] = kwargs.get("max_requests")
        return orig_for_prefill(*args, **kwargs)

    monkeypatch.setattr(precompile, "load_segment_modules", fake_load_segments)
    monkeypatch.setattr(precompile.SegmentTopology, "for_prefill", staticmethod(spy_for_prefill))
    monkeypatch.setattr(precompile, "KernelCompiler", lambda **_kw: SimpleNamespace())

    with pytest.raises(RuntimeError, match="stop-after-topology"):
        precompile._precompile(
            platform="a5",
            dp=8,
            max_num_batched_tokens=4096,
            max_num_seqs=2,
            num_speculative_tokens=3,
            chip_runtime="host_build_graph",
            lm_head_tp=1,
            lib_root=fixed_lib,
            skip_if_uncacheable=False,
        )
    assert captured["decode_batch"] == 16
    assert captured["prefill_max_requests"] == 16
    floored = DSparkResourceLayout(
        dp_size=4, max_seq_len=1024, vocab_size=256, max_batch_per_dp=16, max_state_slots=max(2, 16),
    )
    assert floored.state_slots == 16
    assert floored.max_batch_per_dp == 16
