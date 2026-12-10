# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Main host-side functional guard for the DSpark serving adaptation."""

import ast
import math
import ctypes
from collections import Counter
from dataclasses import make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from pypto_serving.config.types import DecodeBatch, EplbConfig, PrefillBatch, RuntimeConfig
from pypto_serving.model.common.compiler.l3_callable import align_positional_args
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin
from pypto_serving.model.deepseek_dspark import task_args as task_args_module
from pypto_serving.model.deepseek_dspark import npu_executor as executor_module
from pypto_serving.model.deepseek_dspark import npu_runner as runner_module
from pypto_serving.model.deepseek_dspark.npu_executor import DeepSeekV4DSparkPyptoExecutor
from pypto_serving.model.deepseek_dspark.npu_runner import (
    DSPARK_CACHE_GROUP_NAMES,
    DSparkCacheLayout,
    DSparkCompiledKernels,
    DSparkDrafterRequestRow,
    DSparkModelRunner,
    DSparkRopeTables,
    DSparkCacheMetadataBuilder,
    build_dspark_cache_group_specs,
)


@pytest.mark.parametrize("tp_size", [1, 4])
@pytest.mark.parametrize("prefill_tokens", [128, 8192])
@pytest.mark.parametrize("max_seq_len,budget", [(310000, 8530341888), (262144, 8457752576)],
                         ids=["reported-310k", "daily-ci-256k"])
def test_cache_budget_treats_max_num_seqs_as_an_upper_limit(tp_size, prefill_tokens, max_seq_len, budget):
    from pypto_serving.config.types import RuntimeConfig
    from pypto_serving.model.deepseek_dspark.cache_capacity import cache_pool_bytes, plan_cache_pages
    from pypto_serving.serving.memory.kv_cache import KvCacheManager

    runtime = RuntimeConfig(max_batch_size=256, max_seq_len=max_seq_len)
    partitions = 16 // tp_size
    groups = build_dspark_cache_group_specs(43, (0, 0) + (4,) * 21 + (128,) * 20,
        max_seq_len=runtime.max_seq_len, max_prefill_tokens=prefill_tokens, partitions=partitions)
    counts = plan_cache_pages(groups, budget, active_requests=runtime.max_batch_size // partitions,
                             step_tokens=prefill_tokens, filler_pages=64)
    assert cache_pool_bytes(groups, counts, filler_pages=64) <= budget
    rolling = [g for g in groups if g.sliding_window is not None]
    per_request = {g.name: g.max_blocks_per_seq
        + (prefill_tokens + g.spec.token_capacity - 1
           + (g.spec.token_capacity - 1 if g.is_checkpoint_state else 0)) // g.spec.token_capacity
        + g.sliding_window // g.spec.token_capacity for g in rolling}
    resident = counts["ori"] // per_request["ori"]
    assert 1 <= resident <= runtime.max_batch_size // partitions
    assert all(counts[g.name] == resident * per_request[g.name] for g in rolling)
    assert all(counts[g.name] >= g.max_blocks_per_seq for g in groups)
    if prefill_tokens == 8192:
        assert resident == 1
    # The physical page counts, not the configured scheduling ceiling, remain
    # authoritative for the ordinary and PD cache allocation paths.
    manager = KvCacheManager()
    manager.initialize(replace(runtime, kv_cache_groups=groups), num_blocks=counts["ori"],
                       group_num_blocks=counts)
    assert {g.name: manager.group_num_blocks(g.name) for g in groups} == counts
    blocks = manager.ensure_group_blocks("maximum-context", runtime.max_seq_len, partition=0)
    assert {name: len(ids) for name, ids in blocks.items()} == {g.name: g.max_blocks_per_seq for g in groups}
    manager.release_all_group_requests("maximum-context")
    for request in ("short-1", "short-2"):
        manager.ensure_group_blocks(request, 512, partition=0)
    assert manager.group_request_partition("short-1") == manager.group_request_partition("short-2") == 0
    for request in ("short-1", "short-2"):
        manager.release_all_group_requests(request)
    assert runtime.max_batch_size == 256 and runtime.max_seq_len == max_seq_len


@pytest.mark.parametrize("resident", [1, 2, 4])
def test_cache_budget_preserves_async_checkpoint_minimum(resident):
    from pypto_serving.model.deepseek_dspark.cache_capacity import cache_pool_bytes, plan_cache_pages

    groups = build_dspark_cache_group_specs(43, (0, 0) + (4,) * 21 + (128,) * 20,
        max_seq_len=310000, max_prefill_tokens=8192, partitions=4)
    minimum_counts = {g.name: max(g.max_blocks_per_seq, resident * (8192 // g.spec.token_capacity))
        if g.sliding_window is None else resident * (g.max_blocks_per_seq
            + (8192 + g.spec.token_capacity - 1
               + (g.spec.token_capacity - 1 if g.is_checkpoint_state else 0)) // g.spec.token_capacity
            + g.sliding_window // g.spec.token_capacity)
        for g in groups}
    budget = cache_pool_bytes(groups, minimum_counts, filler_pages=64)
    if resident == 1:
        with pytest.raises(RuntimeError, match=f"minimum {budget}"):
            plan_cache_pages(groups, budget - 1, active_requests=64, step_tokens=8192, filler_pages=64)
    counts = plan_cache_pages(groups, budget, active_requests=64, step_tokens=8192, filler_pages=64)
    assert cache_pool_bytes(groups, counts, filler_pages=64) <= budget
    for group in groups:
        if group.sliding_window is not None:
            assert counts[group.name] == minimum_counts[group.name]


@pytest.mark.parametrize("tp_size", [1, 4])
def test_page_budget_uses_fractional_slot_without_changing_rings(tp_size):
    from pypto_serving.config.types import RuntimeConfig
    from pypto_serving.model.deepseek_dspark.cache_capacity import cache_pool_bytes, plan_cache_pages
    from pypto_serving.serving.memory.kv_cache import KvCacheManager

    groups = build_dspark_cache_group_specs(43, (0, 0) + (4,) * 21 + (128,) * 20,
        max_seq_len=655360, max_prefill_tokens=128, partitions=16 // tp_size)
    original = {g.name: g.max_blocks_per_seq for g in groups}
    one_slot = cache_pool_bytes(groups, original, filler_pages=64)
    budget = one_slot * 3 // 2
    active = 1 if tp_size == 1 else 2
    counts = plan_cache_pages(groups, budget, active_requests=active, step_tokens=8, filler_pages=64)
    used = cache_pool_bytes(groups, counts, filler_pages=64)
    assert used <= budget
    assert original["cmp_c4"] < counts["cmp_c4"] < 2 * original["cmp_c4"]
    assert counts["ori"] == active * (9 + 1 + 4)
    assert counts["hca_state"] == active * (33 + 2 + 16)
    assert counts["csa_state"] == counts["csa_inner_state"] == active * (69 + 5 + 4)
    increment = {g.name: counts[g.name] + (g.sliding_window is None) for g in groups}
    assert cache_pool_bytes(groups, increment, filler_pages=64) > budget
    manager = KvCacheManager()
    manager.initialize(RuntimeConfig(kv_cache_groups=groups), num_blocks=counts["ori"], group_num_blocks=counts)
    assert {g.name: manager.group_num_blocks(g.name) for g in groups} == counts
    assert {g.name: g.max_blocks_per_seq for g in manager.group_specs} == original


@pytest.mark.parametrize("role", ["mixed", "prefill", "decode"])
def test_empty_cache_geometry_uses_execution_role_even_with_k7_decode_kernel(role):
    compiled = replace(_runner(speculative=True)._compiled, prefill=object(), decode=object())
    executor = DeepSeekV4DSparkPyptoExecutor.__new__(DeepSeekV4DSparkPyptoExecutor)
    executor._execution_role, executor._runner_extension_factory = role, None
    runner = executor._create_runner("test", compiled)
    runtime = RuntimeConfig(max_seq_len=1048576, max_num_batched_tokens=32768,
                            max_prefill_tokens_per_request=8192)
    specs = runner._resolve_cache_group_specs(SimpleNamespace(num_hidden_layers=43), runtime)
    expected = build_dspark_cache_group_specs(43, compiled.compress_ratios, max_seq_len=runtime.max_seq_len,
        max_prefill_tokens=8192, partitions=compiled.layout.partitions,
        max_requests_per_partition=math.ceil(runtime.max_batch_size / compiled.layout.partitions),
        prefill_only=role == "prefill", decode_only=role == "decode")
    assert specs == expected


def test_pd_and_ddr_use_the_same_group_components_and_tensor_names():
    from pypto_serving.model.deepseek_dspark.cache_offload import COMPONENTS
    from pypto_serving.pd.adapter import CACHE_COMPONENTS, TENSORS
    specs = build_dspark_cache_group_specs(43, (0, 0) + (4,) * 21 + (128,) * 20)
    assert {g.name for g in specs} == set(COMPONENTS)
    assert {g: tuple(TENSORS[c.name] for c in CACHE_COMPONENTS if c.group == g)
            for g in COMPONENTS} == COMPONENTS


def _runner(*, speculative: bool = False, max_position: int = 512, extension_factory=None,
            tp_size: int = 4, draft_tokens: int = 7, eplb: bool = False) -> DSparkModelRunner:
    from pypto_serving.model.common.eplb.state import Placement

    rows = torch.arange(max_position * 64, dtype=torch.float32).reshape(max_position, 64)
    rope = DSparkRopeTables(
        max_position=max_position,
        swa_cos=rows.to(torch.bfloat16),
        swa_sin=(rows + 1).to(torch.bfloat16),
        ratio4_cos=(rows + 2).to(torch.bfloat16),
        ratio4_sin=(rows + 3).to(torch.bfloat16),
        ratio128_cos=(rows + 4).to(torch.bfloat16),
        ratio128_sin=(rows + 5).to(torch.bfloat16),
        ratio128_half_cos=rows[:, :32] + 6,
        ratio128_half_sin=rows[:, :32] + 7,
    )
    # Keep the production topology but shrink prefill's token and hidden axes.
    layout = replace(
        DSparkCacheLayout.for_ranks(16, tp_size=tp_size, num_speculative_tokens=draft_tokens),
        prefill_tokens=128,
        prefill_local_tokens=128 // tp_size,
        prefill_requests=2,
        hidden_size=4,
    )
    runner = DSparkModelRunner(
        compiled=DSparkCompiledKernels(
            layout=layout,
            model_dir="unused",
            weight_map={},
            weight_store=None,
            compress_ratios=(0,) * 43,
            layer_plan=(),
            kernel_dir="unused",
            rope=rope,
            num_speculative_tokens=draft_tokens if speculative else 0,
            decode_full_fused=eplb and speculative,
            eplb_config=EplbConfig(enabled=eplb, num_redundant_experts=16 if eplb else 0,
                                   max_migration_bytes=(1 << 34) if eplb else 0),
            eplb_placement=(Placement.initial(layers=43, logical_experts=256, ranks=16,
                                               redundant_experts=16) if eplb else None),
        ),
        extension_factory=extension_factory,
    )
    runner._cache_group_num_blocks = {name: 8 for name in DSPARK_CACHE_GROUP_NAMES}
    runner._prefill_task_args = task_args_module.prefill_task_args(runner)
    runner._prefill_task_args.allocate_host_shared(None)
    runner._decode_task_args = [task_args_module.decode_task_args(runner)]
    runner._decode_task_args[0].allocate_host_shared(None)
    runner._prepare_default_grammar_args()
    if speculative:
        runner._drafter_task_args = task_args_module.drafter_task_args(runner)
        runner._drafter_task_args.allocate_host_shared(None)
        runner._markov_task_args = task_args_module.markov_task_args(runner)
        runner._markov_task_args.allocate_host_shared(None)
        from pypto_serving.model.deepseek_dspark.npu_runner import (
            DSPARK_DRAFTER_BATCHES,
            DSPARK_DRAFT_LAYERS,
            DSPARK_DRAFTER_TABLE_BLOCKS,
        )

        ranks = layout.ranks
        for extent in layout.drafter_context_buckets:
            group_extent = tp_size * extent
            runner._drafter_context_staging[extent] = {
                "context_group_position_ids": torch.zeros(
                    (ranks, group_extent), dtype=torch.int32
                ),
                "context_group_slot_mapping": torch.full(
                    (ranks, DSPARK_DRAFT_LAYERS, group_extent), -1, dtype=torch.int64
                ),
                "context_group_freqs_cos": torch.zeros(
                    (ranks, group_extent, 64), dtype=torch.bfloat16
                ),
                "context_group_freqs_sin": torch.zeros(
                    (ranks, group_extent, 64), dtype=torch.bfloat16
                ),
            }
        for padded_batch in DSPARK_DRAFTER_BATCHES:
            table = torch.empty(
                (ranks, DSPARK_DRAFT_LAYERS, padded_batch, DSPARK_DRAFTER_TABLE_BLOCKS),
                dtype=torch.int32,
            )
            runner._drafter_block_table_staging[padded_batch] = table
            runner._drafter_table_rows[id(table)] = runner_module.DrafterTableRows(
                table, runner._drafter_layer_patterns, runner_module.DSPARK_DRAFTER_FILLER_BLOCK_BASE,
            )
    return runner


def _block_rows(count: int) -> list[dict[str, list[int]]]:
    rows = []
    for request in range(count):
        rows.append(
            {
                "ori": [(request + offset) % 8 for offset in range(6)],
                "cmp_c128": [request % 8, (request + 1) % 8],
                "cmp_c4": [request % 8, (request + 1) % 8],
                "idx": [request % 8, (request + 1) % 8],
                "hca_state": [request % 8],
                "csa_state": [(request + offset) % 8 for offset in range(4)],
                "csa_inner_state": [(request + offset) % 8 for offset in range(4)],
            }
        )
    return rows


@pytest.mark.parametrize("max_batch_size", [1, 32, 256])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_packed_prefill_executor_limits_follow_runtime(monkeypatch, tmp_path, max_batch_size, tp_size):
    monkeypatch.setattr(executor_module, "_find_pypto_lib_dspark_dir", lambda: tmp_path)
    per_group = min(max_batch_size, 16 * tp_size)
    # A stale environment toggle must not override the runtime batch capacity.
    monkeypatch.setenv("PYPTO_DSPARK_PREFILL_MAX_REQUESTS", "1")
    monkeypatch.setattr(executor_module, "DSparkWeightStore", lambda **_kwargs: SimpleNamespace(
        validate_startup_contract=lambda **_kwargs: None,
    ))
    executor = DeepSeekV4DSparkPyptoExecutor(device_ids=range(16), tp_size=tp_size)
    model = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=4096, num_hidden_layers=43, num_attention_heads=64,
            num_key_value_heads=1, head_dim=512, vocab_size=129280,
            max_position_embeddings=1_048_576,
        ),
        runtime=SimpleNamespace(max_batch_size=max_batch_size, page_size=32, max_seq_len=1024),
        extra={
            "family": "deepseek_v4", "checkpoint_format": "w8a8-compressed-tensors",
            "compress_ratios": (0,) * 44, "weight_map": {}, "model_dir": "unused",
        },
    )
    compiled = executor._compile_model(model)
    executor._compiled["model"] = compiled
    assert compiled.layout.prefill_requests == per_group
    assert compiled.layout.tp_size == tp_size and compiled.layout.lm_head_tp_size == 4
    assert compiled.layout.partitions == 16 // tp_size
    assert compiled.layout.decode_capacity == 16 * tp_size
    assert compiled.layout.decode_batch == 16 * tp_size
    assert compiled.layout.prefill_batch == max_batch_size
    assert executor.max_prefill_requests_per_partition == per_group
    assert executor.max_prefill_batch_size == max_batch_size
    assert executor.max_prefill_tokens_per_partition == 8192


@pytest.mark.parametrize("pd,failure", [(False, None), (True, None), (True, "owner"), (True, "compute")])
def test_pd_communication_initializes_after_owners_before_worker_is_returned(monkeypatch, pd, failure):
    from pypto_serving.pd.adapter import DSparkExtension

    events = []
    def owner_ready():
        events.append("owners-ready")
        if failure == "owner":
            raise RuntimeError("owner failed")
    def compute_ready():
        events.append("compute-init")
        if failure == "compute":
            raise RuntimeError("compute failed")
        events.append("compute-ready")
    class FakeWorker:
        def __init__(self, compiled, **kwargs):
            events.append("worker-created")
            if pd:
                self._w = SimpleNamespace(_ensure_comm_base=compute_ready)
    monkeypatch.setattr("pypto.runtime.DistributedWorker", FakeWorker)
    runner = DSparkModelRunner.__new__(DSparkModelRunner)
    runner._eplb = None
    runner._l3_worker = None
    runner._l3_run_config = None
    runner._compiled = SimpleNamespace(l3_callables=lambda: [SimpleNamespace(compiled=object())])
    runner._inherited_host_weights = lambda: ()
    runner.runtime_extension = None
    if pd:
        extension = DSparkExtension.__new__(DSparkExtension)
        extension.worker = runner._shared_l3_worker
        extension.transfer = SimpleNamespace(worker_ready=owner_ready, worker_options=lambda: {})
        runner.runtime_extension = extension
    if failure:
        with pytest.raises(RuntimeError, match=failure + " failed"):
            runner._shared_l3_worker()
        assert events == (["worker-created", "owners-ready"] if failure == "owner" else
                          ["worker-created", "owners-ready", "compute-init"])
    else:
        worker = runner._shared_l3_worker()
        events.append("worker-returned")
        assert runner._shared_l3_worker() is worker  # No per-request initialization.
        assert events == (["worker-created", "owners-ready", "compute-init", "compute-ready",
                           "worker-returned"] if pd else ["worker-created", "worker-returned"])


@pytest.mark.parametrize("length", [129, 655359])
@pytest.mark.parametrize("tp_size", [1, 4])
def test_pd_bootstrap_reuses_normal_seed_with_local_generations(monkeypatch, length, tp_size):
    from pypto_serving.pd.adapter import DSparkExtension

    draft_tokens = 5 if tp_size == 1 else 7
    runner = _runner(speculative=True, max_position=128, tp_size=tp_size, draft_tokens=draft_tokens)
    # Use the real context ceiling without constructing large RoPE tensors.
    monkeypatch.setattr(runner, "_require_rope_tables", lambda: SimpleNamespace(max_position=655360))
    runner._compiled.bootstrap_metadata = object()
    runner._compiled.prefill_publish = object()
    runner._compiled.bootstrap_one_l2 = object()
    events = []
    positions = torch.full((16, 64, 128), -2, dtype=torch.int32)
    hidden = torch.full((16, 64, 128, 2), -99, dtype=torch.bfloat16)
    meta = torch.zeros((16, 64, 6), dtype=torch.int32)
    sampled = torch.zeros((16, 128, 8), dtype=torch.int32)
    def device(tensor):
        return SimpleNamespace(shards=[SimpleNamespace(data_ptr=row.data_ptr()) for row in tensor],
                               worker_ids=tuple(range(16)))
    runner._device_scratch[("prefill_state", "positions")] = device(positions)
    runner._device_scratch[("prefill_state", "hidden")] = device(hidden)
    runner._dspark_device_state_meta = device(meta)
    runner._prefill_prepared_device["sampled_ids"] = device(sampled)
    runner._prefill_prepare_buffers = SimpleNamespace(
        bootstrap_descriptors=torch.empty((16, 16, 11), dtype=torch.int32))
    def copy_to(dst, src, count, *, dst_offset, worker_id):
        assert events[0] == "fence"
        ctypes.memmove(dst + dst_offset, src, count)
    worker = SimpleNamespace(copy_to=copy_to)
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: worker)
    runner._pending_decode_dispatches[0] = SimpleNamespace(wait=lambda: events.append("fence"))
    monkeypatch.setattr(runner, "_clear_drafter_lease", lambda *key: events.append(("clear", key)))
    extension = DSparkExtension.__new__(DSparkExtension)
    from pypto_serving.pd.maintenance import TransferGate
    extension.transfer = SimpleNamespace(gate=TransferGate(16))
    extension.runner, extension.compiled, extension.worker = runner, runner._compiled, lambda: worker
    extension.draft_states, extension.ranks, extension.tp = runner._drafter_states, 16, tp_size
    ids = ["first", "same-group", "other-partition"]
    for request, partition in zip(ids, (1, 1, 3)):
        slot = extension.handle("reserve_state", dict(request=request, partition=partition, prompt_len=length))
        assert slot == {"bootstrap": runner._drafter_state(request).lease}
        # Model an already completed push into D's independently allocated lease.
        state = runner._drafter_state(request)
        payload = torch.arange(256, dtype=torch.bfloat16).reshape(128, 2) + ids.index(request)
        hidden[partition * tp_size:(partition + 1) * tp_size, state.lease] = payload
    first = runner._drafter_state(ids[0])
    runner._drafter_dirty_leases.add((first.group, first.lease))
    batch = SimpleNamespace(request_ids=ids, prefill_first_tokens=tuple(zip(ids, (17, 23, 31))))
    plan = make_dataclass("Prepared", ["bootstrap_rows"])(())
    prepared = extension.wrap_prepare(lambda *a, **kw: plan)(batch, buffer_slot=1)
    assert [row.request_id for row in prepared.bootstrap_rows] == ids
    assert not events  # Host preparation must not touch the device or wait.
    def normal_bootstrap(requests, stage="normal-bootstrap"):
        events.append(stage)
        for ordinal, request in enumerate(requests):
            state = runner._drafter_state(request)
            assert state.current_token_id == (17, 23, 31)[ids.index(request)]
            row = state.prefill_descriptor.block_table_row
            expected = torch.arange(max(0, length - 128), length, dtype=torch.int64)
            assert torch.equal(state.prefill_tail_positions, expected)
            for rank in range(state.group * tp_size, (state.group + 1) * tp_size):
                assert torch.equal(positions[rank, state.lease, expected % 128], expected.to(torch.int32))
                assert meta[rank, state.lease, 1].item() == state.generation
                assert sampled[rank, row, 0].item() == (17, 23, 31)[ids.index(request)]
                payload = torch.arange(256, dtype=torch.bfloat16).reshape(128, 2) + ids.index(request)
                assert torch.equal(hidden[rank, state.lease], payload)  # Grant/scrub must preserve the received tail.
            state.device_state_initialized = True
            state.device_draft_count = draft_tokens if state.prefill_descriptor.bootstrap_valid else 0
    monkeypatch.setattr(runner, "_run_one_l2_bootstrap_wave", normal_bootstrap)
    monkeypatch.setattr(runner, "_publish_device_bootstrap",
                        lambda requests, batch: normal_bootstrap(requests, "publish-only"))
    dispatch = extension.wrap_dispatch(lambda *args: events.append("dispatch"))
    dispatch(batch, prepared)
    stage = "normal-bootstrap" if length + draft_tokens - 1 < 655360 else "publish-only"
    assert events == ["fence", ("clear", (first.group, first.lease)), stage, "dispatch"]
    assert all(runner._drafter_state(r).device_draft_count == (draft_tokens if stage == "normal-bootstrap" else 0) for r in ids)
    dispatch(batch, prepared)
    assert events[-2:] == ["dispatch", "dispatch"]  # No steady-state bootstrap or fence.
    old = first.generation
    extension.handle("discard_state", ids[0])
    extension.handle("reserve_state", dict(request=ids[0], partition=1, prompt_len=length))
    reused = runner._drafter_state(ids[0])
    assert reused.lease == first.lease and reused.generation == old + 1
    assert reused.prefill_tail_positions is None and not reused.device_state_initialized
    with pytest.raises(RuntimeError, match="Stale PD bootstrap lease"):
        dispatch(batch, prepared)


def test_prefill_to_decode_staging_contract() -> None:
    runner = _runner()
    layout = runner._compiled.layout
    tokens = 95
    embeddings = torch.arange(tokens * 2 * 4, dtype=torch.float32).reshape(tokens * 2, 4)
    prefill = PrefillBatch(
        request_ids=["group-0", "group-2"],
        token_ids=torch.arange(tokens * 2, dtype=torch.long),
        input_embeddings=embeddings,
        seq_lens=[tokens, 128 + tokens],
        prompt_lens=[tokens, 128 + tokens],
        chunk_lens=[tokens, tokens],
        chunk_offsets=[0, tokens],
        chunk_starts=[0, 128],
        block_ids_by_group=_block_rows(2),
        cache_partitions=[0, 2],
    )

    prepared_prefill = runner.prepare_prefill_inputs(
        SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512)), prefill
    )
    runner._prefill_task_args.tensors["state_checkpoint_ends"].fill_(128)
    runner._stage_prefill_inputs(prepared_prefill)
    staged_prefill = runner._prefill_task_args.tensors
    assert prepared_prefill.physical_tokens == 96
    checkpoint_ends = runner._packed_host_prefix(staged_prefill["state_checkpoint_ends"], 1)
    assert torch.count_nonzero(checkpoint_ends).item() == 0

    assert "x_hc" not in staged_prefill
    embedding = runner._packed_host_prefix(staged_prefill["embedding"], 96)
    assert embedding.shape == (layout.ranks, 96, layout.hidden_size)
    assert embedding.dtype == torch.bfloat16
    expected_0 = embeddings[:tokens].to(torch.bfloat16).expand(layout.tp_size, -1, -1)
    expected_2 = embeddings[tokens:].to(torch.bfloat16).expand(layout.tp_size, -1, -1)
    torch.testing.assert_close(embedding[:4, :tokens], expected_0)
    torch.testing.assert_close(embedding[8:12, :tokens], expected_2)
    assert bool(torch.count_nonzero(embedding[:, tokens:]) == 0)

    # Groups 1 and 3 are idle: the kernel skips their attention and sampling
    # tails natively (pypto-lib#1161), so their staging stays zero-initialized
    # (query_start_loc terminal 0) instead of mirroring an active group.
    assert bool(torch.count_nonzero(embedding[4:8]) == 0)
    assert bool(torch.count_nonzero(embedding[12:]) == 0)
    terminals = runner._packed_host_prefix(staged_prefill["query_start_loc"], 2)[:, -1].tolist()
    assert terminals == [tokens] * 4 + [0] * 4 + [tokens] * 4 + [0] * 4
    assert staged_prefill["logit_row_indices"][0, 0].item() == tokens - 1
    assert staged_prefill["logit_row_indices"][8, 0].item() == tokens - 1
    assert bool((staged_prefill["logit_row_indices"][4] == -1).all())
    prefill_cos = runner._packed_host_prefix(staged_prefill["swa_freqs_cos"], 96)
    assert bool(torch.count_nonzero(prefill_cos[4]) == 0)
    assert not torch.equal(prefill_cos[0], prefill_cos[8])
    for name in ("ori_slot_mapping_full", "csa_cmp_slot_mapping_full"):
        mapping = runner._packed_host_prefix(staged_prefill[name], 96)
        assert bool((mapping[0, tokens:] == -1).all())
        assert bool((mapping[8, tokens:] == -1).all())
        assert bool((mapping[4] == -1).all())

    decode = DecodeBatch(
        request_ids=["group-0", "group-2", "group-0-second"],
        token_ids=torch.tensor([[10], [20], [30]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([96, 224, 97], dtype=torch.int32),
        block_ids_by_group=_block_rows(3),
        cache_partitions=[0, 2, 0],
        allow_device_greedy_sampling=True,
    )
    prepared_decode = runner.prepare_decode_inputs(SimpleNamespace(), decode)
    staged_decode = runner._decode_task_args[0].tensors

    # Uneven requests are spread across their TP owners. Every inactive owner
    # has an explicit zero-token contract rather than a fake padding token.
    assert prepared_decode.sampled_slots == ((0, 0), (8, 0), (1, 0))
    expected_owner_tokens = [0] * layout.ranks
    for rank in (0, 1, 8):
        expected_owner_tokens[rank] = layout.decode_seq
    assert staged_decode["num_tokens_per_owner"].tolist() == expected_owner_tokens
    assert staged_decode["input_ids"].shape == (layout.ranks, layout.decode_local_tokens)
    assert staged_decode["position_ids"].shape == (layout.ranks, layout.decode_tokens)
    assert bool((staged_decode["input_ids"][4] == 0).all())
    assert bool((staged_decode["swa_indices"][4] == -1).all())
    assert bool((staged_decode["swa_lens"][4] == 0).all())

    # The fixed S=8 tile commits only row zero. Noise rows and inactive groups
    # cannot write raw KV or recurrent state, and compressed RoPE remains
    # distinct from the ordinary SWA profile used by the query path.
    for rank, active_requests in ((0, 2), (8, 1), (4, 0)):
        for name in (
            "swa_slot_mapping",
            "hca_ori_slot_mapping",
            "csa_ori_slot_mapping",
            "hca_state_slot_mapping",
            "csa_state_slot_mapping",
            "csa_inner_state_slot_mapping",
        ):
            assert int((staged_decode[name][rank] >= 0).sum()) == active_requests
    # Since pypto-lib#1182 the decode RoPE tables ride the owner-token
    # T_DYN axis: each rank carries RoPE for its own local rows only.
    local_positions = staged_decode["position_ids_local"][0].to(torch.long)
    assert staged_decode["freqs_cos"][0].shape == (layout.decode_local_tokens, 64)
    torch.testing.assert_close(
        staged_decode["freqs_cos"][0],
        runner._compiled.rope.swa_cos[local_positions].to(torch.bfloat16),
    )
    torch.testing.assert_close(
        staged_decode["compressed_freqs_cos"][0],
        runner._compiled.rope.ratio128_cos[local_positions].to(torch.bfloat16),
    )
    assert not torch.equal(
        staged_decode["freqs_cos"][0], staged_decode["compressed_freqs_cos"][0]
    )


def test_prefill_context_bound_uses_each_requests_own_length() -> None:
    """A short request must not inherit a longer group's context rejection.

    The packed physical extent is the batch maximum; a request near the
    context ceiling sharing a dispatch with a longer chunk stays valid as
    long as its own effective end fits, while a genuine overflow of its own
    length is still rejected.
    """
    runner = _runner()
    tokens = 120
    short_tokens = 8
    embeddings = torch.arange((tokens + short_tokens) * 4, dtype=torch.float32).reshape(
        tokens + short_tokens, 4
    )

    def _batch(chunk_start: int) -> PrefillBatch:
        return PrefillBatch(
            request_ids=["group-0", "group-2"],
            token_ids=torch.arange(tokens + short_tokens, dtype=torch.long),
                input_embeddings=embeddings,
                seq_lens=[tokens, chunk_start + short_tokens],
                prompt_lens=[tokens, chunk_start + short_tokens],
                chunk_lens=[tokens, short_tokens],
            chunk_offsets=[0, tokens],
            chunk_starts=[0, chunk_start],
            block_ids_by_group=_block_rows(2),
            cache_partitions=[0, 2],
        )

    model = SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512))
    prepared = runner.prepare_prefill_inputs(model, _batch(500))
    assert prepared.physical_tokens == tokens

    with pytest.raises(ValueError, match="exceed max_seq_len=512"):
        runner.prepare_prefill_inputs(model, _batch(505))


def _packed_prefill_batch(lengths=(5, 7, 6), groups=(0, 2, 0), starts=(0, 32, 64)):
    offsets = [sum(lengths[:index]) for index in range(len(lengths))]
    total = sum(lengths)
    return PrefillBatch(
        request_ids=[f"request-{index}" for index in range(len(lengths))],
        token_ids=torch.arange(total, dtype=torch.long),
        input_embeddings=torch.arange(total * 4, dtype=torch.float32).reshape(total, 4),
        seq_lens=[start + length for start, length in zip(starts, lengths)],
        prompt_lens=[start + length for start, length in zip(starts, lengths)],
        chunk_lens=list(lengths),
        chunk_offsets=offsets,
        chunk_starts=list(starts),
        block_ids_by_group=_block_rows(len(lengths)),
        cache_partitions=list(groups),
    )


def test_packed_prefill_keeps_request_boundaries_and_reuses_compact_buffers(monkeypatch):
    runner = _runner()
    model = SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512))
    batch = _packed_prefill_batch()
    inputs = runner.prepare_prefill_inputs(model, batch)
    assert inputs.physical_tokens == 12
    assert inputs.packed_offsets == (0, 0, 5)
    assert inputs.query_start_loc[0].tolist() == [0, 5, 11]
    assert inputs.query_start_loc[8].tolist() == [0, 7, 7]
    assert inputs.query_start_loc[4].tolist() == [0, 0, 0]
    assert inputs.sampled_slots == ((0, 0), (8, 0), (0, 1))
    assert inputs.logit_row_indices[0, :2].tolist() == [4, 10]
    assert inputs.logit_row_indices[8, :2].tolist() == [6, -1]
    assert inputs.position_ids_full[0].tolist() == [0, 1, 2, 3, 4, 64, 65, 66, 67, 68, 69, 70]
    assert inputs.input_ids[:4].reshape(-1).tolist() == [0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 17, 0]
    for name, table in inputs.block_tables.items():
        assert bool((table[8, 1] == -1).all()), name
        assert bool((table[4] == -1).all()), name
        torch.testing.assert_close(table[0], table[3])
    for index, (length, group, start) in enumerate(zip(batch.chunk_lens, inputs.groups, batch.chunk_starts)):
        single = _packed_prefill_batch((length,), (group,), (start,))
        single.block_ids_by_group = [batch.block_ids_by_group[index]]
        reference = runner.prepare_prefill_inputs(model, single)
        rank = group * 4
        offset = inputs.packed_offsets[index]
        ordinal = inputs.sampled_slots[index][1]
        for name, table in inputs.block_tables.items():
            torch.testing.assert_close(table[rank, ordinal], reference.block_tables[name][rank, 0])
        for name, mapping in inputs.slot_mappings.items():
            torch.testing.assert_close(
                mapping[rank, offset:offset + length], reference.slot_mappings[name][rank, :length]
            )
        for name, rope in inputs.rope_tables.items():
            torch.testing.assert_close(
                rope[rank, offset:offset + length], reference.rope_tables[name][rank, :length]
            )

    runner._stage_prefill_inputs(inputs)
    staged = runner._prefill_task_args.tensors
    embedding = runner._packed_host_prefix(staged["embedding"], 12)
    expected = torch.cat([batch.input_embeddings[:5], batch.input_embeddings[12:]]).to(torch.bfloat16)
    torch.testing.assert_close(embedding[0, :11], expected)
    assert bool((embedding[0, 11:] == 0).all())
    for name, value in inputs.block_tables.items():
        torch.testing.assert_close(runner._packed_host_prefix(staged[name], 2), value)
    layout = runner._compiled.layout
    shard_shape = (layout.prefill_tokens, layout.hc_mult, layout.hidden_size)
    shards = []
    for rank in range(layout.ranks):
        owner = SimpleNamespace(base=0x10000 * (rank + 1), tensor=Mock())
        shards.append(runner_module.DeviceTensor(owner.base, shard_shape, torch.float32, buffer=owner))
    workspace = runner_module.StackedDeviceTensor(shards, (layout.ranks, *shard_shape), range(layout.ranks))
    runner._prefill_hc_workspace = workspace
    # Exercise the dispatch descriptors without loading resident weights.
    staged_args = dict(staged, x_hc=runner._require_prefill_hc_workspace())
    monkeypatch.setattr(runner, "_prefill_task_args", SimpleNamespace(
        names=tuple(staged_args), tensors=staged, build=lambda: tuple(staged_args.values()),
    ))
    args = dict(zip(runner._prefill_task_args.names, runner._prefill_dispatch_args(12, 2)))
    assert args["embedding"].shape == (16, 12, layout.hidden_size)
    assert args["x_hc"].full_shape == (16, 12, layout.hc_mult, layout.hidden_size)
    assert args["query_start_loc"].shape == (16, 3)
    assert args["ori_block_table"].shape[:2] == (16, 2)
    assert args["input_ids"].shape == (16, 3)

    # A later single-request dispatch must not retain the second request/group.
    smaller = runner.prepare_prefill_inputs(model, _packed_prefill_batch((3,), (0,), (0,)))
    runner._stage_prefill_inputs(smaller)
    args = dict(zip(runner._prefill_task_args.names, runner._prefill_dispatch_args(4, 1)))
    assert args["embedding"].shape == (16, 4, layout.hidden_size)
    torch.testing.assert_close(args["embedding"][0, :3], smaller.embeddings[0].to(torch.bfloat16))
    assert bool((args["embedding"][:4, 3:] == 0).all())
    assert bool((args["embedding"][4:] == 0).all())
    assert args["x_hc"].full_shape == (16, 4, layout.hc_mult, layout.hidden_size)
    for view, shard in zip(args["x_hc"].shards, workspace.shards, strict=True):
        assert view.dtype == torch.float32
        assert view.data_ptr == shard.data_ptr
        assert view.buffer is shard.buffer
    assert args["query_start_loc"][0].tolist() == [0, 3]
    assert args["query_start_loc"][8].tolist() == [0, 0]
    assert args["ori_block_table"].shape[:2] == (16, 1)
    assert bool((args["ori_block_table"][8] == -1).all())
    assert bool((args["logit_row_indices"][0, 1:] == -1).all())

    # Regrowing the bucket re-exposes rows outside the smaller dispatch's prefix.
    bigger = runner.prepare_prefill_inputs(model, _packed_prefill_batch((10,), (3,), (0,)))
    runner._stage_prefill_inputs(bigger)
    embedding = runner._packed_host_prefix(staged["embedding"], 12)
    assert bool((embedding[:12] == 0).all())
    assert bool((embedding[12:, 10:] == 0).all())


def test_packed_prefill_reads_each_requests_sampled_slot(monkeypatch):
    runner = _runner()
    runner._compiled.prefill = object()
    batch = _packed_prefill_batch()
    batch.allow_device_greedy_sampling = True
    monkeypatch.setattr(runner, "_ensure_l3_shared_buffers", lambda model: None)
    monkeypatch.setattr(
        runner, "_prefill_dispatch_args", lambda *args: (None,) * len(runner._prefill_task_args.names)
    )

    def dispatch(*args):
        sampled = runner._prefill_task_args.tensors["sampled_ids"]
        sampled[0, 0, 0] = 10
        sampled[8, 0, 0] = 20
        sampled[0, 1, 0] = 30

    monkeypatch.setattr(runner, "_run_l3", dispatch)
    result = runner.run_prefill(SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512)), batch)
    assert result.sampled_token_ids.tolist() == [10, 20, 30]


def test_packed_prefill_validates_group_capacity_not_aggregate_context_length():
    runner = _runner()
    model = SimpleNamespace(runtime=RuntimeConfig(max_seq_len=64))
    batch = _packed_prefill_batch((64, 64), (0, 0), (0, 0))
    assert runner.prepare_prefill_inputs(model, batch).physical_tokens == 128
    with pytest.raises(ValueError, match="requests per TP group exceed"):
        runner.prepare_prefill_inputs(model, _packed_prefill_batch((1, 1, 1), (0, 0, 0), (0, 0, 0)))
    with pytest.raises(ValueError, match="tokens, got 129"):
        runner.prepare_prefill_inputs(
            SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512)),
            _packed_prefill_batch((64, 65), (0, 0), (0, 0)),
        )


def test_packed_prefill_tail_extraction_crosses_rank_bands():
    rows = torch.arange(12 * 2).reshape(4, 3, 2)
    tail = DSparkModelRunner._prefill_chunk_bands(rows, 3, 6, 5)
    torch.testing.assert_close(tail, rows.reshape(12, 2)[5:11])
    rows.zero_()
    assert bool((tail != 0).any())


def test_prefill_seeding_uses_independent_waves_for_same_group(monkeypatch):
    runner = _runner()
    runner._compiled = SimpleNamespace(num_speculative_tokens=7, prefill_publish=None, bootstrap_metadata=None)
    for request_id, group in (("a", 0), ("b", 0), ("c", 2), ("d", 2), ("e", 0)):
        runner._drafter_states[request_id] = SimpleNamespace(group=group)
    waves = []
    monkeypatch.setattr(runner, "_seed_prefill_wave", lambda ids, tokens: waves.append((ids, tokens)))
    runner.finalize_prefill(["a", "b", "c", "d", "e"], [10, 20, 30, 40, 50])
    assert waves == [(["a", "c"], [10, 30]), (["b", "d"], [20, 40]), (["e"], [50])]


def test_packed_prefill_captures_separate_request_tails(monkeypatch):
    runner = _runner()
    batch = _packed_prefill_batch()
    inputs = runner.prepare_prefill_inputs(SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512)), batch)
    monkeypatch.setattr(runner_module, "DSPARK_MAIN_HIDDEN_DIM", 2)
    device_rows = torch.arange(16 * 3 * 2, dtype=torch.bfloat16).reshape(16, 3, 2)
    device = SimpleNamespace(
        shards=[SimpleNamespace(data_ptr=rows.data_ptr()) for rows in device_rows],
        worker_ids=list(range(16)),
    )
    copied = []

    def copy_from(dst, src, size, *, worker_id):
        copied.append(worker_id)
        ctypes.memmove(dst, src, size)

    monkeypatch.setattr(runner, "_alloc_zeroed_stacked_tensor", lambda *args, **kwargs: device)
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: SimpleNamespace(copy_from=copy_from))
    runner._capture_prefill_tails(batch, inputs)
    assert sorted(copied) == [0, 1, 2, 3, 8, 9, 10, 11]
    for index, request_id in enumerate(batch.request_ids):
        state = runner._drafter_state(request_id)
        group = inputs.groups[index]
        offset = inputs.packed_offsets[index]
        length = inputs.actual_tokens[index]
        expected = device_rows[group * 4:(group + 1) * 4].reshape(12, 2)[offset:offset + length]
        torch.testing.assert_close(state.prefill_tail_rows, expected)
        assert state.prefill_tail_positions.tolist() == list(
            range(batch.chunk_starts[index], batch.chunk_starts[index] + length)
        )
    assert runner._drafter_state("request-0").lease != runner._drafter_state("request-2").lease


_DSPARK_KERNEL_DIR = Path(__file__).resolve().parents[4] / "pypto-lib/models/deepseek_v4_flash_dspark"
_requires_dspark_kernels = pytest.mark.skipif(
    not _DSPARK_KERNEL_DIR.is_dir(), reason="optional pinned DSpark kernel ABI check",
)
_EPLB_NAMES = ("eplb_mapping", "eplb_replicas", "eplb_load", "eplb_control")

_FUSED_TARGET_NAMES = tuple(name for name in task_args_module._FUSED_DECODE_TENSOR_ORDER
                            if name not in runner_module._DSPARK_FUSED_INTERNAL_PREPARE_NAMES)


def _fused_legacy_names():
    draft = (*runner_module._FUSED_DRAFTER_NAMES, *runner_module._FUSED_MARKOV_NAMES)
    return (*_FUSED_TARGET_NAMES, *runner_module._FUSED_STATE_NAMES, *runner_module._FUSED_PREPARE_NAMES,
            *(f"draft_{name}" for name in draft))


def _pypto_lib_function(module_name: str, function_name: str) -> ast.FunctionDef:
    """Parse one l3 entry point from the pinned pypto-lib dspark kernels."""
    kernel_file = _DSPARK_KERNEL_DIR / f"{module_name}.py"
    module = ast.parse(kernel_file.read_text(encoding="utf-8"))
    return next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )


def _check_host_binding_order(function: ast.FunctionDef, serving_names: tuple[str, ...]) -> None:
    names = tuple(arg.arg for arg in function.args.args)
    handle = SimpleNamespace(param_names=names)
    assert align_positional_args(handle, serving_names, serving_names) == names


@_requires_dspark_kernels
def test_dspark_task_arg_orders_match_pypto_lib_abis() -> None:
    """Serving bindings align with the compiled HOST parameter order."""
    prefill = _pypto_lib_function("prefill_fwd", "l3_prefill_fwd")
    decode = _pypto_lib_function("decode_fwd", "l3_decode_fwd")
    names = task_args_module._PREFILL_TENSOR_ORDER
    if "embedding" not in {arg.arg for arg in prefill.args.args}:
        names = tuple(name for name in names if name != "embedding")
    _check_host_binding_order(prefill, names)
    _check_host_binding_order(decode, task_args_module._DECODE_TENSOR_ORDER)
    assert task_args_module._PREFILL_TENSOR_ORDER[:2] == ("embedding", "x_hc")
    assert len(task_args_module._PREFILL_TENSOR_ORDER) == 104
    assert len(task_args_module._DECODE_TENSOR_ORDER) == 110


@pytest.mark.parametrize("module,name", [
    ("prefill_fwd", "l3_prefill_fwd"), ("decode_fwd", "l3_decode_fwd"),
    ("decode_fwd_dspark", "l3_decode_fwd_dspark"),
])
@_requires_dspark_kernels
def test_disabled_host_driver_preserves_output_contract(module, name):
    host = _pypto_lib_function(module, name)
    writable = {arg.arg for arg in host.args.args
                if any(tag in ast.unparse(arg.annotation) for tag in ("pl.Out[", "pl.InOut["))}
    assert {"x_out", "logits", "sampled_ids", "dspark_target_hidden"} <= writable
    if module != "decode_fwd_dspark":
        returns = [node for node in ast.walk(host) if isinstance(node, ast.Return)]
        if returns:
            assert len(returns) == 1
            assert isinstance(returns[0].value, ast.Tuple)
            assert tuple(item.id for item in returns[0].value.elts) == (
                "x_out", "logits", "sampled_ids", "dspark_target_hidden",
            )
    dispatched = [node for node in ast.walk(host) if isinstance(node, ast.Call)
                  and any(keyword.arg == "device" for keyword in node.keywords)]
    assert dispatched
    for call in dispatched:
        copies = Counter(ast.unparse(arg) for arg in call.args)
        for arg in call.args:
            if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
                if arg.value.id in writable:
                    assert copies[ast.unparse(arg)] == 1, (
                        f"{name} aliases writable {ast.unparse(arg)}; unused placeholders must be read-only"
                    )


@_requires_dspark_kernels
def test_fused_dspark_args_match_pypto_lib_abi() -> None:
    """Check the K7 target, state, prepare and drafter arguments against the pinned entry."""
    fused = _pypto_lib_function("decode_fwd_dspark", "l3_decode_fwd_dspark")
    _check_host_binding_order(fused, _fused_legacy_names())


@pytest.mark.parametrize("speculative", [False, True], ids=["k0", "k7"])
def test_eplb_abi_appends_controls_and_owns_padded_host_outputs(speculative):
    runner = _runner(speculative=speculative, eplb=True)
    decode_order = _FUSED_TARGET_NAMES if speculative else task_args_module._DECODE_TENSOR_ORDER
    for task_args, order in ((runner._prefill_task_args, task_args_module._PREFILL_TENSOR_ORDER),
                             (runner._decode_task_args[0], decode_order)):
        assert task_args.names == (*order, *_EPLB_NAMES)
        load = task_args.tensors["eplb_load"]
        control = task_args.tensors["eplb_control"]
        assert load.shape == (16, 43, 32)  # Real capacity 17; each metadata row owns whole cache lines.
        assert control.shape == (16, 2)
        assert load.dtype == control.dtype == torch.int32
        assert load.is_contiguous() and control.is_contiguous()
    assert runner._prefill_task_args.tensors["eplb_load"].data_ptr() != (
        runner._decode_task_args[0].tensors["eplb_load"].data_ptr()
    )


@_requires_dspark_kernels
def test_eplb_kernel_signatures_append_controls():
    for module, name in (("prefill_fwd", "l3_prefill_fwd"), ("decode_fwd", "l3_decode_fwd"),
                         ("decode_fwd_dspark", "l3_decode_fwd_dspark")):
        base = _pypto_lib_function(module, name)
        enabled = _pypto_lib_function(module, name + "_eplb")
        _check_host_binding_order(enabled, (*(arg.arg for arg in base.args.args), *_EPLB_NAMES))
        load = next(arg for arg in enabled.args.args if arg.arg == "eplb_load")
        assert "pl.Out" in ast.unparse(load.annotation)


def test_eplb_fused_binding_keeps_controls_after_state_prepare_and_drafter(monkeypatch):
    runner = _runner(speculative=True, eplb=True)
    task_args = runner._decode_task_args[0]
    monkeypatch.setattr(task_args, "build", lambda: tuple(task_args.names))
    runner._device_scratch[("decode_pages_0", "input_ids")] = "resident_input_ids"
    for method, values in (
        ("_fused_decode_device_state_args", ("device_state",)),
        ("_fused_decode_prepare_args", ("device_prepare",)),
        ("_fused_decode_drafter_args", ("draft_weights",)),
    ):
        monkeypatch.setattr(runner, method, lambda slot, result=values: result)
    args = runner._bind_fused_decode_args(SimpleNamespace(buffer_slot=0))
    target = tuple(name for name in task_args.names
                   if name not in runner_module._DSPARK_FUSED_INTERNAL_PREPARE_NAMES
                   and not name.startswith("eplb_"))
    assert args == (
        *("resident_input_ids" if name == "input_ids" else name for name in target),
        "device_state", "device_prepare", "draft_weights",
        "eplb_mapping", "eplb_replicas", "eplb_load", "eplb_control",
    )


@_requires_dspark_kernels
def test_drafter_and_markov_task_arg_orders_match_pypto_lib_abis() -> None:
    """Drafter and Markov bindings align with the compiled HOST contracts."""
    drafter = _pypto_lib_function("dspark_drafter", "l3_dspark_drafter")
    markov = _pypto_lib_function("dspark_markov", "l3_distributed_markov_sample")
    _check_host_binding_order(drafter, task_args_module._DRAFTER_TENSOR_ORDER)
    _check_host_binding_order(markov, task_args_module._MARKOV_TENSOR_ORDER)
    assert len(task_args_module._DRAFTER_TENSOR_ORDER) == 59
    assert len(task_args_module._MARKOV_TENSOR_ORDER) == 12


def test_k5_host_redraft_reads_only_the_target_hidden_slab():
    layout = replace(DSparkCacheLayout.for_ranks(8, num_speculative_tokens=5), ranks=1)
    hidden = object()
    read = Mock(side_effect=RuntimeError("stop after readback"))
    runner = SimpleNamespace(
        _compiled=SimpleNamespace(layout=layout), _active_drafter_target_hidden=None, _drafter_hidden_mirror=hidden,
        _require_rope_tables=lambda: SimpleNamespace(max_position=4096), _read_drafter_hidden=read,
    )
    row = DSparkDrafterRequestRow("r", 0, 0, 128, 1, 42, 0, True)
    with pytest.raises(RuntimeError, match="stop after readback"):
        DSparkModelRunner._run_decode_drafter(runner, [[row]], buffer_slot=0)
    read.assert_called_once_with(hidden, rows=96)


def test_drafter_staging_contract() -> None:
    """Dense rows stage the fixture's decode contract over stable leases."""
    from pypto_serving.model.deepseek_dspark.npu_runner import (
        DSPARK_DRAFTER_FILLER_BLOCK_BASE,
        DSPARK_DRAFTER_RING_BLOCKS,
    )

    runner = _runner(speculative=True)
    layout = runner._compiled.layout
    assert runner.speculative
    rows_by_rank: list[list] = [[] for _ in range(layout.ranks)]
    for request_id, lease, anchor, valid, token, hidden_row in (
        ("a", 63, 200, 5, 11, 0),
        ("b", 62, 300, 1, 22, 8),
    ):
        rows_by_rank[0].append(
            DSparkDrafterRequestRow(
                request_id=request_id,
                group=0,
                lease=lease,
                anchor=anchor,
                valid_count=valid,
                token_source=token,
                hidden_row=hidden_row,
                decode_mode=True,
            )
        )
    rows_by_rank[1].append(
        DSparkDrafterRequestRow(
            request_id="c",
            group=0,
            lease=0,
            anchor=100,
            valid_count=8,
            token_source=33,
            hidden_row=0,
            decode_mode=True,
        )
    )
    rows_by_rank[8].append(
        DSparkDrafterRequestRow(
            request_id="d",
            group=2,
            lease=5,
            anchor=64,
            valid_count=3,
            token_source=44,
            hidden_row=0,
            decode_mode=True,
        )
    )
    context_rows = 4 * layout.decode_seq
    hidden = torch.zeros(
        (layout.ranks, context_rows, task_args_module.DSPARK_MAIN_HIDDEN_DIM),
        dtype=torch.bfloat16,
    )
    batch, staged_rows = runner._prepare_drafter_inputs(
        rows_by_rank, hidden=hidden, context_rows=context_rows
    )
    assert batch == 4
    assert staged_rows == context_rows

    tensors = runner._drafter_task_args.tensors
    context = runner._drafter_context_staging[context_rows]
    # The selectors dispatch as packed prefixes over the max backing, so
    # read them through the same packed view.
    selectors = {
        name: runner._packed_host_prefix(tensors[name], batch)
        for name in ("num_sampled", "last_sampled", "anchor_positions")
    }
    # num_sampled is sign-only mode selection: 1 for real decode rows, 0 for
    # the dense fillers that keep the uniform padded batch.
    assert selectors["num_sampled"][0, :4].tolist() == [1, 1, 0, 0]
    assert selectors["num_sampled"][8, :4].tolist() == [1, 0, 0, 0]
    assert selectors["last_sampled"][0, 0].item() == 11
    assert selectors["anchor_positions"][0, :2].tolist() == [200, 300]

    # Group context assembly is rank-major and ends at each anchor; padding
    # rows keep position zero with -1 slots.
    positions = context["context_group_position_ids"][0].tolist()
    assert positions[0:5] == [196, 197, 198, 199, 200]
    assert positions[layout.decode_seq] == 300
    assert positions[context_rows : 2 * context_rows] == [
        93, 94, 95, 96, 97, 98, 99, 100
    ] + [0] * (context_rows - 8)
    slots = context["context_group_slot_mapping"][0]
    base = 63 * DSPARK_DRAFTER_RING_BLOCKS
    for layer in range(3):
        block = base + (6 + 7 * layer) % DSPARK_DRAFTER_RING_BLOCKS
        assert slots[layer, 0:5].tolist() == [
            block * 32 + offset for offset in (4, 5, 6, 7, 8)
        ]
        assert bool((slots[layer, 5 : layout.decode_seq] == -1).all())
    assert bool((slots[:, 3 * context_rows :] == -1).all())

    # Query rows: seven fresh positions per real request, -1 past them.
    query_positions = tensors["query_group_position_ids"][0].tolist()
    assert query_positions[0:7] == [201, 202, 203, 204, 205, 206, 207]
    assert query_positions[7:14] == [301, 302, 303, 304, 305, 306, 307]
    query_slots = tensors["query_group_slot_mapping"][0]
    assert bool((query_slots[:, :14] >= 0).all())
    assert bool((query_slots[:, 14:112] == -1).all())
    assert bool((query_slots[:, 112:119] >= 0).all())
    assert bool((query_slots[:, 119:] == -1).all())

    # Block tables: real rows use their lease ring, dense fillers share the
    # read-only filler range, and the two namespaces stay disjoint.
    tables = runner._drafter_block_table_staging[batch]
    assert tables[0, 0, 0, 0].item() == base  # lease 63, layer 0, logical 0
    assert tables[0, 1, 0, 0].item() == base + 7 % DSPARK_DRAFTER_RING_BLOCKS
    assert tables[0, 0, 1, 0].item() == 62 * DSPARK_DRAFTER_RING_BLOCKS
    assert tables[0, 0, 2, 0].item() == DSPARK_DRAFTER_FILLER_BLOCK_BASE

    # Markov: one logit row per (real request, step), -1 elsewhere.
    markov = runner._markov_task_args.tensors
    assert markov["logit_row_indices"][0, :14].tolist() == list(range(14))
    assert bool((markov["logit_row_indices"][0, 14:] == -1).all())
    assert bool((markov["logit_row_indices"][4] == -1).all())


def test_accept_dspark_tokens_semantics() -> None:
    """Longest matching prefix plus the bonus, for every m in 0..7."""
    from pypto_serving.model.deepseek_dspark.npu_runner import _accept_dspark_tokens

    draft = [10, 11, 12, 13, 14, 15, 16]
    # All seven match: the eighth prediction is the bonus.
    main = [10, 11, 12, 13, 14, 15, 16, 99]
    assert _accept_dspark_tokens(main, draft) == ([10, 11, 12, 13, 14, 15, 16, 99], 7)
    # First-row mismatch: only the bonus (the anchor's own prediction).
    assert _accept_dspark_tokens([50, 0, 0, 0, 0, 0, 0, 0], draft) == ([50], 0)
    # Mid-chain rejection at m=3.
    main = [10, 11, 12, 40, 0, 0, 0, 0]
    assert _accept_dspark_tokens(main, draft) == ([10, 11, 12, 40], 3)
    # A draft row matching the bonus position cannot over-run the window.
    with pytest.raises(ValueError, match="ran past"):
        _accept_dspark_tokens([10, 11, 12, 13, 14, 15, 16, 17], draft + [17])


def test_grouped_metadata_allows_shared_prefix_but_rejects_row_aliases():
    runner = _runner()
    row = _block_rows(1)[0]
    normalized = runner._normalize_group_block_ids([row, row], actual_batch=2)
    assert normalized[0] == normalized[1]
    with pytest.raises(ValueError, match="must not repeat physical blocks"):
        runner._normalize_group_block_ids([{**row, "ori": [0, 0]}], actual_batch=1)


@pytest.mark.parametrize("compress_ratio", [4, 128])
def test_compressed_slots_use_source_token_pages_and_mask_uncommitted_rows(compress_ratio):
    builder = DSparkCacheMetadataBuilder()
    positions = torch.arange(124, 264).repeat(2, 1)
    table = torch.tensor([[7, 2, 9], [4, 8, 1]], dtype=torch.int32)
    commits = torch.tensor([132, 131])
    slots = builder.compressed_slot_mapping(
        positions, table, compress_ratio=compress_ratio, commit_tokens=commits,
    )
    expected = torch.full_like(positions, -1)
    for request in range(2):
        for offset in range(commits[request]):
            position = positions[request, offset].item()
            if (position + 1) % compress_ratio == 0:
                page, intra = divmod(position, 128)
                expected[request, offset] = (
                    table[request, page] * (128 // compress_ratio) + intra // compress_ratio
                )
    torch.testing.assert_close(slots, expected)


def test_compressed_device_pages_match_scheduler_byte_accounting(monkeypatch):
    from pypto_serving.model.deepseek_dspark.npu_runner import (
        DSPARK_FWD_NUM_LAYERS, DSPARK_CSA_NUM_LAYERS, DSPARK_HCA_NUM_LAYERS,
    )

    runner = _runner()
    monkeypatch.setattr(
        runner, "_alloc_empty_stacked_tensor",
        lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
    )
    cache = runner._materialize_decode_device_cache()
    ratios = (0,) * (DSPARK_FWD_NUM_LAYERS - DSPARK_CSA_NUM_LAYERS - DSPARK_HCA_NUM_LAYERS)
    ratios += (4,) * DSPARK_CSA_NUM_LAYERS + (128,) * DSPARK_HCA_NUM_LAYERS
    groups = {g.name: g for g in build_dspark_cache_group_specs(DSPARK_FWD_NUM_LAYERS, ratios)}
    for name, tensor_names, rows in (
        ("cmp_c128", ("hca_cmp_kv",), 1),
        ("cmp_c4", ("csa_cmp_kv",), 32),
        ("idx", ("idx_kv_cache", "idx_kv_scale"), 32),
    ):
        group = groups[name]
        assert group.spec.token_capacity == 128
        assert group.max_blocks_per_seq * 128 >= 16384
        page_bytes = 0
        for tensor_name in tensor_names:
            tensor = cache[tensor_name]
            assert tensor.shape[2] == rows
            page_bytes += (
                len(group.layer_indices) * rows * tensor.shape[3] * tensor.shape[4]
                * torch.empty((), dtype=tensor.dtype).element_size()
            )
        assert group.spec.page_size_bytes == page_bytes


@pytest.mark.parametrize("max_seq_len", [16384, 16385, 1_048_576])
def test_long_context_compressed_pools_cover_the_configured_limit(max_seq_len):
    from pypto_serving.serving.memory.kv_cache import KvCacheManager

    specs = build_dspark_cache_group_specs(3, (0, 4, 128), max_seq_len=max_seq_len)
    manager = KvCacheManager(block_size=32, enable_prefix_cache=True)
    manager.init_groups(specs, max_batch_size=4)
    blocks = manager.ensure_group_blocks("long", max_seq_len, partition=0)
    for name in ("cmp_c128", "cmp_c4", "idx"):
        assert len(blocks[name]) == (max_seq_len + 127) // 128
    builder = DSparkCacheMetadataBuilder()
    position = (max_seq_len // 128) * 128 - 1
    table = builder.absolute_table(
        blocks["cmp_c128"], depth=runner_module.DSPARK_DECODE_HCA_CMP_TABLE_BLOCKS,
    )
    slot = builder.compressed_slot_mapping(
        torch.tensor([[position]]), table.unsqueeze(0), compress_ratio=128,
    )
    assert slot.item() == blocks["cmp_c128"][position // 128]


@pytest.mark.parametrize("chunk_tokens,decode_only", [(128, False), (8192, False), (2048, True)])
def test_fused_state_descriptors_match_prefill_rings_through_1m(chunk_tokens, decode_only):
    runner = _runner()
    runner._compiled.decode_full_fused = True
    runner._cache_group_specs = build_dspark_cache_group_specs(
        3, (0, 4, 128), max_prefill_tokens=chunk_tokens, decode_only=decode_only,
    )
    runner._cache_group_num_blocks = {name: 32768 for name in DSPARK_CACHE_GROUP_NAMES}
    blocks = {
        spec.name: list(range(spec.max_blocks_per_seq, 0, -1))
        for spec in runner._cache_group_specs
    }
    short_blocks = {spec.name: blocks[spec.name][:1] for spec in runner._cache_group_specs}
    batch = DecodeBatch(
        request_ids=["long-prefix", "short"],
        token_ids=torch.tensor([[10], [20]]), hidden_states=None,
        seq_lens=torch.tensor([1_048_568, 1], dtype=torch.int32),
        block_ids_by_group=[blocks, short_blocks], cache_partitions=[0, 0],
    )
    plan = runner._prepare_decode_plan(batch, buffer_slot=0)
    for name, descriptors, page_tokens in (
        ("hca_state", plan.group_hca_state_block_tables, 8),
        ("csa_state", plan.group_csa_state_block_tables, 2),
        ("csa_inner_state", plan.group_csa_inner_state_block_tables, 2),
    ):
        ring = blocks[name]
        assert descriptors.shape[-1] == len(ring)
        # Include the old fixed-table wrap, the actual ring wrap, and the 1M tail.
        positions = torch.tensor([519, 520, 2047, 2048, 8192, len(ring) * page_tokens, 1_048_575])
        expected = runner.cache_metadata.ring_slot_mapping(
            positions.unsqueeze(0), [ring], block_size=page_tokens,
        )[0]
        actual = descriptors[0, 0, (positions // page_tokens) % descriptors.shape[-1]]
        actual = actual.to(torch.int64) * page_tokens + positions % page_tokens
        torch.testing.assert_close(actual, expected)
        # A short request has not wrapped its ring and can share the descriptor width.
        assert descriptors[0, runner._compiled.layout.decode_local_batch, 0] == short_blocks[name][0]


@pytest.mark.parametrize("chunk_tokens", [1, 128, 512, 8192])
@pytest.mark.parametrize("chunk_start", [4096, 4097, 4127])
def test_prefill_ring_keeps_history_and_entire_chunk_disjoint(chunk_tokens, chunk_start):
    specs = build_dspark_cache_group_specs(3, (0, 4, 128), max_prefill_tokens=chunk_tokens)
    builder = DSparkCacheMetadataBuilder()
    for spec in specs:
        if spec.sliding_window is None:
            continue
        page_tokens = spec.spec.token_capacity
        table = builder.ring_table(
            range(spec.max_blocks_per_seq), depth=16384 // page_tokens,
        )
        positions = torch.arange(
            chunk_start - spec.sliding_window + 1, chunk_start + max(chunk_tokens, 8),
        )
        slots = builder.paged_slot_mapping(positions, table, block_size=page_tokens)
        assert bool((slots >= 0).all()), spec.name
        assert slots.unique().numel() == positions.numel(), spec.name


@pytest.mark.parametrize("cached_tokens", [128, 4096, 16384])
def test_cached_suffix_prefill_uses_absolute_positions_and_new_compressed_page(cached_tokens):
    max_position = max(8192, cached_tokens + 128)
    runner = _runner(max_position=max_position)
    runner._cache_group_num_blocks = {name: 1024 for name in DSPARK_CACHE_GROUP_NAMES}
    blocks = {
        "ori": [21, 22, 23, 24, 25, 26],
        "cmp_c128": list(range(cached_tokens // 128)) + [511],
        "cmp_c4": list(range(80, 81 + cached_tokens // 128)),
        "idx": list(range(160, 161 + cached_tokens // 128)),
        "hca_state": list(range(256)),
        "csa_state": list(range(260)),
        "csa_inner_state": list(range(260)),
    }
    batch = PrefillBatch(
        request_ids=["hit"], token_ids=torch.arange(128),
        input_embeddings=torch.ones((128, 4)), seq_lens=[cached_tokens + 128],
        prompt_lens=[cached_tokens + 128],
        chunk_lens=[128], chunk_offsets=[0], chunk_starts=[cached_tokens],
        block_ids_by_group=[blocks], cache_partitions=[2],
    )
    inputs = runner.prepare_prefill_inputs(
        SimpleNamespace(runtime=RuntimeConfig(max_seq_len=max_position)), batch,
    )
    assert inputs.position_ids_full[8].tolist() == list(range(cached_tokens, cached_tokens + 128))
    pages = blocks["cmp_c128"]
    assert inputs.block_tables["hca_cmp_block_table"][8, 0, :len(pages)].tolist() == pages
    mapping = inputs.slot_mappings["hca_cmp_slot_mapping_full"][8]
    assert bool((mapping[:127] == -1).all())
    assert mapping[127].item() == 511
    for name in ("csa_cmp_slot_mapping_full", "csa_idx_slot_mapping_full"):
        slots = inputs.slot_mappings[name][8]
        page = blocks["cmp_c4" if name.startswith("csa_cmp") else "idx"][-1]
        assert slots[3::4].tolist() == list(range(page * 32, (page + 1) * 32))
    for slots in inputs.slot_mappings.values():
        assert bool((slots[:8] == -1).all())
        assert bool((slots[12:] == -1).all())


@pytest.mark.parametrize("tail_tokens", [1, 127, 128])
def test_prefix_cache_drafter_seeding_requires_replayed_window(monkeypatch, tail_tokens):
    runner = _runner(speculative=True, max_position=8192)
    monkeypatch.setattr(runner, "_initialize_dspark_device_state", lambda state: None)
    state = runner._reserve_drafter_state("hit", group=2, prompt_len=0)
    # Rebuild the tail over multiple suffix chunks with absolute positions.
    for offset in range(0, tail_tokens, 32):
        count = min(32, tail_tokens - offset)
        runner._append_prefill_tail(
            state,
            torch.full((count, task_args_module.DSPARK_MAIN_HIDDEN_DIM), 3, dtype=torch.bfloat16),
            4096 + offset,
        )
    dispatches = []
    monkeypatch.setattr(
        runner, "_run_drafter_and_markov",
        lambda batch, context_rows: dispatches.append((batch, context_rows)),
    )
    if tail_tokens < 128:
        with pytest.raises(RuntimeError, match="complete prompt tail"):
            runner.finalize_prefill(["hit"], [42])
        assert not dispatches
        return

    runner.finalize_prefill(["hit"], [42])
    assert dispatches == [(4, 32)]
    assert state.prompt_len == state.committed_count == 4224
    assert len(state.pending_draft_tokens) == 7
    context = runner._drafter_context_staging[32]
    assert context["context_group_position_ids"][8].tolist() == list(range(4096, 4224))
    slots = context["context_group_slot_mapping"][8]
    assert bool((slots >= 0).all())


@pytest.mark.parametrize(
    "anchor,drafts,accepted,expected",
    [(504, 7, 3, 7), (505, 7, 1, 0), (64, 0, 1, 0)],
)
def test_fused_reclaim_reports_consumed_drafts(monkeypatch, anchor, drafts, accepted, expected):
    runner = _runner(speculative=True)
    state = runner._reserve_drafter_state("spec", group=0, prompt_len=64)
    state.committed_count = anchor
    state.pending_draft_tokens = list(range(drafts))
    layout = runner._compiled.layout
    counts = torch.zeros((layout.ranks, layout.decode_local_batch), dtype=torch.int32)
    counts[0, 0] = accepted
    tokens = torch.zeros((layout.ranks, layout.decode_local_batch, layout.decode_seq), dtype=torch.long)
    tokens[0, 0, :accepted] = torch.arange(accepted) + 100
    runner._dspark_state_buffers = [SimpleNamespace(accepted_counts=counts, accepted_token_ids=tokens)]
    inputs = SimpleNamespace(
        request_ids=("spec",), speculative_flags=(True,), owner_ranks=(0,), owner_rows=(0,), buffer_slot=0,
    )
    pending = runner_module._DSparkPendingDecode(
        dispatch=SimpleNamespace(wait=lambda: None), inputs=inputs, sampled_ids=torch.empty(0),
    )
    # Redrafting replaces the consumed drafts, including on a fallback step.
    # Metrics must use the pre-acceptance state and the actual position ceiling.
    def collect(rows, *, buffer_slot):
        state.pending_draft_tokens = list(range(7))

    monkeypatch.setattr(runner, "_collect_fused_decode_drafts", collect)
    result = runner.reclaim_prepared_decode(pending)
    assert result.accepted_token_ids == [list(range(100, 100 + accepted))]
    assert result.num_draft_tokens == [expected]
    assert state.committed_count == anchor + accepted


def test_run_decode_accepts_and_redrafts(monkeypatch) -> None:
    """Acceptance drives state updates and the next drafter context rows."""
    runner = _runner(speculative=True)
    layout = runner._compiled.layout
    state = runner._reserve_drafter_state("spec", group=0, prompt_len=32)
    state.pending_draft_tokens = [501, 502, 999, 504, 505, 506, 507]
    state.prompt_len = 64
    # The committed count is authoritative: prompt (64) minus one, i.e. the
    # verify step runs with its input token at position 63.
    state.committed_count = 63
    runner._compiled.decode = object()
    runner._compiled.drafter = object()
    runner._compiled.markov = object()
    runner._l3_shared_buffers_ready = True

    decode = DecodeBatch(
        request_ids=["spec"],
        token_ids=torch.tensor([[10]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([64], dtype=torch.int32),
        block_ids_by_group=_block_rows(1),
        cache_partitions=[0],
        allow_device_greedy_sampling=True,
    )

    dispatches: list[object] = []
    monkeypatch.setattr(
        runner,
        "_run_l3",
        lambda program, *args, config=None: dispatches.append(program),
    )
    # Stub the lazy device sources the dispatch-args build would resolve.
    monkeypatch.setattr(
        runner,
        "_alloc_zeroed_stacked_tensor",
        lambda name, shape, dtype, scope=None: torch.zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(runner, "_static_lm_head_weight_tensor", lambda: torch.zeros(1))
    monkeypatch.setattr(
        runner, "_materialize_embedding_device_weight", lambda: torch.zeros(1)
    )
    runner._drafter_host_weights = {
        name: torch.zeros(1)
        for name in (
            *task_args_module._DRAFTER_TENSOR_ORDER,
            *task_args_module._MARKOV_TENSOR_ORDER,
        )
    }
    runner._stacked_host_weights = {
        name: torch.zeros(1)
        for name in task_args_module._DECODE_TENSOR_ORDER
    }
    monkeypatch.setattr(runner, "_static_weight", lambda name: torch.zeros(1))
    monkeypatch.setattr(
        runner,
        "_device_cache_values",
        lambda: __import__("collections").defaultdict(lambda: torch.zeros(1)),
    )

    # The mocked kernel never writes its outputs: pre-stage the greedy
    # predictions the verify rows would have produced.
    main = [501, 502, 8, 9, 10, 11, 12, 13]
    sampled_slot = runner._decode_task_args[0].tensors["sampled_ids"]
    for offset, token in enumerate(main):
        sampled_slot[0, offset, 0] = token

    def fake_read(mirror, *, rows):
        assert mirror is runner._drafter_hidden_mirror
        return (
            torch.arange(rows * task_args_module.DSPARK_MAIN_HIDDEN_DIM, dtype=torch.float32)
            .reshape(1, rows, task_args_module.DSPARK_MAIN_HIDDEN_DIM)
            .to(torch.bfloat16)
            .expand(layout.ranks, -1, -1)
            .contiguous()
        )

    monkeypatch.setattr(runner, "_read_drafter_hidden", fake_read)
    fake_drafts = runner._markov_task_args.tensors["draft_token_ids"]
    fake_drafts[0, 0] = torch.arange(7, dtype=torch.int32) + 700

    result = runner.run_decode(SimpleNamespace(), decode)

    # Drafts [501, 502, 999, ...] match the first two predictions.
    assert result.accepted_token_ids == [[501, 502, 8]]
    assert result.num_draft_tokens == [7]
    assert state.matched_drafts == 2
    assert state.committed_count == 63 + 3
    assert state.pending_draft_tokens == [700, 701, 702, 703, 704, 705, 706]

    # The drafter row stages the committed window ending at the new anchor:
    # the verify step ran at position 63 (seq_len 64), accepted three tokens
    # (positions 63..65), so the next anchor is 63 + 3 - 1 = 65.
    tensors = runner._drafter_task_args.tensors
    context = runner._drafter_context_staging[32]
    selectors = {
        name: runner._packed_host_prefix(tensors[name], 4)
        for name in ("num_sampled", "anchor_positions")
    }
    assert selectors["num_sampled"][0, 0].item() == 1
    assert selectors["anchor_positions"][0, 0].item() == 63 + 3 - 1
    positions = context["context_group_position_ids"][0].tolist()
    assert positions[:3] == [63, 64, 65]
    summary = runner.dspark_speculation_summary()
    assert summary["verify_steps"] == 1.0
    assert summary["matched_drafts"] == 2.0

    state.pending_draft_tokens = []
    fallback = runner.run_decode(SimpleNamespace(), decode)
    assert fallback.num_draft_tokens == [0]
    assert len(fallback.accepted_token_ids[0]) == 1

    runner._compiled.num_speculative_tokens = 0
    plain = runner.run_decode(SimpleNamespace(), decode)
    assert plain.num_draft_tokens is None


def _dspark_signature(kernel_signature, phase, eplb):
    if phase == "drafter":
        return kernel_signature(task_args_module._DRAFTER_TENSOR_ORDER, inout=("kv_caches",),
                                outputs=("initial_hidden", "intermediate_hidden", "head_hidden"))

    extra = _EPLB_NAMES if eplb else ()
    outputs = ("eplb_load",) if eplb else ()
    if phase == "prefill":
        return kernel_signature(
            (*task_args_module._PREFILL_TENSOR_ORDER, *extra),
            inout=("x_hc", "kv_cache", "hca_cmp_kv", "csa_cmp_kv", "hca_compress_state", "csa_compress_state",
                   "csa_inner_compress_state", "idx_kv_cache", "idx_kv_scale", "attn_stage"),
            outputs=(*outputs, "o_proj_wo_a_full", "o_proj_wo_b_full", "x_mixed", "post_ffn", "comb_ffn",
                     "ffn_out", "dspark_target_hidden", "x_out", "logits", "sampled_ids"),
        )

    inout = ("raw_kv_pool", "csa_compress_state", "csa_inner_compress_state", "csa_cmp_kv",
             "csa_idx_kv_cache", "csa_idx_kv_scale", "hca_compress_state", "hca_cmp_kv",
             "x_ping", "x_pong", "x_attn_active", "x_moe_next")
    outputs = (*outputs, "hidden_workspace", "pre_hc_hidden_out", "x_out", "logits")
    if phase == "decode":
        return kernel_signature((*task_args_module._DECODE_TENSOR_ORDER, *extra), inout=inout,
                                outputs=(*outputs, "dspark_target_hidden", "sampled_ids"))

    return kernel_signature(
        (*_fused_legacy_names(), *extra),
        inout=(*inout, "dspark_target_hidden", "sampled_ids", "state_tokens", "state_meta",
               "draft_kv_caches"),
        outputs=(*outputs, "accepted_token_ids", "accepted_counts", "draft_initial_hidden",
                 "draft_intermediate_hidden", "draft_head_hidden", "draft_draft_token_ids",
                 "draft_confidence_probs"),
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_submit_l3_uses_eplb_parameter_names(monkeypatch, phase):
    runner = _runner()
    spec = SimpleNamespace(param_names=("tokens", "eplb_control", "weights", "sampled_ids", "eplb_load"))
    setattr(runner._compiled, phase, spec)
    runner._eplb = Mock()
    compiled_dispatch = object()
    monkeypatch.setattr(L3DispatchMixin, "_submit_l3", Mock(return_value=compiled_dispatch))
    eplb_load = torch.zeros((4, 1, 16), dtype=torch.int32)
    eplb_control = torch.zeros((4, 2), dtype=torch.int32)
    aligned_args = (torch.zeros(4), eplb_control, torch.zeros(4), torch.zeros(4), eplb_load)

    assert runner._submit_l3(spec, *aligned_args) is compiled_dispatch

    runner._eplb.begin.assert_called_once()
    (actual_phase, actual_load, actual_control), kwargs = runner._eplb.begin.call_args
    assert actual_phase == phase
    assert actual_load is eplb_load
    assert actual_control is eplb_control
    assert kwargs == {"record": True}


@pytest.mark.parametrize("eplb", [False, True])
@pytest.mark.parametrize("phase", ["prefill", "async_prefill", "decode", "fused", "drafter"])
def test_dspark_kernel_dispatch_signature(kernel_signature, monkeypatch, phase, eplb):
    asynchronous = phase == "async_prefill"
    if asynchronous:
        phase = "prefill"
    fused = phase == "fused"
    runner = _runner(speculative=fused or phase == "drafter", eplb=eplb)
    runner._compiled.decode_full_fused = fused
    if fused:
        # Select the one-L2 target's TaskArgs even for the non-EPLB case.
        runner._decode_task_args = [task_args_module.decode_task_args(runner)]
    names = _dspark_signature(kernel_signature, phase, eplb)
    spec = SimpleNamespace(param_names=names)
    setattr(runner._compiled, "decode" if fused else phase, spec)
    expected = dict(zip(names, names))
    if phase != "drafter":
        expected.update(runner._default_grammar_args)

    class Dispatched(Exception):
        pass

    def dispatch(program, *args, **kwargs):
        assert program is spec
        assert args == tuple(expected[name] for name in names)
        raise Dispatched

    monkeypatch.setattr(runner, "_run_l3", dispatch)
    monkeypatch.setattr(runner, "_submit_l3", dispatch)
    inputs = SimpleNamespace(buffer_slot=0, dispatch_args=None)
    batch = _packed_prefill_batch()
    batch.allow_device_greedy_sampling = True
    with pytest.raises(Dispatched):
        if phase == "prefill":
            runner._ensure_l3_shared_buffers = lambda model: None
            runner._prefill_dispatch_args = lambda *args, **kwargs: runner._prefill_task_args.names
            model = SimpleNamespace(runtime=RuntimeConfig(max_seq_len=512))
            if asynchronous:
                batch.prompt_lens = [length + 1 for length in batch.seq_lens]
                runner._compiled.prefill_async = True
                runner._prefill_task_arg_slots = [runner._prefill_task_args]
                prepared = runner.prepare_prefill(model, batch, buffer_slot=0)
                runner.dispatch_prepared_prefill(model, batch, prepared)
            else:
                runner.run_prefill(model, batch)
        elif phase == "drafter":
            runner._compiled.markov = object()
            runner._drafter_dispatch_args = lambda *args, **kwargs: runner._drafter_task_args.names
            runner._run_drafter_and_markov(1, 1)
        else:
            ta = runner._decode_task_args[0]
            monkeypatch.setattr(ta, "build", lambda: ta.names)
            if fused:
                runner._fused_drafter_batch = 1
                runner._drafter_dispatch_args = lambda *args, **kwargs: tuple(
                    f"draft_{name}" for name in runner._drafter_task_args.names
                )
                runner._markov_dispatch_args = lambda *args, **kwargs: tuple(
                    f"draft_{name}" for name in runner._markov_task_args.names
                )
                runner._fused_decode_device_state_args = lambda slot: runner_module._FUSED_STATE_NAMES
                runner._fused_decode_prepare_args = lambda slot: runner_module._FUSED_PREPARE_NAMES
                runner._launch_fused_decode(batch, inputs)
            else:
                runner._execute_decode(batch, inputs)


@pytest.mark.parametrize("migrated", [False, True])
def test_integrated_drafter_binds_markov_and_state_tail(migrated):
    runner = _runner(speculative=True)
    runner._compiled.draft_device_state_fused = True
    drafter = runner._drafter_task_args.names
    markov = runner._markov_task_args.names
    markov_only = tuple(name for name in markov if name not in drafter)
    state = ("state_slot_ids", "state_generations", "state_tokens", "state_meta")
    names = (*drafter, *markov_only, *state)
    if migrated:
        inout = {"kv_caches", "state_tokens", "state_meta"}
        outputs = {"initial_hidden", "intermediate_hidden", "head_hidden",
                   "draft_token_ids", "confidence_probs"}
        names = tuple(sorted(names, key=lambda name: 2 if name in outputs else int(name in inout)))
    runner._compiled.drafter = SimpleNamespace(param_names=names)
    runner._drafter_dispatch_args = lambda *args, **kwargs: drafter
    runner._markov_dispatch_args = lambda *args, **kwargs: markov
    runner._dspark_state_buffers = [SimpleNamespace(state_slot_ids=state[0], state_generations=state[1])]
    runner._stage_dspark_draft_commit = lambda *args: None
    runner._materialize_dspark_device_state_tokens = lambda: state[2]
    runner._materialize_dspark_device_state_meta = lambda: state[3]
    calls = []
    runner._run_l3 = lambda program, *args, **kwargs: calls.append(args)
    runner._run_drafter_and_markov(1, 1, rows_by_rank=[])
    assert calls == [names]


class _HcCopyBuffer:
    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.data = bytearray(nbytes)
        self.released = False

    def host_view(self):
        return memoryview(self.data)


class _HcCopyBackend:
    def __init__(self):
        self.sources = []
        self.copies = []

    def create_buffer(self, nbytes):
        buffer = _HcCopyBuffer(nbytes)
        self.sources.append(buffer)
        return buffer

    def release_buffer(self, buffer):
        buffer.released = True

    def copy_to(self, dest, source, *, dst_offset, src_offset, nbytes):
        dest.data[dst_offset:dst_offset + nbytes] = source.data[src_offset:src_offset + nbytes]
        self.copies.append((dest, dst_offset, src_offset, nbytes))


def _hc_copy_worker(monkeypatch, *, rows=32, hidden=16, ranks=16):
    from pypto_serving.model.deepseek_dspark.persistent_hc_worker import PersistentHcWorker

    worker = PersistentHcWorker.__new__(PersistentHcWorker)
    worker._closed = True
    worker._w = _HcCopyBackend()
    monkeypatch.setattr(worker, "_require_open", lambda operation: None)
    buffers = [_HcCopyBuffer(rows * 4 * hidden * torch.float32.itemsize) for _ in range(ranks)]
    worker_ids = tuple(range(16, 16 + ranks))
    monkeypatch.setattr(worker, "_device_buffer", lambda ptr, worker_id, operation: (
        buffers[worker_ids.index(worker_id)] if ptr == worker_ids.index(worker_id) else None
    ))
    device = SimpleNamespace(shards=[SimpleNamespace(data_ptr=i) for i in range(ranks)], worker_ids=worker_ids)
    return worker, device, buffers


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_prefill_local_hc_upload_covers_dynamic_padding_and_rank_ownership(monkeypatch, tp):
    from pypto_serving.model.deepseek_dspark.prefill_staging import PrefillLocalHcSlot

    ranks, maximum, hidden = 4 * tp, 32, 16
    worker, device, buffers = _hc_copy_worker(monkeypatch, ranks=ranks, rows=maximum, hidden=hidden)
    slot = PrefillLocalHcSlot((ranks, maximum // tp, 4, hidden), tp)
    slot.bind(worker)
    slot.bind(worker)
    assert len(worker._w.sources) == 1
    cases = [(32, (32, 17, 0, 31)), (8, (8, 0, 7, 3)), (32, (19, 32, 1, 0)),
             (16, (0, 0, 0, 0)), (32, (29, 27, 32, 5))]
    for index, (rows, lengths) in enumerate(cases):
        groups, offsets, embeddings = [], [], []
        reference = torch.zeros(ranks, rows, 4, hidden, dtype=torch.float32)
        for group, length in enumerate(lengths):
            split = length // 2
            for first, last in ((0, split), (split, length)):
                if first == last:
                    continue
                embedding = (torch.arange((last - first) * hidden).view(last - first, hidden)
                             + group * 100 + index).to(torch.bfloat16)
                groups.append(group)
                offsets.append(first)
                embeddings.append(embedding)
                reference[group * tp:(group + 1) * tp, first:last].copy_(embedding.unsqueeze(1))
        for buffer in buffers:
            buffer.data[:] = b"\x7f" * buffer.nbytes
        slot.stage(rows, lengths, tuple(groups), tuple(offsets), tuple(embeddings))
        slot.upload(worker, device, rows)
        local = rows // tp
        row_bytes = 4 * hidden * torch.float32.itemsize
        for rank, buffer in enumerate(buffers):
            first = (rank % tp) * local
            actual = torch.frombuffer(buffer.data, dtype=torch.float32).view(maximum, 4, hidden)
            assert torch.equal(actual[first:first + local], reference[rank, first:first + local])
            assert buffer.data[:first * row_bytes] == b"\x7f" * (first * row_bytes)
            stop = (first + local) * row_bytes
            assert buffer.data[stop:] == b"\x7f" * (buffer.nbytes - stop)
    slot.close(worker)
    assert slot.storage is None and slot.source is None
    assert worker._w.sources[0].released


@pytest.mark.parametrize("dst_offset,src_offset,nbytes", [(-1, 0, 4), (0, -1, 4), (0, 0, 0),
                                                          (2047, 0, 4), (0, 15, 4)])
def test_hc_copy_source_rejects_invalid_ranges(monkeypatch, dst_offset, src_offset, nbytes):
    worker, device, buffers = _hc_copy_worker(monkeypatch, rows=8, hidden=16, ranks=1)
    source = worker.allocate_host_copy_source(16)
    with pytest.raises(ValueError):
        worker.upload_host_copy_source(0, source, nbytes, dst_offset=dst_offset,
                                       src_offset=src_offset, worker_id=device.worker_ids[0])
    assert worker._w.copies == []
    worker.release_host_copy_source(source)


def test_hc_copy_source_tracks_worker_generation_and_active_uploads(monkeypatch):
    worker, device, buffers = _hc_copy_worker(monkeypatch, ranks=1)
    source = worker.allocate_host_copy_source(16)
    backend = worker._w
    worker._w = _HcCopyBackend()
    with pytest.raises(ValueError, match="different worker generation"):
        source._check_owner(worker)
    worker._w = backend
    with source._borrow(worker, 0, 16):
        with pytest.raises(RuntimeError, match="still being uploaded"):
            worker.release_host_copy_source(source)
    worker.release_host_copy_source(source)
    worker.release_host_copy_source(source)
    with pytest.raises(ValueError, match="released"):
        source.host_view()


def test_prefill_local_hc_drains_other_copies_after_one_copy_fails(monkeypatch):
    from pypto_serving.model.deepseek_dspark.prefill_staging import PrefillLocalHcSlot

    worker, device, buffers = _hc_copy_worker(monkeypatch)
    slot = PrefillLocalHcSlot((16, 8, 4, 16), 4)
    slot.bind(worker)
    slot.stage(32, (0, 0, 0, 0), (), (), ())
    original = worker._w.copy_to

    def copy(dest, source, **kwargs):
        if dest is buffers[0]:
            raise RuntimeError("copy failed")
        original(dest, source, **kwargs)

    monkeypatch.setattr(worker._w, "copy_to", copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        slot.upload(worker, device, 32)
    assert len(worker._w.copies) == 15
    assert slot.source._active == 0
    slot.close(worker)
    assert worker._w.sources[0].released


@pytest.mark.parametrize("legacy", [False, True])
def test_prefill_input_abi_selects_resident_hc_without_changing_compact_embedding(legacy):
    from pypto_serving.model.common.runner.buffer_set import Placement

    template = _runner()
    names = tuple(n for n in task_args_module._PREFILL_TENSOR_ORDER if not legacy or n != "embedding")
    compiled = replace(template._compiled, prefill=SimpleNamespace(param_names=names))
    runner = DSparkModelRunner(compiled=compiled)
    assert runner._prefill_local_hc_upload is legacy
    args = task_args_module.prefill_task_args(runner, resident_hc=runner._prefill_local_hc_upload)
    assert args.names == names
    slots = {slot.name: slot for slot in args._slots}
    if legacy:
        assert "embedding" not in slots
        assert slots["x_hc"].placement is Placement.DEVICE_RESIDENT
        assert slots["x_hc"].dtype is torch.float32
    else:
        assert "x_hc" not in slots
        assert slots["embedding"].placement is Placement.HOST_SHARED
        assert slots["embedding"].dtype is torch.bfloat16


@pytest.mark.parametrize("legacy", [False, True])
def test_prefill_hc_upload_precedes_submit_and_tail_capture_fences_reuse(monkeypatch, legacy):
    runner = _runner()
    runner._prefill_local_hc_upload = legacy
    runner._compiled.prefill_async = True
    runner._compiled.prefill = SimpleNamespace(param_names=("x_hc",))
    runner._compiled.prefill_capture = object()
    inputs = SimpleNamespace(physical_tokens=8, actual_tokens=(8,), query_start_loc=torch.zeros(16, 2),
                             request_ids=(), sampled_slots=(), source_tail_capture=False)
    plan = runner_module.DSparkPreparedPrefillPlan(
        buffer_slot=0, inputs=inputs, request_ids=(), chunk_starts=(), chunk_lens=(), prompt_lens=(),
        token_ids=torch.empty(0), groups=(), blocks=(),
    )
    events = []
    args = task_args_module.TaskArgs()
    args.add_arg("x_hc", 0)
    args.tensors.update(x_hc=object(), sampled_ids=torch.zeros(16, 2, 16))
    if legacy:
        runner._prefill_local_hc_slots[args] = SimpleNamespace(upload=lambda *args: events.append("upload"))
    runner._prefill_task_arg_slots = [args]
    for name in ("_wait_for_pending_prefill_dispatches", "_wait_for_pending_decode_dispatches",
                 "_ensure_l3_shared_buffers", "_grant_prefill_generations", "_stage_prefill_capture_descriptors",
                 "_trace_prefill_chunk"):
        monkeypatch.setattr(runner, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_bind_prepared_prefill", lambda *args: inputs)
    monkeypatch.setattr(runner, "_prefill_dispatch_args", lambda *args, **kwargs: (0,))
    monkeypatch.setattr(runner, "_grammar_dispatch_args", lambda args, *rest, **kwargs: args)
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: object())
    dispatch = SimpleNamespace(wait=lambda: events.append("wait"))
    monkeypatch.setattr(runner, "_submit_l3", lambda *args, **kwargs: events.append("submit") or dispatch)
    monkeypatch.setattr(runner, "_capture_prefill_tails", lambda *args, **kwargs: events.append("capture"))
    batch = SimpleNamespace(has_terminal_chunk=False, constraint_states=(), stop_token_masks=())
    pending = runner.dispatch_prepared_prefill(SimpleNamespace(), batch, plan)
    assert events == (["upload", "submit"] if legacy else ["submit"])
    assert (pending.capture_done is not None) is legacy
    runner.reclaim_prepared_prefill(pending)
    assert events[-2:] == ["wait", "capture"]
    if legacy:
        assert pending.capture_done.done()


def test_prefill_hc_sources_close_before_the_worker(monkeypatch):
    from pypto_serving.model.deepseek_dspark.prefill_staging import PrefillLocalHcSlot

    runner = _runner()
    worker, device, buffers = _hc_copy_worker(monkeypatch)
    slot = PrefillLocalHcSlot((16, 8, 4, 16), 4)
    slot.bind(worker)
    runner._l3_worker = worker
    runner._prefill_local_hc_slots[runner._prefill_task_args] = slot
    monkeypatch.setattr(worker, "close", lambda: None if worker._w.sources[0].released else pytest.fail(
        "worker closed before its HC source"))
    runner.close()
    assert runner._l3_worker is None and runner._prefill_local_hc_slots == {}
    assert slot.storage is None and slot.source is None
