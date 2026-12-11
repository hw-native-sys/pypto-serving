# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4 MoE offload from CLI planning through Host windows and L3 dispatch."""

import json
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from pypto_serving.cli.main import build_parser, build_serving_engine_config
from pypto_serving.config.types import DecodeBatch
from pypto_serving.model.common.compiler.l3_callable import L3Callable
from pypto_serving.model.deepseek import npu_executor, npu_runner as npu, task_args, weight_loader
from pypto_serving.model.deepseek.offload import config, ir_pass
from pypto_serving.model.deepseek.offload.config import EXPERT_SLOT_NAMES, ROUTED_FIELDS, ExpertOffloadPlan
from pypto_serving.model.deepseek.offload.expert_pool import ExpertCache, ExpertPool
from pypto_serving.model.deepseek.offload.runner import DeepSeekV4OffloadRunner
from pypto_serving.model.deepseek.offload.weight_stream import open_window_sources
from tests.unit.model.deepseek import test_model_components as helpers
from tests.unit.model.deepseek.test_weight_sidecar_parity import _write_sidecar

_SLOT_BYTES = 3 * 2048 * 4096 + (2 * 2048 + 4096) * 4
_PLAN = ExpertOffloadPlan(ranks=2, layers=2, local_experts=2, slots=3)


def _engine(tmp_path, ep=2, slots=0, budget=0, model_type="deepseek_v4", mtp=0):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": model_type, "num_hidden_layers": 3, "compress_ratios": [0, 4, 128],
        "quantization_config": {"quant_method": "compressed-tensors"},
    }))
    return build_serving_engine_config(build_parser().parse_args([
        "--model", str(tmp_path), "--devices", ",".join(map(str, range(ep))), "--ep", str(ep),
        "--dp", str(ep), "--tp", "1", "--moe-offload-expert-slots", str(slots),
        "--moe-offload-cache-bytes", str(budget), "--num-speculative-tokens", str(mtp),
    ]))


def test_capacity_bounds_and_byte_rounding(tmp_path):
    assert _PLAN.slot_bytes == _SLOT_BYTES
    for slots in (128, 384):  # One layer through all three layers on EP2.
        budget = (slots + 1) * _SLOT_BYTES - 1
        assert _engine(tmp_path, slots=slots).executor_kwargs["moe_offload_expert_slots"] == slots
        assert _engine(tmp_path, budget=budget).executor_kwargs["moe_offload_expert_slots"] == slots


@pytest.mark.parametrize("options, message", [
    (dict(slots=128, budget=1), "mutually exclusive"), (dict(slots=127), "slot count"),
    (dict(slots=128, mtp=1), "only supported"), (dict(slots=128, model_type="qwen3"), "only supported"),
    (dict(slots=128, ep=3), "2, 4, or 8"),
])
def test_invalid_offload_options(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        _engine(tmp_path, **options)


def test_resident_isolation():
    subprocess.run([sys.executable, "-c", """
import sys
from pypto_serving.model.deepseek import npu_executor, task_args, weight_spec
import pypto_serving.model.deepseek_dspark.weight_loader
assert not any(name.startswith("pypto_serving.model.deepseek.offload") for name in sys.modules)
"""], check=True)
    for depth in (0, 1):
        runner = helpers._TaskArgsStubRunner(num_speculative_tokens=depth)
        assert task_args.prefill_task_args(runner, 4096, 129280).names == task_args._PREFILL_FWD_TENSOR_ORDER
        assert task_args.decode_task_args(runner, 4096, 129280).names == task_args._DECODE_FWD_TENSOR_ORDER


@pytest.mark.parametrize("ep,slots", [(2, 128), (8, 0)])
def test_executor_compiles_active_phases(tmp_path, monkeypatch, ep, slots):
    engine = _engine(tmp_path, ep, slots)
    executor = npu_executor.DeepSeekV4PyptoExecutor(device_ids=engine.device_ids, **engine.executor_kwargs)
    model = helpers._runtime_model_for_embeddings()
    model.config = replace(model.config, hidden_size=4096, vocab_size=129280)
    model.extra.update(family="deepseek_v4", checkpoint_format="w8a8-compressed-tensors",
                       compress_ratios=helpers._deepseek_flash_compress_ratios(), model_dir="", weight_map={})
    monkeypatch.setattr(npu_executor, "DeepSeekV4WeightStore", Mock())
    modules = {k: Mock() for k in ("config", "utils", "prefill_fwd", "decode_fwd", "expert_cache")}
    executor._load_kernel_modules = Mock(return_value=modules)
    executor._build_rope_tables = Mock(return_value=(None, None))
    executor._compile_l3_callable = resident = Mock()
    with patch.object(ir_pass, "compile_offload_callable") as offload, \
            patch.object(ir_pass, "require_offload_capabilities") as check:
        compiled = executor._compile_model(model)
    assert (compiled.layout.ranks, compiled.lm_head_tp) == (ep, min(ep, 4))
    assert check.call_count == (1 if slots else 0) and not (resident if slots else offload).called
    if slots:
        assert compiled.expert_cache.state_shape is modules["expert_cache"].expert_cache_shape.return_value
        compiled.expert_cache.initialize()
        modules["expert_cache"].initial_expert_cache.assert_called_once_with(slots, 43, 128)
        for c in offload.call_args_list:
            assert c.kwargs["expert_cache"] is compiled.expert_cache and c.kwargs["plan"] is compiled.offload
    assert [c.args for c in (offload if slots else resident).call_args_list] == [
        ("deepseek_v4_prefill", modules["prefill_fwd"].l3_prefill_fwd),
        ("deepseek_v4_decode", modules["decode_fwd"].l3_decode_fwd),
    ]


@pytest.fixture
def runner(request):
    ep = getattr(request, "param", 2)
    compiled = npu.DeepSeekV4CompiledKernels(
        layout=replace(npu.deepseek_v4_decode_layout(0), ranks=ep),
        model_dir="", kernel_dir="", weight_map={}, weight_store=None, kernel_contract=None,
        compress_ratios=(0, 0), layer_plan=(SimpleNamespace(compress_ratio=0),) * 2, num_hash_layers=2,
        decode=L3Callable(object(), "decode"), n_routed_experts=4, offload=_PLAN if ep == 2 else None,
        expert_cache=ExpertCache((5, 6), lambda: torch.zeros(5, 6, dtype=torch.int32)) if ep == 2 else None,
    )
    cls = DeepSeekV4OffloadRunner if ep == 2 else npu.DeepSeekV4ModelRunner
    with closing(cls(compiled=compiled)) as runner:
        yield runner


@pytest.mark.parametrize("runner", [2, 8], indirect=True, ids=["ep2-offload", "ep8-resident"])
def test_async_ar_multi_request_per_rank(runner):
    model = helpers._runtime_model_for_embeddings()
    runner.init_kv_cache("dsv4", model.config, model.runtime)
    runner._cache_group_num_blocks = npu.deepseek_v4_cache_blocks_for_slots(runner._cache_group_specs, 8)
    batch = DecodeBatch(["a", "b"], torch.ones(2, 1, dtype=torch.long), None, torch.tensor([1, 1]),
                        block_ids_by_group=helpers._grouped_cache_rows(2), cache_partitions=[0, 0])
    if runner._compiled.offload is None:
        with pytest.raises(ValueError, match="at most one request per DP rank"):
            runner.prepare_decode(model, batch, buffer_slot=0)
        return
    prepared = runner.prepare_decode(model, batch, buffer_slot=0)
    assert prepared.local_rows == (0, 1) and prepared.num_tokens_per_owner.tolist() == [2, 0]
    assert prepared.logit_row_indices[0, :2].tolist() == [0, 1]
    assert prepared.block_table[0, 0, 0] != prepared.block_table[0, 1, 0]


@pytest.fixture
def tiny_weights(deepseek_checkpoint, monkeypatch):
    checkpoint = deepseek_checkpoint(compress_ratios=(0, 0), num_hash_layers=2)
    packed = checkpoint.load_stacked().tensors
    fields = tuple(replace(f, tail_shape=tuple(packed[f.name].shape[2:]))
                   for f in config.DEEPSEEK_V4_EXPERT_FIELDS)
    monkeypatch.setattr(config, "DEEPSEEK_V4_EXPERT_FIELDS", fields)
    path = checkpoint.model_dir / "experts.safetensors"
    _write_sidecar(checkpoint, packed, path)
    with path.open("rb") as sidecar:
        return checkpoint.store(), weight_loader._map_shared_prepacked_tensors(sidecar.fileno(), packed)


def test_window_sources_stream_and_sidecar(tiny_weights):
    store, packed = tiny_weights
    data = packed["routed_w1"][0].numpy().tobytes()
    with pytest.raises(RuntimeError, match="domain failed"), open_window_sources(store, _PLAN, {}) as sources:
        stream, offset = sources["routed_w1"][0], len(data) // 2 - 3
        stream.seek(offset)
        assert stream.read(9) == data[offset:offset + 9]
        raise RuntimeError("domain failed")
    assert all(s.closed for shards in sources.values() for s in shards)
    with open_window_sources(store, _PLAN, packed) as windows:
        for name in ROUTED_FIELDS:
            assert [s.data_ptr() for s in windows[name]] == [s.data_ptr() for s in packed[name]]
    packed["routed_w1"] = packed["routed_w1"].float()
    with pytest.raises(ValueError, match="routed_w1"), open_window_sources(store, _PLAN, packed):
        pytest.fail("invalid sidecar accepted")


@pytest.fixture
def worker():
    return Mock(alloc_tensor=Mock(side_effect=helpers._task_args_alloc_worker().alloc_tensor),
                alloc_stacked_tensor=lambda t: SimpleNamespace(full_shape=tuple(t.shape), data=t),
                copy_stacked_from=lambda handle, dst: dst.copy_(handle.data))


def test_expert_pool_lifecycle_and_rollback(worker, tiny_weights):
    with pytest.raises(ValueError, match="int32 state table"):
        ExpertCache((5, 6), lambda: torch.zeros(5, 6)).initial_state()
    state = torch.full((5, 6), 100, dtype=torch.int32)
    state[1:4, 4:6] = torch.tensor([[-1, -2], [1, 2], [3, 5]])
    store, packed = tiny_weights
    with open_window_sources(store, _PLAN, packed) as windows:
        pool = ExpertPool(worker, _PLAN, windows, state)
        args = worker.create_comm_domain.call_args.kwargs
        assert (args["members"], args["memory_source"], args["workspace_engines"]) == ((0, 1), "host", ())
        assert args["window_sources"] is windows and tuple(pool.slots) == EXPERT_SLOT_NAMES
        for field in config.DEEPSEEK_V4_EXPERT_FIELDS:
            assert pool.slots[field.slot_name].full_shape == (2, *field.shape_for(3))
        stats = pool.stats()["ranks"][0]
        assert (stats["hits"], stats["misses"]) == (2**32 + 3, 2**32 + 5)
        assert stats["slot_copy_bytes"] == (2**32 + 5) * _PLAN.slot_bytes
        pool.close()
        freed = worker.free_stacked_tensor
        assert freed.call_args_list == [call(slot) for slot in reversed(pool.slots.values())]
        worker.create_comm_domain.return_value.release.assert_called_once_with()
        worker.reset_mock()
        shards, partial = pool.slots["slot_w1"].shards, pool.slots["slot_w1_scale"].shards[0]
        worker.alloc_tensor.side_effect = [*shards, partial, MemoryError("HBM full")]
        with pytest.raises(MemoryError, match="HBM full"):
            ExpertPool(worker, _PLAN, windows, state)
        worker.free_tensor.assert_called_once_with(partial, worker_id=0)
        assert freed.call_count == 1 and freed.call_args.args[0].shards == shards
        worker.create_comm_domain.return_value.release.assert_called_once_with()


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_runner_materialize_and_task_args_binding(runner, worker, tiny_weights, monkeypatch, warm):
    compiled = runner._compiled
    compiled.weight_store, packed = tiny_weights
    compiled.prepacked_layer_weights = weight_loader.DeepSeekV4StackedLayerWeights(packed) if warm else None
    group = runner._retain_stacked_host_weights(runner.load_stacked_layer_weights()).tensors
    assert all((name in group) == warm for name in ROUTED_FIELDS)
    monkeypatch.setattr("pypto.runtime.DistributedWorker", Mock(return_value=worker))
    shm = SimpleNamespace(f_bavail=0, f_frsize=1)
    monkeypatch.setattr("os.statvfs", lambda path: shm)
    with pytest.raises(RuntimeError, match="/dev/shm"):
        runner._materialize_resident_weights()
    assert runner._l3_worker is None
    shm.f_bavail = 8 * _PLAN.slot_bytes

    stub = helpers._TaskArgsStubRunner(layout=compiled.layout)
    stub._compiled, stub._require_expert_pool = compiled, runner._require_expert_pool
    stub._static_lm_head_weight_tensor = lambda: torch.ones(2, 8, 1)
    phases = (task_args.prefill_task_args(stub, 1, 8), task_args.decode_task_args(stub, 1, 8))
    for ta in phases:
        ta.allocate_host_shared(None)
        ta.allocate_device(worker, None)
        with pytest.raises(RuntimeError, match="pool is unavailable"):
            ta.build()

    def map_domain(*, window_sources, **kwargs):
        for name in ROUTED_FIELDS:
            for source, shard in zip(window_sources[name], packed[name], strict=True):
                actual = source.numpy().tobytes() if warm else source.read()
                assert actual == shard.numpy().tobytes()
        return Mock(tensor=handles.__getitem__)

    handles = {name: object() for name in ROUTED_FIELDS}
    worker.create_comm_domain.side_effect = map_domain
    runner._materialize_resident_weights()
    pool = runner._expert_pool
    assert pool.routed_weights == handles and len(handles | pool.slots) == 13
    assert runner._stacked_device_weights.keys() == group.keys() - set(ROUTED_FIELDS)
    assert runner._stacked_host_weights is compiled.prepacked_layer_weights is None
    for ta in phases:
        bound = dict(zip(ta.names, ta.build(), strict=True))
        assert all(bound[name] is handle for name, handle in (handles | pool.slots).items())


def test_runner_failure_retire_and_close_order(runner, worker):
    runner._l3_worker, runner._expert_pool = worker, worker.pool
    worker.pool.stats.side_effect = RuntimeError("stats failed")
    with pytest.raises(RuntimeError, match="stats failed"):
        runner.expert_offload_stats()
    runner._run_l3(runner._compiled.decode)
    worker.run.side_effect = RuntimeError("dispatch failed")
    with pytest.raises(RuntimeError, match="dispatch failed"):
        runner._run_l3(runner._compiled.decode)
    for operation in (lambda: runner._run_l3(runner._compiled.decode), runner.expert_offload_stats):
        with pytest.raises(RuntimeError, match="recreate the worker"):
            operation()
    worker.pool.close.side_effect = RuntimeError("pool failed")
    with pytest.raises(RuntimeError, match="pool failed"):
        runner.close()
    assert worker.mock_calls[-2:] == [call.pool.close(), call.close()]
