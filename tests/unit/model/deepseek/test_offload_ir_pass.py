# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-free tests of the expert cache ABI and specialized function import."""

import sys
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pypto import ir, passes

from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.deepseek.npu_executor import DeepSeekV4PyptoExecutor, deepseek_v4_decode_layout
from pypto_serving.model.deepseek.offload import config, ir_pass
from pypto_serving.model.deepseek.offload.config import EXPERT_SLOT_NAMES, ExpertOffloadPlan
from pypto_serving.model.deepseek.offload.expert_pool import ExpertCache
from pypto_serving.model.deepseek.offload.ir_pass import parameter, parameter_index


def _calls(fn, *, unconditional=False):
    class Inspect(ir.IRVisitor):
        def visit_call(self, op):
            calls.append(op)
            ir.IRVisitor.visit_call(Inspect(), op)  # Nested calls need a fresh visitor.

        def visit_if_stmt(self, op):
            if not unconditional:
                super().visit_if_stmt(op)

    calls = []
    Inspect().visit_stmt(fn.body)
    return calls


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_specialize_real_kernel_graph(monkeypatch, phase, ranks):
    monkeypatch.setenv("PYPTO_GOLDEN_NUM_THREADS", str(torch.get_num_threads()))
    entry = f"l3_{phase}_fwd"
    plan = ExpertOffloadPlan(ranks, 43, 256 // ranks, 256 // ranks + 1)
    executor = DeepSeekV4PyptoExecutor(device_ids=range(ranks), moe_offload_expert_slots=plan.slots)
    ar = replace(deepseek_v4_decode_layout(0), ranks=ranks)
    modules = executor._load_kernel_modules(ar, experts_per_rank=plan.local_experts, lm_head_tp=min(ranks, 4))
    module, moe = modules[f"{phase}_fwd"], modules[f"{phase}_moe"]
    cache = ExpertCache.from_module(modules["expert_cache"], plan)
    layout = module.CP_MOE_LAYOUT if phase == "prefill" else None
    with ir_pass._resident_dependencies(phase, moe):
        resident = getattr(module, entry).specialize()
    assert resident.get_function("moe__2") is None
    rewrite = partial(ir_pass.rewrite_expert_offload, resident, phase, moe_module=moe,
                      expert_cache=cache, prefill_moe_layout=layout)
    for delta in (-1, 1):
        with pytest.raises(ValueError, match="requires exactly"):
            rewrite(replace(plan, layers=plan.layers + delta))
    graph = rewrite(plan)
    calls = {fn.name: _calls(fn) for fn in graph.functions.values()}
    host, leaf = graph.get_function(entry), graph.get_function("prefill_moe" if layout else "moe")
    kernel = graph.get_function(leaf.body.value[0].op.name)

    private = (("prefill_moe_dispatch", "prefill_moe_combine", "prefill_expert_grouped") if layout
               else ("dispatch", "combine", "expert_routed_scatter"))
    assert all(resident.get_function(name) and name not in calls for name in private)
    assert ({"hc_pre_gates", "hc_post_prefill"} if layout else {"_hc_pre", "_hc_post"}) <= calls.keys()
    pending, reachable = {kernel.name}, set()
    while pending:
        name = pending.pop()
        assert name.startswith("__offload_")
        reachable.add(name)
        pending |= {c.op.name for c in calls[name] if isinstance(c.op, ir.GlobalVar)} - reachable
    helpers = {"plan_experts", "finish_slots", "supply_experts" if layout else "copy_expert_slot"}
    assert {"__offload_" + name for name in helpers} <= reachable

    windows = {p.name_hint: p.type for p in host.params if isinstance(p.type, ir.DistributedTensorType)}
    assert len(windows) == 6
    for field in config.DEEPSEEK_V4_EXPERT_FIELDS:
        ty = windows[field.name]
        assert tuple(d.value for d in ty.shape) == field.flat_shape_for(plan.layers * plan.local_experts)
        assert ty.dtype == getattr(ir.DataType, field.ir_dtype) and ty.window_buffer is None
        assert ty.tensor_view is None or ty.tensor_view.layout == ir.TensorLayout.ND
    copies = [c for n in reachable if "_copy_field" in n for c in calls[n] if c.op.name == "tile.load"]
    assert copies and all(isinstance(c.args[0].type, ir.DistributedTensorType) for c in copies)

    pos = parameter_index(host, EXPERT_SLOT_NAMES[0])
    slots = host.params[pos:pos + 7]
    assert tuple(d.value for d in slots[-1].type.shape) == (ranks, *cache.state_shape)
    assert tuple(p.name_hint for p in slots) == EXPERT_SLOT_NAMES
    assert list(host.param_directions[pos:pos + 7]) == [ir.ParamDirection.InOut] * 7
    chip = graph.get_function("_prefill_request" if layout else "_decode_fwd")
    (launch,) = [call for call in calls[entry] if call.op.name == chip.name]
    for slot in slots:
        shard = launch.args[parameter_index(chip, f"bound_{slot.name_hint}")]
        assert shard.op.name == "tensor.slice" and shard.args[0].same_as(slot)
        assert shard.args[2].elements[0].same_as(launch.attrs["worker"])
        assert [dim.value for dim in shard.args[4].elements] == [0]

    if layout:
        assert leaf.body.value[0].type.dtype == ir.DataType.TASK_ID
        (restore,) = [c for c in calls["_fwd_moe_tail"] if c.op.name == "_fwd_restore_hidden_layout"]
        assert restore.args[-1].name_hint == "moe_tid"
    else:
        # Idle ranks must still exchange expert work and write the hidden state.
        idle = {c.op.name.removeprefix("__offload_").lstrip("_"): c
                for c in _calls(kernel, unconditional=True) if isinstance(c.op, ir.GlobalVar)}
        assert {"dispatch", "expert_routed_offload_scatter", "combine", "expert_shared"} <= idle.keys()
        assert idle["hc_post"].args[-1].same_as(parameter(kernel, "x_next"))
        main_calls = [c for c in calls[chip.name] if c.op.name == leaf.name]
        output = main_calls[-1].args[parameter_index(leaf, "x_next")]
        assert output.same_as(parameter(chip, "pre_hc_hidden_out"))
        read = chip.body.stmts[0]
        assert read.value.op.name == "tensor.read"
        assert read.value.args[0].same_as(parameter(chip, "num_tokens_per_owner"))
        assert read.value.args[1].elements[0].same_as(parameter(chip, "my_rank"))
        idx = parameter_index(leaf, "num_tokens")
        assert len(main_calls) == 5 and all(c.args[idx].same_as(read.var) for c in main_calls)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.SignatureContractValid)
    passes.verify_properties(props, graph, phase)
    inlined = passes.inline_functions()(graph)
    passes.verify_properties(props, inlined, phase)
    assert inlined.get_function(entry) and not inlined.get_function(kernel.name)


def test_ir_pass_guardrails():
    span = ir.Span.unknown()
    weights = [ir.Var(n, ir.TensorType([2, 4, 8], ir.INT8), span) for n in config.ROUTED_FIELDS]
    state = ir.Var("slot_state", ir.TensorType([5, 6], ir.INT32), span)
    specs = {"slot_state": ((5, 6), ir.INT32, ir.TensorLayout.ND)}
    result = ir.ReturnStmt([ir.ConstInt(0, ir.INT32, span)], span)
    leaf = ir.Function("moe", [], [], result, span, ir.FunctionType.Inline)
    kernel = ir.Function("offload", [state], [], result, span, ir.FunctionType.Inline)
    attention = ir.Function("attention", [], [], result, span)
    submit = ir.Submit(ir.GlobalVar("attention"), [], [], ir.UnknownType(), span)
    call = ir.Call(ir.GlobalVar("moe"), [], ir.UnknownType(), span)

    def rewrite(moe=call, other=submit, returns=()):
        body = ir.SeqStmts([ir.EvalStmt(other, span), ir.EvalStmt(moe, span)], span)
        chip = ir.Function("chip", weights, list(returns), body, span,
                           ir.FunctionType.Orchestration, ir.Level.CHIP)
        graph = ir.Program([chip, leaf, attention], "model", span)
        functions, callers = ir_pass.prune_moe_graph(graph, "chip", "moe")
        ir_pass.bind_slots(functions, callers, "chip", "moe", kernel, specs, 2)
        ir_pass.distribute_routed_weights(functions, "chip")
        return functions["chip"]

    assert rewrite().body.stmts[0].expr.same_as(submit)
    with pytest.raises(ValueError, match="Submit cannot bind"):
        rewrite(moe=ir.Submit(call.op, [], [], call.type, span))
    with pytest.raises(ValueError, match="Submit cannot carry"):
        rewrite(other=ir.Submit(submit.op, [weights[0]], [], submit.type, span))
    with pytest.raises(ValueError, match="non-Inline"):
        rewrite(returns=[state.type])
    variant = ir.Function("moe__2", [state], [], result, span, ir.FunctionType.Inline)
    with pytest.raises(ValueError, match="leaf variant moe__2"):
        ir_pass.prune_moe_graph(ir.Program([leaf, variant], "model", span), "moe", "moe")


@pytest.mark.parametrize("phase, helper", [
    ("prefill", "supply_experts"), ("decode", "expert_routed_offload_scatter"),
])
def test_missing_resident_dependency(phase, helper):
    module = ModuleType(f"{phase}_moe")
    with pytest.raises(RuntimeError, match=f"{module.__name__}.*{helper}"):
        with ir_pass._resident_dependencies(phase, module):
            pytest.fail("missing helper accepted")


@pytest.mark.parametrize("module", ["pypto.jit.decorator", "pypto.jit._signature_variants"])
def test_missing_private_jit_module(monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match="PyPTO internal JIT layout") as error:
        ir_pass._specialize_offload(None, None, {})
    assert isinstance(error.value.__cause__, ImportError)


def test_missing_private_jit_symbol(monkeypatch):
    from pypto.jit import decorator

    monkeypatch.delattr(decorator, "_discover_dep_bindings")
    with pytest.raises(RuntimeError, match="PyPTO internal JIT layout.*_discover_dep_bindings"):
        ir_pass._specialize_offload(SimpleNamespace(_func=lambda: None), None, {})


def test_require_offload_capabilities(monkeypatch):
    monkeypatch.setattr(ir, "DistributedTensorType", None)
    with pytest.raises(RuntimeError, match="DistributedTensorType"):
        ir_pass.require_offload_capabilities()


def test_compile_offload_callable(tmp_path, monkeypatch, caplog):
    name = "deepseek_v4_prefill"
    run = build_pypto_run_config(platform="a2a3", device_ids=(0, 1), pypto_build_dir=str(tmp_path))
    jit_fn, plan = Mock(), ExpertOffloadPlan(2, 43, 128, 128)
    rewrite = Mock(return_value=ir.Program([], name, ir.Span.unknown()))
    monkeypatch.setattr(ir_pass, "rewrite_expert_offload", rewrite)
    artifact = Mock(spec=ir.DistributedCompiledProgram)
    infos = [SimpleNamespace(name=n + "__ssa_v2") for n in EXPERT_SLOT_NAMES]
    artifact._get_metadata.return_value = (infos, [], [])
    monkeypatch.setattr(ir, "compile", Mock(return_value=artifact))
    modules = {"prefill_moe": SimpleNamespace(supply_experts=Mock()), "prefill_fwd": Mock()}
    caplog.set_level("INFO", logger=ir_pass.__name__)
    wrapper = ir_pass.compile_offload_callable(name, jit_fn, modules=modules, run_config=run,
                                                plan=plan, expert_cache=Mock())
    jit_fn.specialize.assert_called_once_with()
    assert rewrite.call_args.args[0] is jit_fn.specialize.return_value
    assert ir.compile.call_args.kwargs["output_dir"] == str(tmp_path / name)
    assert "persistent PyPTO JIT cache" in caplog.text
    assert wrapper.compiled is artifact and wrapper.name == name and wrapper.param_names == EXPERT_SLOT_NAMES
