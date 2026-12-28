# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind pypto-lib's offloaded DeepSeek-V4 MoE to a persistent serving cache."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING

from pypto_serving.model.common.compiler.compiler import _runtime_compile_config
from pypto_serving.model.common.compiler.l3_callable import L3Callable, callable_param_names
from pypto_serving.tools.profile import profile_span

from .config import DEEPSEEK_V4_EXPERT_FIELDS, EXPERT_SLOT_NAMES, ROUTED_FIELDS, ExpertOffloadPlan

if TYPE_CHECKING:
    from pypto import ir
    from pypto.jit import JITFunction
    from pypto.runtime import RunConfig

    from .expert_pool import ExpertCache


logger = logging.getLogger(__name__)
_PREFIX = "__offload_"
_ENTRIES = {"prefill": "l3_prefill_fwd", "decode": "l3_decode_fwd"}


def require_offload_capabilities() -> None:
    """Reject unsupported PyPTO builds before loading weights or specializing kernels."""
    try:
        from pypto import ir, runtime
        from pypto.language import distributed
    except ImportError as exc:
        raise RuntimeError("DeepSeek MoE offload requires PyPTO CommDomain and distributed tensors") from exc

    worker = getattr(runtime, "DistributedWorker", None)
    for owner, name in (
        (worker, "create_comm_domain"), (runtime, "DomainBufferSpec"),
        (ir, "DistributedTensorType"), (distributed, "DistributedTensor"),
    ):
        if not callable(getattr(owner, name, None)):
            raise RuntimeError(f"DeepSeek MoE offload requires PyPTO CommDomain support, missing {name}")


@contextmanager
def _resident_dependencies(phase: str, moe_module: ModuleType):
    """Exclude the inactive cache branch from the public JIT's dependency scan."""
    # PyPTO discovers helpers before folding the resident branch. On this
    # executor's isolated module, defer the copy path to _specialize_offload.
    name = "supply_experts" if phase == "prefill" else "expert_routed_offload_scatter"
    if name not in vars(moe_module):
        raise RuntimeError(f"Incompatible pypto-lib module {moe_module.__name__}: missing helper {name}")
    helper = vars(moe_module).pop(name)
    try:
        yield
    finally:
        setattr(moe_module, name, helper)


def compile_offload_callable(
    name: str, jit_fn: JITFunction, *, modules: dict[str, ModuleType],
    plan: ExpertOffloadPlan, expert_cache: ExpertCache, run_config: RunConfig,
) -> L3Callable:
    """Compile one serving phase with the shared expert slots bound before inlining."""
    from pypto import ir, passes
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

    phase = name.removeprefix("deepseek_v4_")
    if phase not in _ENTRIES:
        raise ValueError(f"Unknown expert offload phase {phase!r}")
    if phase == "prefill":
        logger.info("DeepSeek MoE offload bypasses the persistent PyPTO JIT cache for rewritten IR "
                    "and recompiles prefill and decode at each startup")
    if run_config.save_kernels_dir is not None:
        run_config = replace(run_config, save_kernels_dir=str(Path(run_config.save_kernels_dir) / name))

    with profile_span(f"DeepSeekV4PyptoExecutor.compile.{name}", cat="executor"):
        with _runtime_compile_config(run_config) as active:
            moe_module = modules[f"{phase}_moe"]
            with _resident_dependencies(phase, moe_module):
                program = jit_fn.specialize()
            prefill_layout = modules["prefill_fwd"].CP_MOE_LAYOUT if phase == "prefill" else None
            rewritten = rewrite_expert_offload(
                program, phase, plan, moe_module=moe_module,
                expert_cache=expert_cache, prefill_moe_layout=prefill_layout,
            )
            compiled = ir.compile(passes.inline_functions()(rewritten), **active.compile_kwargs())
    if not isinstance(compiled, DistributedCompiledProgram):
        raise TypeError(f"{name} must compile to a DistributedCompiledProgram")
    spec = L3Callable(
        name=name, compiled=compiled, aicpu_thread_num=run_config.distributed_config.aicpu_thread_num,
    )
    spec.param_names = callable_param_names(spec)
    if not set(EXPERT_SLOT_NAMES).issubset(spec.param_names):
        raise ValueError(f"{name} compiled without the required expert slot parameters in its HOST signature")
    return spec


def rewrite_expert_offload(
    program: ir.Program, phase: str, plan: ExpertOffloadPlan, *,
    moe_module: ModuleType, expert_cache: ExpertCache, prefill_moe_layout=None,
) -> ir.Program:
    """Validate the ABI, prune the old leaf dependencies, specialize and import the new kernel,
    thread slots through callers, distribute routed weights and rebuild the program.
    """
    if phase not in _ENTRIES:
        raise ValueError(f"Unknown expert offload phase {phase!r}")
    if not isinstance(plan, ExpertOffloadPlan):
        raise TypeError("Expert offload requires an ExpertOffloadPlan")

    from pypto import ir

    if not isinstance(program, ir.Program):
        raise TypeError("Expert offload requires a specialized ir.Program")
    entry = _ENTRIES[phase]
    prefill = phase == "prefill"
    leaf_name = "prefill_moe" if prefill else "moe"
    host, leaf = program.get_function(entry), program.get_function(leaf_name)
    if host is None or leaf is None:
        raise ValueError(f"Expected entry {entry} and MoE leaf {leaf_name}")
    slot_specs = _slot_specs(host, leaf, plan, moe_module, expert_cache, prefill_moe_layout)
    functions, callers = prune_moe_graph(program, entry, leaf_name)
    offload = (
        moe_module.make_prefill_moe(prefill_moe_layout, offload=True) if prefill else moe_module.moe_offload
    )
    extra = _specialize_offload(offload, leaf, slot_specs)
    callee = import_offload(functions, extra, offload.__name__)
    bind_slots(functions, callers, entry, leaf_name, callee, slot_specs, plan.ranks)
    distribute_routed_weights(functions, entry)
    return ir.Program(list(functions.values()), program.name, program.span)


def rebuild_function(
    fn: ir.Function, body: ir.Stmt, *, params: Sequence[tuple[ir.Var, ir.ParamDirection]] | None = None,
    name: str | None = None,
) -> ir.Function:
    """Preserve the execution attributes and calling convention when replacing a body."""
    from pypto import ir

    return ir.Function(
        fn.name if name is None else name,
        list(zip(fn.params, fn.param_directions, strict=True)) if params is None else params,
        fn.return_types, body, fn.span, fn.func_type,
        fn.level, fn.role, dict(fn.attrs), fn.requires_runtime_binding, fn.ir_stage,
    )


def parameter_index(fn: ir.Function, name: str) -> int:
    matches = [i for i, p in enumerate(fn.params) if p.name_hint == name]
    if len(matches) != 1:
        raise ValueError(f"{fn.name} requires one parameter named {name}, found {len(matches)}")
    return matches[0]


def parameter(fn: ir.Function, name: str) -> ir.Var:
    return fn.params[parameter_index(fn, name)]


def _tensor_signature(typ: ir.TensorType) -> tuple:
    """Preserve symbolic token axes and the physical layout in the specialization driver."""
    from pypto import ir
    import pypto.language as pl

    shape = []
    for dim in typ.shape:
        if isinstance(dim, ir.ConstInt):
            shape.append(dim.value)
        elif isinstance(dim, ir.Var):
            shape.append(pl.dynamic(dim.name_hint))
        else:
            raise TypeError(f"Unsupported MoE parameter dimension {dim}")
    layout = typ.tensor_view.layout if typ.tensor_view else ir.TensorLayout.ND
    return tuple(shape), typ.dtype, layout


def _slot_specs(host, leaf, plan, moe_module, expert_cache, prefill_moe_layout) -> dict:
    """Validate the resident ABI before specializing the cache for this EP geometry."""
    from pypto import ir

    entry = host.name
    prefill = entry == _ENTRIES["prefill"]
    local_experts = plan.local_experts
    if (moe_module.N_RANKS, moe_module.N_LOCAL) != (plan.ranks, local_experts):
        raise ValueError("MoE module EP geometry disagrees with requested offload geometry")
    shape, _ = _routed_layout(parameter(host, "routed_w1").type, host=True)
    packed = shape[0]
    if not isinstance(packed, ir.ConstInt) or packed.value != plan.layers * local_experts:
        raise ValueError(f"{entry} requires exactly {plan.layers} layers of {local_experts} experts")
    token_extent = parameter(leaf, "x_hc").type.shape[0]
    if prefill and prefill_moe_layout is None:
        raise ValueError(f"Pass the prefill MoE layout for {entry}")
    module_tokens = prefill_moe_layout.tokens if prefill else moe_module.T
    if isinstance(token_extent, ir.ConstInt) and token_extent.value != module_tokens:
        raise ValueError(f"{entry} uses {token_extent.value} MoE tokens, got layout for {module_tokens}")
    # The token axis itself can be symbolic. The exchange buffer's concrete size
    # also distinguishes prefill CP slabs and decode modules loaded for different T.
    window, capacity = (("x_target", prefill_moe_layout.total_capacity) if prefill
                        else ("routed_y_buf", moe_module.N_ROUTES))
    extent = parameter(leaf, window).type.shape[0]
    if not isinstance(extent, ir.ConstInt) or extent.value != capacity:
        raise ValueError(f"Exchange window {window} disagrees with the MoE layout for {entry}")

    fields = DEEPSEEK_V4_EXPERT_FIELDS
    for field in fields:
        ty = parameter(leaf, field.name).type
        expected = field.ir_type(local_experts)
        if not isinstance(ty, ir.TensorType) or _tensor_signature(ty) != expected:
            raise TypeError(f"{leaf.name}.{field.name} requires {expected}, got {ty}")
    slot_specs = {field.slot_name: field.ir_type(plan.slots) for field in fields}
    slot_specs["slot_state"] = (expert_cache.state_shape, ir.DataType.INT32, ir.TensorLayout.ND)
    return slot_specs


def _rewrite_calls(body: ir.Stmt, rewrite) -> ir.Stmt:
    from pypto import ir

    class _Calls(ir.IRMutator):
        # Native visitors suppress re-entry into active Python overrides. Use a
        # fresh visitor for operands so nested calls also reach the callback.
        def visit_call(self, op):
            op = ir.IRMutator.visit_call(_Calls(), op)
            return rewrite(op) if isinstance(op.op, ir.GlobalVar) else op

        def visit_submit(self, op):
            return rewrite(ir.IRMutator.visit_submit(_Calls(), op))

    return _Calls().visit_stmt(body)


def _reachable(root: str, edges: dict[str, set[str]]) -> set[str]:
    seen, pending = set(), [root]
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(edges.get(name, ()))
    return seen


def prune_moe_graph(program: ir.Program, entry: str, leaf: str) -> tuple[dict, dict]:
    """Cut the leaf's outgoing edges, retaining helpers also used by attention."""
    functions = {fn.name: fn for fn in program.functions.values()}
    edges, callers = {}, {}
    for name, fn in functions.items():
        if name.startswith(leaf + "__"):
            raise ValueError(f"Unexpected MoE leaf variant {name}")
        if name == leaf:
            continue

        def record(op):
            # Submit edges matter for reachability even on branches that need no slots.
            edges.setdefault(name, set()).add(op.op.name)
            callers.setdefault(op.op.name, set()).add(name)
            return op

        _rewrite_calls(fn.body, record)

    keep = _reachable(entry, edges)
    if leaf not in keep:
        raise ValueError(f"{entry} does not call {leaf}")
    return {name: fn for name, fn in functions.items() if name in keep}, callers


def _require_jit_symbols(owner: object, *names: str) -> None:
    for name in names:
        if getattr(owner, name, None) is None:
            raise RuntimeError(f"Incompatible PyPTO internal JIT layout: missing {name}")


def _specialize_offload(offload: JITFunction, leaf: ir.Function, slot_specs: dict) -> ir.Program:
    """Bind the native inline kernel to the resident leaf's axes and the persistent slot shapes."""
    import pypto.language as pl
    import pypto.language.distributed as pld
    from pypto import ir

    # TODO: Migrate to a public PyPTO signature-mode specialization API once available.
    try:
        import pypto.jit._signature_variants as variants
        import pypto.jit.decorator as jit
    except ImportError as exc:
        raise RuntimeError(f"Incompatible PyPTO internal JIT layout: {exc}") from exc
    _require_jit_symbols(offload, "_func")
    _require_jit_symbols(
        jit, "capture_namespaces", "_discover_dep_bindings", "_allocate_generated_names",
        "_resolve_peer_func_names", "Specializer",
    )
    _require_jit_symbols(variants, "build_contexts")

    # The native kernel leaves its slot shapes open. Give the JIT a local copy of the
    # signature so different slot capacities never mutate a shared decode function.
    source = offload._func
    bound = FunctionType(
        source.__code__, source.__globals__, source.__name__, source.__defaults__, source.__closure__,
    )
    annotations = source.__annotations__.copy()
    for param in leaf.params:
        if isinstance(param.type, ir.TensorType):
            tensor = pld.DistributedTensor if isinstance(param.type, ir.DistributedTensorType) else pl.Tensor
            annotations[param.name_hint] = tensor[_tensor_signature(param.type)]
    annotations.update((name, pl.Tensor[spec]) for name, spec in slot_specs.items())
    bound.__annotations__ = annotations
    driver = pl.jit.inline(auto_scope=False)(bound)
    _require_jit_symbols(driver, "_resolve_specialization", "_diagnostic_filename")

    # Only the copy kernel needs signature variants. W1 and W2 share constexpr
    # tiling but _copy_field must distinguish their transposed tensor shapes.
    with jit.capture_namespaces():
        spec, _ = driver._resolve_specialization((), {}, allow_signature_mode=True)
        contexts = variants.build_contexts(
            driver, spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn,
            discover=jit._discover_dep_bindings, allocate_names=jit._allocate_generated_names,
            resolve_peers=jit._resolve_peer_func_names,
        )
        generator = jit.Specializer(f"_jit_{driver.__name__}", contexts)
        code = generator.specialize()
        return pl.parse(code, filename=driver._diagnostic_filename, source_map=generator.source_map)


def import_offload(functions: dict[str, ir.Function], extra: ir.Program, entry: str) -> ir.Function:
    """Give every definition and reference in the specialized kernel a private name."""
    from pypto import ir

    if any(name.startswith(_PREFIX) for name in functions):
        raise ValueError(f"Reserved offload prefix {_PREFIX} already in use")
    targets = {fn.name: ir.GlobalVar(_PREFIX + fn.name) for fn in extra.functions.values()}
    if entry not in targets:
        raise ValueError(f"Missing offload entry {entry}")

    def rename(op):
        if isinstance(op, ir.Submit):
            raise ValueError("Submit is unsupported in imported offload kernels")
        target = targets.get(op.op.name)
        if target is None:
            raise ValueError(f"Missing offload helper {op.op.name}")
        return ir.Call(target, op.args, dict(op.kwargs), dict(op.attrs), op.type, op.span)

    for fn in extra.functions.values():
        name = _PREFIX + fn.name
        functions[name] = rebuild_function(fn, _rewrite_calls(fn.body, rename), name=name)
    return functions[_PREFIX + entry]


@dataclass
class _Signature:
    resources: dict[str, ir.Var]
    insert_at: int
    direction: ir.ParamDirection
    host: bool

    @classmethod
    def create(cls, fn: ir.Function, entry: str, specs: dict, ranks: int) -> _Signature:
        from pypto import ir

        inline = fn.func_type == ir.FunctionType.Inline
        direction = ir.ParamDirection.In if inline else ir.ParamDirection.InOut
        params = zip(fn.params, fn.param_directions, strict=True)
        pos = next((i for i, (p, d) in enumerate(params)
                    if isinstance(p.type, ir.ScalarType) or (not inline and d == ir.ParamDirection.Out)),
                   len(fn.params))
        if not inline and fn.return_types:
            raise ValueError(f"Cannot extend non-Inline return values for offload resources in {fn.name}")
        resources = {}
        existing_names = {p.name_hint for p in fn.params}
        host = fn.level == ir.Level.HOST
        for key, (shape, dtype, layout) in specs.items():
            # HOST tensors stack the per-rank buffers. The chip sees their native layout.
            if host:
                ty = ir.TensorType([ranks, *shape], dtype)
            else:
                ty = ir.TensorType(shape, dtype, tensor_view=ir.TensorView(layout=layout))
            name = key if host and fn.name == entry else f"bound_{key}"
            if name in existing_names:
                raise ValueError(f"Duplicate offload parameter {fn.name}.{name}")
            resources[key] = ir.Var(name, ty, fn.span)
        return cls(resources, pos, direction, host)


def _offload_body(leaf: ir.Function, callee: ir.Function, resources: dict) -> ir.ReturnStmt:
    """Forward the original arguments and the leaf's slot parameters in the kernel's ABI order."""
    from pypto import ir

    values = {p.name_hint: p for p in leaf.params} | resources
    if len(callee.params) != len(values) or {p.name_hint for p in callee.params} != values.keys():
        raise ValueError(f"Unexpected {callee.name} offload signature")
    args = [values[p.name_hint] for p in callee.params]
    for param, arg in zip(callee.params, args, strict=True):
        if not ir.structural_equal(param.type, arg.type, enable_auto_mapping=True):
            raise TypeError(f"{callee.name}.{param.name_hint} expects {param.type}, got {arg.type}")
    # Pre-pass Inline functions can omit return_types. The return expression
    # still carries the result type (a decode tensor or a prefill completion ID).
    ret = leaf.body
    if isinstance(ret, ir.SeqStmts) and ret.stmts:
        ret = ret.stmts[-1]
    if not isinstance(ret, ir.ReturnStmt) or len(ret.value) != 1:
        raise ValueError(f"Expected a single MoE result in {leaf.name}")
    result = ret.value[0]
    call = ir.Call(ir.GlobalVar(callee.name), args, result.type, result.span)
    return ir.ReturnStmt([call], ret.span)


def _bind_calls(fn: ir.Function, signatures: dict[str, _Signature], leaf: ir.Function) -> ir.Stmt:
    """Forward slot arguments and use the owner's local row count at all five AR calls."""
    from pypto import ir
    from pypto.ir.op import tensor

    local_count = None
    calls = 0
    if fn.name == "_decode_fwd":
        counts, rank = parameter(fn, "num_tokens_per_owner"), parameter(fn, "my_rank")
        if (not isinstance(counts.type, ir.TensorType) or counts.type.dtype != ir.DataType.INT32
                or not isinstance(rank.type, ir.ScalarType) or rank.type.dtype != ir.DataType.INT32):
            raise TypeError("Unexpected decode rank metadata types")
        read = tensor.read(counts, [rank], span=fn.span)
        local_count = ir.Var("moe_local_token_count", read.type, fn.span)
        token_index = parameter_index(leaf, "num_tokens")
        if not ir.structural_equal(read.type, leaf.params[token_index].type):
            raise TypeError("MoE num_tokens must match the per-owner count dtype")

    def bind(op):
        nonlocal calls
        callee = signatures.get(op.op.name)
        if callee is None:
            return op
        if isinstance(op, ir.Submit):
            raise ValueError(f"Submit cannot bind expert slots for {op.op.name}")
        args, attrs = list(op.args), dict(op.attrs)
        if local_count is not None and op.op.name == leaf.name:
            # Idle owners still participate in the collective and write x_next.
            args[token_index] = local_count
            calls += 1
        extra = signatures[fn.name].resources.values()
        if fn.level == ir.Level.HOST and not callee.host:
            rank = attrs.get("worker", attrs.get("device"))
            if rank is None:
                raise ValueError(f"Missing worker placement for {op.op.name}")
            extra = [_shard(buf, rank, op.span) for buf in extra]
        pos = callee.insert_at
        args[pos:pos] = extra
        if op.arg_directions:
            directions = list(op.arg_directions)
            inline = callee.direction == ir.ParamDirection.In
            direction = ir.ArgDirection.Input if inline else ir.ArgDirection.InOut
            directions[pos:pos] = [direction] * len(extra)
            attrs["arg_directions"] = directions
        return ir.Call(op.op, args, dict(op.kwargs), attrs, op.type, op.span)

    body = _rewrite_calls(fn.body, bind)
    if local_count is None:
        return body
    if calls != 5:
        raise ValueError(f"Expected five MoE calls in _decode_fwd, found {calls}")
    statements = body.stmts if isinstance(body, ir.SeqStmts) else [body]
    return ir.SeqStmts([ir.AssignStmt(local_count, read, fn.span), *statements], body.span)


def _shard(buf, rank, span):
    from pypto.ir.op import tensor

    shape = buf.type.shape[1:]
    return tensor.slice(buf, [1, *shape], [rank, *([0] * len(shape))], drop_dims=[0], span=span)


def bind_slots(functions, callers, entry, leaf, callee, specs, ranks) -> None:
    """Extend only the retained paths from entry to leaf."""
    chain = _reachable(leaf, callers) & functions.keys()
    if entry == "l3_decode_fwd" and "_decode_fwd" not in chain:
        raise ValueError(f"Expected _decode_fwd in {entry}")
    signatures = {name: _Signature.create(functions[name], entry, specs, ranks) for name in chain}
    original_leaf = functions[leaf]
    for name, sig in signatures.items():
        fn = functions[name]
        params = list(zip(fn.params, fn.param_directions, strict=True))
        params[sig.insert_at:sig.insert_at] = [(p, sig.direction) for p in sig.resources.values()]
        if name == leaf:
            body = _offload_body(fn, callee, sig.resources)
        else:
            body = _bind_calls(fn, signatures, original_leaf)
        functions[name] = rebuild_function(fn, body, params=params)


def _became_distributed(old, new):
    from pypto import ir

    return isinstance(new.type, ir.DistributedTensorType) and not isinstance(
        old.type, ir.DistributedTensorType,
    )


def _extents(shape):
    from pypto import ir

    if not all(isinstance(dim, ir.ConstInt) for dim in shape):
        raise ValueError(f"Expected static routed weight extents, got {shape}")
    return tuple(dim.value for dim in shape)


def _routed_layout(ty, *, host):
    """Return the per-rank layout for a HOST array, a stacked bank or a chip tensor."""
    from pypto import ir

    if isinstance(ty, ir.TensorArrayType):
        return ty.element_type.shape, ty.element_type.dtype
    return (ty.shape[1:] if host else ty.shape), ty.dtype


def _routed_weight_slice(old, op, host):
    from pypto.ir.op import tensor

    src = op.args[0]
    shape, offsets = (arg.elements for arg in op.args[1:3])
    valid = op.args[3].elements if len(op.args) > 3 else []
    drops = _extents(op.args[4].elements) if len(op.args) > 4 else ()
    if (valid or op.kwargs or _extents(offsets[1:]) != (0,) * (len(shape) - 1)
            or _extents(shape[1:]) != _extents(old.args[0].type.shape[1:])):
        raise ValueError("Expected a slice of complete routed expert rows")
    if host and drops == (0,) and _extents(shape[:1]) == (1,):
        # Passing the domain parameter to the chip already selects this worker's shard.
        return src
    if host or drops:
        raise ValueError("Unexpected rank reduction on a routed weight")
    return tensor.slice(src, [shape[0], src.type.shape[1]], [offsets[0], 0], span=op.span)


def _rewrite_weight_uses(fn: ir.Function, replacements: dict, bind_callee) -> ir.Stmt:
    from pypto import ir

    class _RoutedWeightUses(ir.IRMutator):
        """Follow only the formal arguments and views originating at the HOST weight windows."""

        def visit_var(self, var):
            return replacements.get(var, var)

        def visit_assign_stmt(self, stmt):
            value = self.visit_expr(stmt.value)
            if _became_distributed(stmt.var, value):
                if isinstance(value, ir.Var):
                    # The rank selector or source reshape was elided. Use its source directly.
                    replacements[stmt.var] = value
                    return ir.SeqStmts([], stmt.span)
                var = ir.Var(stmt.var.name_hint, value.type, stmt.var.span)
                replacements[stmt.var] = var
                return ir.AssignStmt(var, value, stmt.span)
            return stmt if value.same_as(stmt.value) else ir.AssignStmt(stmt.var, value, stmt.span)

        def visit_call(self, old):
            # Use a fresh visitor for nested expressions (notably HOST chip-call operands).
            op = ir.IRMutator.visit_call(_RoutedWeightUses(), old)
            if op.same_as(old):
                return op
            tracked = tuple(i for i, (a, b) in enumerate(zip(old.args, op.args, strict=True))
                            if _became_distributed(a, b))
            if not tracked:
                return op
            if isinstance(op.op, ir.GlobalVar):
                bind_callee(op.op.name, tracked)
                return op
            if tracked == (0,):
                if op.op.name == "tensor_array.get_element" and fn.level == ir.Level.HOST:
                    # The communication domain already selects the executing rank's shard.
                    return op.args[0]
                if op.op.name == "tensor.slice":
                    return _routed_weight_slice(old, op, fn.level == ir.Level.HOST)
                if op.op.name == "tensor.reshape" and fn.name.startswith(_PREFIX + "_copy_field"):
                    # The copy kernel flattens its source and restores [experts, expert_elements].
                    # Both bindings can use the original physical rows of the domain directly.
                    src = op.args[0]
                    shape = _extents(src.type.shape)
                    if len(op.args) == 2 and _extents(op.type.shape) in ((prod(shape),), shape):
                        return src
                if op.op.name == "tile.load":
                    return ir.create_op_call(op.op.name, op.args, dict(op.kwargs), op.span)
            raise ValueError(f"Unsupported use of a distributed routed weight in {op.op.name}")

        def visit_submit(self, op):
            if not ir.IRMutator.visit_submit(_RoutedWeightUses(), op).same_as(op):
                raise ValueError("Submit cannot carry distributed routed weights")
            return op

    return _RoutedWeightUses().visit_stmt(fn.body)


def distribute_routed_weights(functions: dict[str, ir.Function], entry: str) -> None:
    """Convert stacked HOST inputs and their rank-local consumers to external 2D ND windows."""
    from pypto import ir

    host = functions[entry]
    positions = tuple(parameter_index(host, name) for name in ROUTED_FIELDS)
    signatures = {entry: positions}
    pending = [entry]

    def bind(name, indices):
        if name not in functions:
            raise ValueError(f"Missing routed weight consumer {name}")
        if name not in signatures:
            signatures[name] = indices
            pending.append(name)
        elif signatures[name] != indices:
            raise ValueError(f"Inconsistent routed weight arguments to {name}")

    while pending:
        name = pending.pop()
        fn = functions[name]
        params = list(fn.params)
        replacements = {}
        for i in signatures[name]:
            var = params[i]
            dims, dtype = _routed_layout(var.type, host=name == entry)
            shape = _extents(dims)
            ty = ir.DistributedTensorType([shape[0], prod(shape[1:])], dtype)
            params[i] = replacements[var] = ir.Var(var.name_hint, ty, var.span)
        body = _rewrite_weight_uses(fn, replacements, bind)
        params = list(zip(params, fn.param_directions, strict=True))
        functions[name] = rebuild_function(fn, body, params=params)
