# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

import torch

from pypto_serving.config.types import RuntimeModel
from pypto_serving.model.common.compiler.compiler import KernelCompiler, _runtime_compile_config
from pypto_serving.model.common.executor.pypto_executor import PyptoExecutor as CorePyptoExecutor
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.common.runner.model_runner import ModelRunner
from pypto_serving.model.deepseek.npu_runner import (
    DEEPSEEK_V4_FWD_NUM_LAYERS,
    DEEPSEEK_V4_LM_HEAD_TP_SIZE,
    DeepSeekV4CacheLayout,
    DeepSeekV4CompiledKernels,
    DeepSeekV4L3Callable,
    DeepSeekV4ModelRunner,
    DeepSeekV4ServingContract,
    build_deepseek_v4_layer_plan,
    deepseek_v4_decode_layout,
)
from pypto_serving.model.deepseek.weight_loader import (
    DeepSeekV4StackedLayerWeights,
    DeepSeekV4WeightStore,
)
from pypto_serving.tools.profile import profile_span

_DEEPSEEK_V4_KERNEL_DIRNAME = "deepseek_v4_flash_mtp"
_DEEPSEEK_V4_IMPORT_MODULES = (
    "serving_contract",
    "config",
    "moe",
    "decode_moe",
    "expert_cache",
    "prefill_moe",
    "combine",
    "decode_csa",
    "decode_hca",
    "decode_swa",
    "decode_device_state",
    "decode_fwd",
    "decode_fwd_mtp",
    "decode_input_pack",
    "decode_indexer",
    "decode_indexer_compressor",
    "decode_layer",
    "decode_metadata",
    "decode_mtp",
    "decode_mtp_verify",
    "decode_prepare",
    "lookup_embedding",
    "decode_sparse_attn_csa",
    "decode_sparse_attn_hca",
    "decode_sparse_attn_swa",
    "dispatch",
    "expert_routed",
    "expert_shared",
    "gate",
    "hc_post",
    "hc_pre",
    "lm_head",
    "prefill_csa",
    "prefill_hca",
    "prefill_swa",
    "prefill_indexer_compressor",
    "prefill_layer",
    "prefill_mtp",
    "prefill_fwd",
    "prefill_sparse_attn",
    "qkv_proj_rope",
    "rmsnorm",
    "sample",
    "utils",
)


def _find_pypto_lib_deepseek_v4_dir(pypto_lib_root: str | None = None) -> Path:
    """Find the DeepSeekV4 kernel directory."""
    if pypto_lib_root is None:
        pypto_lib_root = os.environ.get("PYPTO_LIB_ROOT")
    if pypto_lib_root:
        root = Path(pypto_lib_root)
        candidate = root / "models" / _DEEPSEEK_V4_KERNEL_DIRNAME
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"DeepSeekV4 kernel directory not found under PYPTO_LIB_ROOT={pypto_lib_root!r}")

    start_dir = Path(__file__).resolve().parent
    for directory in (start_dir, *start_dir.parents):
        pypto_lib_dir = directory / "pypto-lib"
        candidate = pypto_lib_dir / "models" / _DEEPSEEK_V4_KERNEL_DIRNAME
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Cannot locate DeepSeekV4 kernels. Run from a checkout with pypto-lib available "
        "or set PYPTO_LIB_ROOT to a pypto-lib checkout."
    )


def _is_deepseek_v4_module_file(path: Path, kernel_dir: Path) -> bool:
    """Return whether ``path`` is one of the top-level DeepSeekV4 kernel modules."""
    resolved = path.resolve()
    if resolved.is_relative_to(kernel_dir):
        return True
    parts = resolved.parts
    return len(parts) >= 3 and parts[-3:-1] == (
        "models",
        _DEEPSEEK_V4_KERNEL_DIRNAME,
    )


@lru_cache(maxsize=None)
def _load_deepseek_v4_serving_contract_file(
    module_path: Path,
) -> DeepSeekV4ServingContract:
    """Load one resolved pypto-lib capability manifest."""
    if not module_path.is_file():
        raise FileNotFoundError(
            f"DeepSeekV4 serving contract not found at {module_path}"
        )
    module_name = (
        "_pypto_lib_deepseek_v4_serving_contract_"
        f"{abs(hash(str(module_path.resolve())))}"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load DeepSeekV4 serving contract from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    contract = getattr(module, "DEEPSEEK_V4_FLASH_SERVING_CONTRACT", None)
    if contract is None:
        raise TypeError(
            "DeepSeekV4 serving contract does not define "
            "DEEPSEEK_V4_FLASH_SERVING_CONTRACT"
        )
    if getattr(contract, "schema_version", None) != "1":
        raise ValueError(
            "Unsupported DeepSeekV4 serving contract schema: "
            f"{getattr(contract, 'schema_version', None)!r}"
        )
    return contract


def load_deepseek_v4_serving_contract(
    pypto_lib_root: str | None = None,
) -> DeepSeekV4ServingContract:
    """Load the side-effect-free serving contract owned by pypto-lib."""
    kernel_dir = _find_pypto_lib_deepseek_v4_dir(pypto_lib_root)
    return _load_deepseek_v4_serving_contract_file(
        (kernel_dir / "serving_contract.py").resolve()
    )


@contextlib.contextmanager
def _deepseek_v4_import_context(
    kernel_dir: Path,
    *,
    pypto_lib_root: Path,
    ep: int,
    lm_head_tp: int | None = None,
    moe_shape: str | None = None,
    num_layers: int | None = None,
    offload_local_experts: int | None = None,
):
    """Import DeepSeekV4 kernels with fixed EP and LM-head TP arguments."""
    old_argv = list(sys.argv)
    old_path = list(sys.path)
    missing = object()
    module_names = _DEEPSEEK_V4_IMPORT_MODULES
    if offload_local_experts is not None:
        # Prefill's CP helpers also freeze topology at import. Restore the
        # whole model's module set so EP2 cannot be reused by an EP4 compile.
        module_names = tuple(sorted(set(module_names) | {path.stem for path in kernel_dir.glob("*.py")}))
    old_modules = {
        module_name: sys.modules.get(module_name, missing)
        for module_name in module_names
    }
    for module_name in module_names:
        module = sys.modules.get(module_name)
        module_file = getattr(module, "__file__", None)
        if module_file is not None and _is_deepseek_v4_module_file(Path(module_file), kernel_dir):
            sys.modules.pop(module_name, None)
    sys.argv = ["pypto-serving-deepseek-v4", "--ep", str(int(ep))]
    if lm_head_tp is not None:
        # pypto-lib names this kernel-local LM-head sharding argument ``--tp``;
        # it is independent of pypto-serving's model-level CLI TP setting.
        sys.argv.extend(["--tp", str(int(lm_head_tp))])
    if moe_shape is not None:
        sys.argv.extend(["--moe-shape", moe_shape])
    if offload_local_experts is not None:
        sys.argv.extend(["--cp", str(ep), "--experts-per-rank", str(offload_local_experts)])
    if num_layers is not None:
        # prefill_fwd freezes its layer-stack span from ``--num-layers`` at import;
        # serving always packs the full 43-layer forward.
        sys.argv.extend(["--num-layers", str(int(num_layers))])
    sys.path.insert(0, str(kernel_dir))
    sys.path.insert(0, str(pypto_lib_root))
    try:
        yield
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        for module_name, module in old_modules.items():
            if module is missing:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = module


def _bind_offload_resources(program, phase: str, ranks: int, slots: int, local_experts: int):
    """Promote known MoE allocations and pass them through the original forward graph."""
    from pypto import ir
    from pypto.ir.op import tensor
    from pypto.pypto_core import passes

    from pypto_serving.model.common.moe_offload import SLOT_FIELDS

    leaf = "moe" if phase == "decode" else "prefill_moe"
    entry = f"l3_{phase}_fwd"
    decode_owner = "_decode_fwd" if phase == "decode" else None
    names = SLOT_FIELDS
    nd, nz = ir.TensorLayout.ND, ir.TensorLayout.NZ
    w1 = ((slots, 2048, 4096), ir.DataType.INT8, nz)
    w1_scale = ((slots, 2048), ir.DataType.FP32, nd)
    w2 = ((slots, 4096, 2048), ir.DataType.INT8, nz)
    w2_scale = ((slots, 4096), ir.DataType.FP32, nd)
    state_rows = slots + 1 + (DEEPSEEK_V4_FWD_NUM_LAYERS * local_experts + 5) // 6
    state = ((state_rows, 6), ir.DataType.INT32, nd)
    specs = (w1, w1_scale, w1, w1_scale, w2, w2_scale, state)

    class CallsAndAllocations(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.callees = set()
            self.allocations = {}
            self.duplicate_allocations = set()

        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar):
                self.callees.add(op.op.name)
            super().visit_call(op)

        def visit_assign_stmt(self, stmt):
            if isinstance(stmt.value, ir.Call) and stmt.value.op.name == "tensor.create":
                if stmt.var.name_hint in self.allocations:
                    self.duplicate_allocations.add(stmt.var.name_hint)
                self.allocations[stmt.var.name_hint] = stmt
            super().visit_assign_stmt(stmt)


    class BindArguments(ir.IRMutator):
        def __init__(self, origin, params, insert_at, host, local_count=None):
            super().__init__()
            self.origin = origin
            self.params = params
            self.insert_at = insert_at
            self.host = host
            self.local_count = local_count
            self.count_rewrites = 0

        def visit_assign_stmt(self, stmt):
            if self.origin and stmt.var.name_hint in self.params:
                key = stmt.var.name_hint
                if stmt.same_as(self.origin[key]):
                    return ir.AssignStmt(stmt.var, self.params[key], stmt.span)
            return super().visit_assign_stmt(stmt)

        def visit_call(self, op):
            op = super().visit_call(op)
            if not isinstance(op.op, ir.GlobalVar) or op.op.name not in self.insert_at:
                return op
            attrs = dict(op.attrs)
            extra = []
            for buffer in self.params.values():
                if self.host:
                    # The pre-existing placement on this call selects the right worker shard.
                    rank = attrs.get("worker", attrs.get("device"))
                    if rank is None:
                        raise ValueError(f"missing worker placement for {op.op.name}")
                    local_shape = buffer.type.shape[1:]
                    shard = tensor.slice(
                        buffer,
                        [1, *local_shape],
                        [rank, *([0] * len(local_shape))],
                        drop_dims=[0],
                        span=op.span,
                    )
                    extra.append(shard)
                else:
                    extra.append(buffer)
            pos = self.insert_at[op.op.name]
            args = list(op.args)
            if self.local_count is not None:
                target, token_arg, token_count = self.local_count
                if op.op.name == target:
                    args[token_arg] = token_count
                    self.count_rewrites += 1
            args[pos:pos] = extra
            if "arg_directions" in attrs:
                dirs = attrs["arg_directions"]
                attrs["arg_directions"] = [
                    *dirs[:pos],
                    *([ir.ArgDirection.InOut] * len(extra)),
                    *dirs[pos:],
                ]
            return ir.Call(op.op, args, dict(op.kwargs), attrs, op.type, op.span)

    functions = {fn.name: fn for fn in program.functions.values()}
    relations = {}
    for name, fn in functions.items():
        scan = CallsAndAllocations()
        scan.visit_stmt(fn.body)
        relations[name] = scan
    scan = relations[leaf]
    if scan.duplicate_allocations.intersection(names):
        raise ValueError(f"ambiguous local MoE resource in {leaf}")
    missing = set(names).difference(scan.allocations)
    if missing:
        raise ValueError(f"missing MoE resource allocations: {sorted(missing)}")
    origin = {name: scan.allocations[name] for name in names}
    for name, (shape, dtype, layout) in zip(names, specs, strict=True):
        ty = origin[name].var.type
        if not isinstance(ty, ir.TensorType):
            raise TypeError(f"MoE resource {name} is not a tensor")
        actual_shape = tuple(getattr(dim, "value", None) for dim in ty.shape)
        actual_layout = ty.tensor_view.layout if ty.tensor_view else ir.TensorLayout.ND
        if (actual_shape, ty.dtype, actual_layout) != (shape, dtype, layout):
            raise TypeError(f"MoE resource {name} has unexpected type {ty}")
    token_arg = None
    if decode_owner is not None:
        token_arg, = [i for i, var in enumerate(functions[leaf].params) if var.name_hint == "num_tokens"]
        if functions[leaf].params[token_arg].type.dtype != ir.DataType.INT32:
            raise TypeError("unexpected MoE num_tokens dtype")
    affected = {leaf}
    while True:
        callers = {
            name
            for name, info in relations.items()
            if info.callees.intersection(affected)
        }
        if callers.issubset(affected):
            break
        affected.update(callers)
    # Simpler chip TaskArgs expects tensors before scalars. Preserve all prior arguments in order.
    insert_at = {
        name: next(
            (
                i
                for i, param in enumerate(functions[name].params)
                if isinstance(param.type, ir.ScalarType)
            ),
            len(functions[name].params),
        )
        for name in affected
    }
    if entry not in affected:
        raise ValueError(f"{entry} does not call the offload MoE")
    result = []
    for name, fn in functions.items():
        if name not in affected:
            result.append(fn)
            continue
        host = fn.level == ir.Level.HOST
        extra = {}
        for key, definition in origin.items():
            ty = definition.var.type
            if host:
                # Like the model's routed weights, the HOST indexes whole worker shards.
                # Local kernels interpret the bytes using their own (possibly NZ) layout.
                ty = ir.TensorType([ranks, *ty.shape], ty.dtype)
            extra[key] = ir.Var(f"bound_{key}", ty, fn.span)
        local_count = None
        if name == decode_owner:
            owners, = [var for var in fn.params if var.name_hint == "num_tokens_per_owner"]
            rank, = [var for var in fn.params if var.name_hint == "my_rank"]
            if owners.type.dtype != ir.DataType.INT32 or rank.type.dtype != ir.DataType.INT32:
                raise TypeError("unexpected decode rank metadata types")
            read = tensor.read(owners, [rank], span=fn.span)
            local_count = (leaf, token_arg, ir.Var("moe_local_token_count", read.type, fn.span))
        replace = BindArguments(origin if name == leaf else {}, extra, insert_at, host, local_count)
        body = replace.visit_stmt(fn.body)
        if local_count is not None:
            if replace.count_rewrites != 5:
                raise ValueError(f"expected 5 decode MoE calls, got {replace.count_rewrites}")
            local_value = ir.AssignStmt(local_count[2], read, fn.span)
            body = ir.SeqStmts([local_value, *body.stmts], body.span)
        params = list(zip(fn.params, fn.param_directions, strict=True))
        pos = insert_at[name]
        params[pos:pos] = [
            (buffer, ir.ParamDirection.InOut) for buffer in extra.values()
        ]
        result.append(
            ir.Function(
                name,
                params,
                fn.return_types,
                body,
                fn.span,
                fn.func_type,
                fn.level,
                fn.role,
                dict(fn.attrs),
                fn.requires_runtime_binding,
                fn.ir_stage,
            )
        )
    bound = ir.Program(result, program.name, program.span)
    # Keep the shared resources on the chip boundary and expand inline MoE
    # calls before verifying mutable buffers reused by multiple layer calls.
    return passes.inline_functions()(bound), insert_at[entry]


class DeepSeekV4PyptoExecutor(CorePyptoExecutor):
    """PyPTO executor boundary for DeepSeekV4 Flash W8A8 serving."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform: str = "a2a3sim",
        device_id: int = 0,
        device_ids: Sequence[int] | None = None,
        pypto_build_dir: str | None = None,
        compile_kernels: bool = False,
        num_speculative_tokens: int = 0,
        expert_cache_bytes: int = 0,
    ) -> None:
        worker_device_ids = tuple(device_ids) if device_ids is not None else (int(device_id),)
        super().__init__(
            kv_cache_manager,
            platform=platform,
            device_ids=worker_device_ids,
            pypto_build_dir=pypto_build_dir,
        )
        self._kernel_dir = _find_pypto_lib_deepseek_v4_dir()
        self._kernel_contract = load_deepseek_v4_serving_contract()
        self._expert_cache_bytes = int(expert_cache_bytes)
        if self._expert_cache_bytes < 0:
            raise ValueError("DeepSeek V4 expert cache budget must be non-negative")
        if self._expert_cache_bytes and (
            platform != "a2a3" or len(worker_device_ids) not in (2, 4) or num_speculative_tokens
        ):
            raise ValueError("DeepSeek V4 expert offload requires onboard A2/A3 EP2 or EP4 without MTP")
        self._compile_kernels = bool(compile_kernels or self._expert_cache_bytes)
        self._num_speculative_tokens = int(num_speculative_tokens)
        if self._num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        self._embedding_cache: dict[str, torch.Tensor] = {}
        # Shared JIT-compile core; DeepSeek wraps each compile in a per-kernel
        # profile span (see _compile_l3_callable). The persistent JIT cache is
        # resolved by PyPTO through the run config policy; an explicit build dir
        # stays a diagnostic/output request and bypasses reuse.
        self._compiler = KernelCompiler(
            run_config=build_pypto_run_config(
                platform=self._platform,
                device_ids=self._device_ids,
                pypto_build_dir=self._pypto_build_dir,
            ),
        )

    @property
    def max_prefill_batch_size(self) -> int:
        """Return the global DP width: one local prefill request per EP rank."""
        return (
            (len(self._device_ids) if self._expert_cache_bytes else DeepSeekV4CacheLayout().ranks)
            * self._kernel_contract.max_prefill_requests_per_partition
        )

    @property
    def supports_device_sampling(self) -> bool:
        """Use sampled IDs emitted by the integrated decode sampler."""
        return True

    @property
    def supports_device_stochastic_sampling(self) -> bool:
        """Use temperature/top-k sampling for AR and fused K=1 decode."""
        return self._num_speculative_tokens <= 1

    @property
    def supports_device_decode_embedding(self) -> bool:
        """Use token IDs directly in the packed DeepSeek decode kernels."""
        return True

    @property
    def supports_async_decode_prepare(self) -> bool:
        """Keep arbitrary-depth MTP on its synchronous chunked decode path."""
        return self._num_speculative_tokens <= 1

    def lookup_embeddings(self, model: RuntimeModel, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup token embeddings from the lazily loaded DeepSeekV4 embedding table."""
        compiled = self._compiled.get(model.config.model_id)
        if not isinstance(compiled, DeepSeekV4CompiledKernels):
            raise RuntimeError(f"DeepSeekV4 model {model.config.model_id!r} is not registered")
        embed_weight = compiled.embedding_weight
        if embed_weight is None:
            embed_weight = self._embedding_cache.get(model.config.model_id)
        if embed_weight is None:
            embed_weight = compiled.weight_store.load_tensor("embed.weight").contiguous()
            if embed_weight.ndim != 2:
                raise ValueError(f"embed.weight must be rank-2, got shape={tuple(embed_weight.shape)}")
            if int(embed_weight.shape[0]) != model.config.vocab_size:
                raise ValueError(
                    f"embed.weight vocab size must be {model.config.vocab_size}, "
                    f"got {int(embed_weight.shape[0])}"
                )
            if int(embed_weight.shape[1]) != model.config.hidden_size:
                raise ValueError(
                    f"embed.weight hidden size must be {model.config.hidden_size}, "
                    f"got {int(embed_weight.shape[1])}"
                )
        compiled.embedding_weight = embed_weight
        self._embedding_cache[model.config.model_id] = embed_weight

        flat_ids = token_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        embeddings = embed_weight.index_select(0, flat_ids)
        return embeddings.reshape(*token_ids.shape, model.config.hidden_size).to(device=token_ids.device)

    def release_finished_requests(self, request_ids: Iterable[str]) -> None:
        """Release runner-local DeepSeekV4 cache ownership metadata."""
        for runner in self._runners.values():
            release = getattr(runner, "release_finished_requests", None)
            if callable(release):
                release(request_ids)

    def _create_runner(self, model_id: str, compiled: object) -> ModelRunner:
        """Create the DeepSeekV4 runtime runner."""
        if not isinstance(compiled, DeepSeekV4CompiledKernels):
            raise TypeError("DeepSeekV4PyptoExecutor requires DeepSeekV4 compiled metadata.")
        return DeepSeekV4ModelRunner(compiled=compiled)

    def _compile_model(self, model: RuntimeModel) -> DeepSeekV4CompiledKernels:
        """Validate DeepSeekV4 W8A8 metadata and return runner artifacts.

        The current pypto-lib DeepSeekV4 programs are single-layer kernels. This
        method intentionally validates and packages the serving contract without
        pretending those kernels are already a full-model generator.
        """
        metadata = model.extra
        if metadata.get("family") != "deepseek_v4":
            raise ValueError("DeepSeekV4PyptoExecutor received a non-DeepSeekV4 model")
        if metadata.get("checkpoint_format") != "w8a8-compressed-tensors":
            raise ValueError("DeepSeekV4PyptoExecutor requires the W8A8 compressed-tensors checkpoint")

        if model.runtime.num_speculative_tokens != self._num_speculative_tokens:
            raise ValueError(
                "DeepSeekV4 executor/runtime MTP depth mismatch: "
                f"executor={self._num_speculative_tokens}, "
                f"runtime={model.runtime.num_speculative_tokens}"
            )
        # Autoregressive decode keeps the established eight-token tile. MTP uses
        # a 16-token specialization and the smallest power-of-two request-local
        # sequence that can cover one target-verification chunk.
        layout = deepseek_v4_decode_layout(self._num_speculative_tokens)
        if self._expert_cache_bytes:
            from pypto.runtime import DistributedWorker

            if not callable(getattr(DistributedWorker, "mapped_host_tensor", None)):
                raise RuntimeError("DeepSeek V4 expert offload requires a runtime with mapped_host_tensor")
            layout = replace(layout, ranks=len(self._device_ids))
        if layout.prefill_seq != int(self._kernel_contract.prefill_tile_tokens):
            raise ValueError(
                "DeepSeekV4 serving/kernel prefill tile mismatch: "
                f"layout={layout.prefill_seq}, "
                f"kernel={self._kernel_contract.prefill_tile_tokens}"
            )
        if (
            layout.prefill_batch
            != self._kernel_contract.max_prefill_requests_per_partition
        ):
            raise ValueError(
                "DeepSeekV4 serving/kernel prefill partition width mismatch: "
                f"layout={layout.prefill_batch}, "
                f"kernel={self._kernel_contract.max_prefill_requests_per_partition}"
            )
        layout.validate_runtime(model.config, model.runtime, self._device_ids)
        compress_ratios = tuple(int(ratio) for ratio in metadata["compress_ratios"])
        if len(compress_ratios) < model.config.num_hidden_layers + 1:
            raise ValueError(
                "DeepSeekV4 compress_ratios must include hidden layers plus a draft/final entry"
            )
        config_data = metadata.get("config_data", {})
        n_routed_experts = int(config_data.get("n_routed_experts", 256)) if isinstance(config_data, dict) else 256
        num_hash_layers = int(config_data.get("num_hash_layers", 3)) if isinstance(config_data, dict) else 3
        layer_plan = build_deepseek_v4_layer_plan(
            compress_ratios=compress_ratios,
            num_hidden_layers=model.config.num_hidden_layers,
            num_hash_layers=num_hash_layers,
        )
        weight_map = dict(metadata["weight_map"])
        weight_store = DeepSeekV4WeightStore(model_dir=str(metadata["model_dir"]), weight_map=weight_map)
        weight_store.validate_startup_contract(
            num_hidden_layers=model.config.num_hidden_layers,
            n_routed_experts=n_routed_experts,
            compress_ratios=compress_ratios,
            num_hash_layers=num_hash_layers,
        )
        if self._num_speculative_tokens:
            weight_store.validate_mtp_startup_contract(n_routed_experts=n_routed_experts)

        layer_compress_ratios = tuple(layer.compress_ratio for layer in layer_plan)
        prepacked_layer_weights: DeepSeekV4StackedLayerWeights | None = None
        if self._compile_kernels:
            prepacked_layer_weights = weight_store.load_prepacked_stacked_layer_weights(
                ranks=layout.ranks,
                n_routed_experts=n_routed_experts,
                compress_ratios=layer_compress_ratios,
                num_hash_layers=num_hash_layers,
                **({"allow_cold": True} if self._expert_cache_bytes else {}),
            )

        prefill = None
        decode = None
        mtp_decode = None
        mtp_prefill = None
        freqs_cos = freqs_sin = None
        offload_slots = 0
        prefill_offload_index = decode_offload_index = None
        initial_expert_cache = None
        if self._expert_cache_bytes:
            if prepacked_layer_weights is None:
                raise ValueError(f"DeepSeek V4 expert offload requires EP{layout.ranks} prepacked weights")
            if n_routed_experts != 256:
                raise ValueError("DeepSeek V4 expert offload requires the 256-expert checkpoint")
            local_experts = n_routed_experts // layout.ranks
            from pypto_serving.model.common.moe_offload import packed_expert_slot_bytes

            slot_bytes = packed_expert_slot_bytes(prepacked_layer_weights.tensors)
            offload_slots = min(self._expert_cache_bytes // slot_bytes, len(layer_plan) * local_experts)
            if offload_slots < local_experts:
                required = local_experts * slot_bytes
                raise ValueError(
                    f"DeepSeek V4 EP{layout.ranks} requires at least {local_experts} expert slots "
                    f"({required} bytes per rank) for one grouped prefill wave"
                )
            modules = self._load_offload_modules(layout, offload_slots, local_experts)
            prefill, prefill_offload_index = self._compile_offload_callable(
                "prefill", modules["prefill_fwd"].l3_prefill_fwd, layout, offload_slots, local_experts,
            )
            decode, decode_offload_index = self._compile_offload_callable(
                "decode", modules["decode_fwd"].l3_decode_fwd, layout, offload_slots, local_experts,
            )
            initial_expert_cache = modules["expert_cache"].initial_expert_cache
        elif self._compile_kernels:
            modules = self._load_kernel_modules(layout)
            prefill = self._compile_l3_callable(
                "deepseek_v4_prefill",
                modules["prefill_fwd"].l3_prefill_fwd,
                layout=layout,
            )
            use_fused_mtp = self._num_speculative_tokens == 1
            decode = self._compile_l3_callable(
                "deepseek_v4_decode_mtp_fused" if use_fused_mtp else "deepseek_v4_decode",
                (
                    modules["decode_fwd_mtp"].l3_decode_fwd_mtp
                    if use_fused_mtp
                    else modules["decode_fwd"].l3_decode_fwd
                ),
                layout=layout,
                runtime_scalar_names=(
                    frozenset({"mtp_num_tokens"}) if use_fused_mtp else None
                ),
            )
            if self._num_speculative_tokens:
                mtp_prefill = self._compile_l3_callable(
                    "deepseek_v4_mtp_prefill",
                    modules["prefill_mtp"].l3_mtp_prefill_fwd,
                    layout=layout,
                    runtime_scalar_names=frozenset({"num_tokens"}),
                )
                if not use_fused_mtp:
                    mtp_decode = self._compile_l3_callable(
                        "deepseek_v4_mtp_decode",
                        modules["decode_mtp"].l3_decode_mtp,
                        layout=layout,
                        runtime_scalar_names=frozenset({"num_tokens"}),
                    )
        if self._compile_kernels:
            freqs_cos, freqs_sin = self._build_rope_tables(
                modules["utils"],
                modules["config"],
            )

        return DeepSeekV4CompiledKernels(
            layout=layout,
            model_dir=str(metadata["model_dir"]),
            weight_map=weight_map,
            weight_store=weight_store,
            prepacked_layer_weights=prepacked_layer_weights,
            compress_ratios=compress_ratios,
            layer_plan=layer_plan,
            kernel_dir=str(self._kernel_dir),
            kernel_contract=self._kernel_contract,
            runtime_model=model,
            prefill=prefill,
            decode=decode,
            mtp_prefill=mtp_prefill,
            mtp_decode=mtp_decode,
            freqs_cos=freqs_cos,
            freqs_sin=freqs_sin,
            platform=self._platform,
            device_id=self._device_ids[0],
            device_ids=self._device_ids,
            n_routed_experts=n_routed_experts,
            num_hash_layers=num_hash_layers,
            num_speculative_tokens=self._num_speculative_tokens,
            offload_slots=offload_slots,
            prefill_offload_resource_index=prefill_offload_index,
            decode_offload_resource_index=decode_offload_index,
            initial_expert_cache=initial_expert_cache,
        )

    def _load_kernel_modules(self, layout: DeepSeekV4CacheLayout) -> dict[str, object]:
        """Import DeepSeekV4 pypto-lib modules with EP fixed to the serving world size."""
        pypto_lib_root = self._kernel_dir.parents[1]
        ranks = layout.ranks
        fwd_layers = DEEPSEEK_V4_FWD_NUM_LAYERS
        with _deepseek_v4_import_context(
            self._kernel_dir,
            pypto_lib_root=pypto_lib_root,
            ep=ranks,
            lm_head_tp=DEEPSEEK_V4_LM_HEAD_TP_SIZE,
            moe_shape="prefill",
            num_layers=fwd_layers,
        ):
            prefill_layer = importlib.import_module("prefill_layer")
            prefill_fwd = importlib.import_module("prefill_fwd")
            prefill_mtp = importlib.import_module("prefill_mtp")
        with _deepseek_v4_import_context(
            self._kernel_dir,
            pypto_lib_root=pypto_lib_root,
            ep=ranks,
            lm_head_tp=DEEPSEEK_V4_LM_HEAD_TP_SIZE,
            moe_shape="decode",
        ):
            config = importlib.import_module("config")
            # pypto-lib freezes B/S into module-level shapes at import. Override
            # the deployment preset before importing any decode program while
            # specializing T with the selected layout while preserving physical
            # cache capacities.
            config.DECODE_BATCH = layout.decode_batch
            config.DECODE_SEQ = layout.decode_seq
            config.DECODE_TOKENS = layout.decode_tokens
            config.MOE_TOKENS = layout.decode_tokens
            config.DECODE_RECV_MAX = ranks * layout.decode_tokens
            config.RECV_MAX = config.DECODE_RECV_MAX
            modules = {"config": config}
            decode_module_names = ["decode_layer", "decode_fwd", "lm_head", "utils"]
            if self._num_speculative_tokens:
                decode_module_names.append("decode_mtp")
            if self._num_speculative_tokens == 1:
                decode_module_names.append("decode_fwd_mtp")
            modules.update(
                {
                    name: importlib.import_module(name)
                    for name in decode_module_names
                }
            )
        modules["prefill_layer"] = prefill_layer
        modules["prefill_fwd"] = prefill_fwd
        modules["prefill_mtp"] = prefill_mtp
        return modules

    def _load_offload_modules(
        self, layout: DeepSeekV4CacheLayout, slots: int, local_experts: int,
    ) -> dict[str, object]:
        ranks = layout.ranks
        imports = partial(
            _deepseek_v4_import_context,
            self._kernel_dir,
            pypto_lib_root=self._kernel_dir.parents[1],
            ep=ranks,
            lm_head_tp=min(ranks, DEEPSEEK_V4_LM_HEAD_TP_SIZE),
            offload_local_experts=local_experts,
        )
        with imports(moe_shape="prefill", num_layers=DEEPSEEK_V4_FWD_NUM_LAYERS):
            config = importlib.import_module("config")
            config.EXPERT_SLOTS = slots
            config.EXPERT_LAYERS = DEEPSEEK_V4_FWD_NUM_LAYERS
            prefill_fwd = importlib.import_module("prefill_fwd")

        with imports(moe_shape="decode"):
            config = importlib.import_module("config")
            config.DECODE_BATCH = layout.decode_batch
            config.DECODE_SEQ = layout.decode_seq
            config.DECODE_TOKENS = config.MOE_TOKENS = layout.decode_tokens
            config.DECODE_RECV_MAX = config.RECV_MAX = ranks * layout.decode_tokens
            config.EXPERT_SLOTS = slots
            config.EXPERT_LAYERS = DEEPSEEK_V4_FWD_NUM_LAYERS
            return {
                "config": config,
                "decode_fwd": importlib.import_module("decode_fwd"),
                "expert_cache": importlib.import_module("expert_cache"),
                "prefill_fwd": prefill_fwd,
                "utils": importlib.import_module("utils"),
            }

    def _compile_offload_callable(
        self, phase: str, jit_fn: object, layout: DeepSeekV4CacheLayout, slots: int, local_experts: int,
    ) -> tuple[DeepSeekV4L3Callable, int]:
        from pypto import ir
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

        name = f"deepseek_v4_offload_{phase}_ep{layout.ranks}_slots{slots}"
        run_config = build_pypto_run_config(
            platform=self._platform,
            device_ids=self._device_ids,
            pypto_build_dir=self._pypto_build_dir,
        )
        parent = Path(run_config.save_kernels_dir or os.environ.get("PYPTO_PROG_BUILD_DIR", "build_output"))
        parent.mkdir(parents=True, exist_ok=True)
        with profile_span(f"DeepSeekV4PyptoExecutor.compile.{name}", cat="executor"):
            program, resource_index = _bind_offload_resources(
                jit_fn.specialize(), phase, layout.ranks, slots, local_experts,
            )
            build_dir = tempfile.mkdtemp(prefix=f"{name}_", dir=parent)
            with _runtime_compile_config(replace(run_config, save_kernels_dir=build_dir)) as config:
                compiled = ir.compile(program, **config.compile_kwargs())
        if not isinstance(compiled, DistributedCompiledProgram):
            raise TypeError(f"{name} did not compile to DistributedCompiledProgram")
        return DeepSeekV4L3Callable(
            compiled=compiled,
            name=name,
            aicpu_thread_num=run_config.distributed_config.aicpu_thread_num,
        ), resource_index

    def _compile_l3_callable(
        self,
        name: str,
        jit_fn: object,
        *,
        layout: DeepSeekV4CacheLayout,
        runtime_scalar_names: frozenset[str] | None = None,
    ) -> DeepSeekV4L3Callable:
        """Compile one fully annotated DeepSeekV4 HOST wrapper.

        The JIT compile + type-check + (optional) cache load-or-compile are
        delegated to the shared :class:`KernelCompiler`; ``runtime_scalar_names``
        feeds the startup-optimisation compile signature. ``layout`` is retained
        on the signature for the call sites but is not needed now that the
        layout-aware fingerprint is gone.
        """
        from pypto.language import RUNTIME  # noqa: PLC0415

        # Runtime scalars (mtp_num_tokens / num_tokens) vary per step, so leave
        # them unspecialized: RUNTIME keeps them out of the compiled artifact and
        # the cache key, like a pl.dynamic extent. Tensor params are read from
        # their annotations, so no sample tensors are required.
        runtime_scalars = (
            {name: RUNTIME for name in runtime_scalar_names}
            if runtime_scalar_names
            else {}
        )
        with profile_span(f"DeepSeekV4PyptoExecutor.compile.{name}", cat="executor"):
            return self._compiler.compile(name, jit_fn, **runtime_scalars)

    def _build_rope_tables(
        self,
        utils_module: object,
        config_module: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build packed SWA and compressed DeepSeek-V4 RoPE profiles.

        The profile is a property of each attention layer: SWA layers (including
        the MTP draft layer) use ratio zero, while CSA/HCA layers use the YaRN
        compressed profile shared by ratios four and 128.
        """
        swa_cos, swa_sin = utils_module.build_rope_tables(
            config_module.FLASH, 0, dtype=torch.bfloat16
        )
        compressed_cos, compressed_sin = utils_module.build_rope_tables(
            config_module.FLASH, 4, dtype=torch.bfloat16
        )
        return (
            torch.stack((swa_cos, compressed_cos), dim=0).contiguous().cpu(),
            torch.stack((swa_sin, compressed_sin), dim=0).contiguous().cpu(),
        )
