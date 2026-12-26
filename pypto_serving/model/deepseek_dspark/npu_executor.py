# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PyPTO executor for the DSpark DeepSeek-V4-Flash target kernels.

Compiles the role's programs from ``pypto-lib/models/deepseek_v4_flash_dspark``
with local attention TP, independent head TP and an EP-wide world, then hands
them to :class:`DSparkModelRunner`. The DSpark kernels freeze
their shapes from ``sys.argv`` at import, so every import runs inside
``_dspark_import_context``; the module names collide with the MTP variant's
(``config``, ``decode_moe``, ``lm_head`` ...). Each load temporarily shadows
all top-level kernel names and restores the previous modules on exit.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from threading import RLock

import torch

from pypto_serving.config.types import EplbConfig, RuntimeModel
from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.pypto_executor import PyptoExecutor as CorePyptoExecutor
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.common.runner.model_runner import ModelRunner
from pypto_serving.model.deepseek_dspark.npu_runner import (
    DSPARK_FWD_NUM_LAYERS,
    DSPARK_NOISE_TOKEN_ID,
    DSPARK_RANKS,
    DSparkCacheLayout,
    DSparkCompiledKernels,
    DSparkRopeTables,
    DSparkModelRunner,
    build_dspark_layer_plan,
)
from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore
from pypto_serving.tools.profile import profile_span

_DSPARK_KERNEL_DIRNAME = "deepseek_v4_flash_dspark"

# DSpark imports temporarily change process-wide arguments, paths and module bindings.
_DSPARK_IMPORT_LOCK = RLock()


def _find_pypto_lib_dspark_dir(pypto_lib_root: str | None = None) -> Path:
    """Find the DSpark kernel directory."""
    if pypto_lib_root is None:
        pypto_lib_root = os.environ.get("PYPTO_LIB_ROOT")
    if pypto_lib_root:
        candidate = Path(pypto_lib_root) / "models" / _DSPARK_KERNEL_DIRNAME
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(
            f"DSpark kernel directory not found under PYPTO_LIB_ROOT={pypto_lib_root!r}"
        )
    start_dir = Path(__file__).resolve().parent
    for directory in (start_dir, *start_dir.parents):
        candidate = directory / "pypto-lib" / "models" / _DSPARK_KERNEL_DIRNAME
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Cannot locate DSpark kernels. Run from a checkout with pypto-lib available "
        "or set PYPTO_LIB_ROOT to a pypto-lib checkout."
    )


@contextlib.contextmanager
def _dspark_import_context(
    kernel_dir: Path,
    *,
    pypto_lib_root: Path,
    layout: DSparkCacheLayout,
    weight_bank_size: int,
    enable_eplb: bool = False,
    num_redundant_experts: int = 0,
    hbg_program_context_limit: int = 0,
):
    """Import kernels with one node's independent attention and head shapes."""
    old_argv = sys.argv
    old_path = list(sys.path)
    missing = object()
    # Transitive imports also freeze config values. Discover them in the selected
    # Lib checkout so new kernel files cannot silently reuse a previous runtime.
    names = {path.stem for path in kernel_dir.glob("*.py") if path.name != "__init__.py"}
    old_modules = {name: sys.modules.get(name, missing) for name in names}
    sys.argv = [
        "pypto-serving-dspark",
        "--tp", str(layout.tp_size),
        "--lm-head-tp", str(layout.lm_head_tp_size),
        "--ep", str(layout.ranks),
        # EP fixes the composed world; attention DP is not head DP.
        "--dp", str(layout.partitions),
        "--weight-bank-size", str(int(weight_bank_size)),
    ]
    if enable_eplb:
        sys.argv.extend(("--enable-eplb", "--num-redundant-experts", str(num_redundant_experts)))
    sys.path[:0] = [str(kernel_dir), str(pypto_lib_root)]
    try:
        for name in names:
            sys.modules.pop(name, None)
        # Small standalone programs must not depend on importing MoE first to
        # replace config's default EP=8 with the requested topology.
        config = importlib.import_module("config")
        if hbg_program_context_limit:
            if not hasattr(config, "HBG_PROGRAM_CONTEXT_LIMIT"):
                raise RuntimeError("DSpark HBG requires pypto-lib kernels with HBG_PROGRAM_CONTEXT_LIMIT support")
            config.HBG_PROGRAM_CONTEXT_LIMIT = hbg_program_context_limit
        config.EP = layout.ranks
        config.TP = layout.tp_size
        config.DP = layout.partitions
        config.DSPARK_SPEC_TOKENS = layout.draft_tokens
        config.DECODE_SEQ = layout.decode_seq
        config.HCA_STATE_BLOCKS_PER_REQUEST = (128 + layout.decode_seq + 7) // 8
        config.CSA_STATE_BLOCKS_PER_REQUEST = layout.csa_state_table_blocks
        config.CSA_INNER_STATE_BLOCKS_PER_REQUEST = layout.csa_state_table_blocks
        # Lib derives owner, drafter and head extents from B/S at import.
        # Configure the existing 16-request owner tile instead of inheriting
        # B=64 at TP1 and quadrupling padded workspaces and filler execution.
        config.DECODE_BATCH = layout.decode_batch
        config.DECODE_TOKENS = layout.decode_tokens
        config.MOE_TOKENS = layout.moe_tokens
        config.DECODE_RECV_MAX = layout.ranks * layout.moe_tokens
        config.RECV_MAX = config.DECODE_RECV_MAX
        for state in ("HCA", "CSA", "CSA_INNER"):
            setattr(config, f"{state}_STATE_PHYSICAL_BLOCKS",
                    layout.decode_batch * getattr(config, f"{state}_STATE_BLOCKS_PER_REQUEST"))
        yield
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
        for module_name, module in old_modules.items():
            if module is missing:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = module


def load_dspark_kernel_modules(
    kernel_dir: Path,
    layout: DSparkCacheLayout,
    *,
    speculative: bool = False,
    hbg_program_context_limit: int = 0,
    enable_eplb: bool = False,
    num_redundant_experts: int = 0,
) -> dict[str, object]:
    """Import the DSpark pypto-lib modules with the canonical shapes frozen."""
    pypto_lib_root = kernel_dir.parents[1]
    with _DSPARK_IMPORT_LOCK, _dspark_import_context(
        kernel_dir,
        pypto_lib_root=pypto_lib_root,
        layout=layout,
        weight_bank_size=DSPARK_FWD_NUM_LAYERS,
        hbg_program_context_limit=hbg_program_context_limit,
        enable_eplb=enable_eplb,
        num_redundant_experts=num_redundant_experts,
    ):
        config = importlib.import_module("config")
        utils = importlib.import_module("utils")
        decode_fwd = importlib.import_module("decode_fwd")
        prefill_fwd = importlib.import_module("prefill_fwd")
        modules: dict[str, object] = {
            "config": config,
            "utils": utils,
            "decode_fwd": decode_fwd,
            "prefill_fwd": prefill_fwd,
            "prefill_state": importlib.import_module("prefill_state"),
            "prefill_bootstrap": importlib.import_module("prefill_bootstrap"),
            "prefill_bootstrap_metadata": importlib.import_module("prefill_bootstrap_metadata"),
            "eplb": importlib.import_module("eplb"),
        }
        if speculative:
            modules["prefill_bootstrap_one_l2"] = importlib.import_module("prefill_bootstrap_one_l2")
            modules["dspark_drafter"] = importlib.import_module("dspark_drafter")
            modules["dspark_markov"] = importlib.import_module("dspark_markov")
            modules["decode_fwd_dspark"] = importlib.import_module(
                "decode_fwd_dspark"
            )
        shapes = [
            ("Decode owner rows", decode_fwd.MOE_TOKENS, layout.moe_tokens),
            ("LM-head rows", decode_fwd.MAX_LOGIT_ROWS, layout.max_logit_rows),
            ("LM-head TP", decode_fwd.LM_HEAD_TP_SIZE, layout.lm_head_tp_size),
        ]
        if speculative:
            fused = modules["decode_fwd_dspark"]
            shapes.extend((
                ("Decode group batch", fused.DECODE_BATCH, layout.decode_batch),
                ("Decode local batch", fused.LOCAL_DECODE_BATCH, layout.decode_local_batch),
                ("drafter rows", modules["dspark_drafter"].T, layout.moe_tokens),
                ("drafter batch", modules["dspark_drafter"].DSPARK_MAX_BATCH, layout.decode_local_batch),
                ("Markov rows", modules["dspark_markov"].DSPARK_MOE_TOKENS, layout.moe_tokens),
                ("bootstrap batch", modules["prefill_bootstrap_one_l2"].DRAFTER_DSPARK_MAX_BATCH,
                 layout.decode_local_batch),
            ))
        for name, actual, expected in shapes:
            if actual != expected:
                raise ValueError(f"DSpark Lib {name}={actual} does not match Serving capacity={expected}")
    return modules


class DeepSeekV4DSparkPyptoExecutor(CorePyptoExecutor):
    """PyPTO executor boundary for DSpark target-model serving."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform: str = "a2a3sim",
        device_id: int = 0,
        device_ids: Sequence[int] | None = None,
        pypto_build_dir: str | None = None,
        cache_ranks: int = DSPARK_RANKS,
        tp_size: int = 4,
        lm_head_tp_size: int = 4,
        execution_role: str = "mixed",
        compile_kernels: bool = False,
        num_speculative_tokens: int = 0,
        capture_prefill_tail: bool = False,
        runner_extension_factory=None,
        eplb_config: EplbConfig | None = None,
    ) -> None:
        worker_device_ids = tuple(device_ids) if device_ids is not None else (int(device_id),)
        super().__init__(
            kv_cache_manager,
            platform=platform,
            device_ids=worker_device_ids,
            pypto_build_dir=pypto_build_dir,
        )
        self._kernel_dir = _find_pypto_lib_dspark_dir()
        self._compile_kernels = bool(compile_kernels)
        self._num_speculative_tokens = int(num_speculative_tokens)
        self._capture_prefill_tail = bool(capture_prefill_tail)
        # The serving topology is flag-driven: --ep is the rank count and this
        # layout freezes every rank-derived axis (kernel import arguments,
        # scheduler cache partitions, packed-prefill capacity) from it.
        self._topology_layout = DSparkCacheLayout.for_ranks(
            cache_ranks, tp_size=tp_size, lm_head_tp_size=lm_head_tp_size,
            num_speculative_tokens=num_speculative_tokens,
        )
        if execution_role not in ("mixed", "prefill", "decode"):
            raise ValueError("invalid DSpark execution role")
        self._execution_role = execution_role
        self._runner_extension_factory = runner_extension_factory
        self._eplb_config = eplb_config or EplbConfig()
        if self._eplb_config.enabled:
            self._eplb_config.validate_topology(
                logical_experts=256, ranks=cache_ranks, tp_size=tp_size, execution_role=execution_role,
            )
        self._embedding_cache: dict[str, torch.Tensor] = {}
        self._compiler_runtime = "tensormap_and_ringbuffer"
        self._compiler = self._make_compiler(self._compiler_runtime)

    def _make_compiler(self, runtime: str) -> KernelCompiler:
        return KernelCompiler(
            run_config=build_pypto_run_config(
                platform=self._platform,
                device_ids=self._device_ids,
                pypto_build_dir=self._pypto_build_dir,
                runtime=runtime,
            ),
            canonicalize_devices=True,
        )

    @property
    def eplb_enabled(self) -> bool:
        return self._eplb_config.enabled

    @property
    def eplb_config(self) -> EplbConfig:
        return self._eplb_config

    def take_ready_eplb_plan(self, model: RuntimeModel):
        return self._runners[model.config.model_id].take_ready_eplb_plan()

    def validate_eplb_plan(self, model: RuntimeModel, plan) -> None:
        self._runners[model.config.model_id].validate_eplb_plan(plan)

    def apply_eplb_plan(self, model: RuntimeModel, plan) -> None:
        self._runners[model.config.model_id].apply_eplb_plan(plan)

    def defer_eplb_plan(self, model: RuntimeModel, plan) -> None:
        self._runners[model.config.model_id]._eplb.defer(plan)

    def eplb_plan_is_current(self, model: RuntimeModel, plan) -> bool:
        from time import monotonic

        return self._runners[model.config.model_id]._eplb._admit(plan, monotonic())

    def record_eplb_pause(self, model: RuntimeModel, plan, seconds: float) -> None:
        self._runners[model.config.model_id]._eplb.record_pause(plan, seconds)

    @property
    def max_prefill_batch_size(self) -> int:
        """Global packed-prefill request capacity."""
        return min(
            (compiled.layout.prefill_batch for compiled in self._compiled.values()),
            default=self._topology_layout.prefill_batch,
        )

    def cache_group_sizes(self, model_id: str) -> dict[str, int]:
        return dict(self._runners[model_id]._cache_group_num_blocks)

    @property
    def max_prefill_requests_per_partition(self) -> int:
        # Admission must fit the metadata buffers of every registered model.
        return min(
            (compiled.layout.prefill_requests for compiled in self._compiled.values()),
            default=self._topology_layout.prefill_requests,
        )

    @property
    def max_prefill_tokens_per_partition(self) -> int:
        return self._topology_layout.prefill_tokens

    @property
    def supports_device_sampling(self) -> bool:
        """The kernels sample greedily on device for both dispatch classes."""
        return True

    @property
    def supports_device_decode_embedding(self) -> bool:
        """Decode embeds token ids from the resident table on device."""
        return True

    @property
    def supports_async_decode_prepare(self) -> bool:
        """Pipeline Host-only decode planning when every runner supports it."""
        return super().supports_async_decode_prepare

    def try_prefill_dispatch_preflight(self, model, batch, prepared, generation):
        runner = self._runners[model.config.model_id]
        return runner.try_prefill_dispatch_preflight(batch, prepared, generation)

    def dispatch_prepared_prefill(self, model, batch, prepared, *, preflight=None, generation=None):
        if preflight is None:
            return super().dispatch_prepared_prefill(model, batch, prepared)
        return super().dispatch_prepared_prefill(model, batch, prepared,
                                                preflight=preflight, generation=generation)

    def prepare_mixed_decode(self, model: RuntimeModel, batch, *, buffer_slot: int):
        runner = self._runners[model.config.model_id]
        return runner.prepare_mixed_decode(model, batch, buffer_slot=buffer_slot)

    def stage_prefill_embedding_in_slot(self, model: RuntimeModel, scheduled: Sequence, *, buffer_slot: int):
        runner = self._runners[model.config.model_id]
        return runner.stage_prefill_embedding_in_slot(model, scheduled, buffer_slot=buffer_slot)

    def supports_mixed_prefill_descriptors(self, model: RuntimeModel) -> bool:
        runner = self._runners.get(model.config.model_id)
        return runner is not None and runner.supports_mixed_prefill_descriptors(model)

    def lower_mixed_prefill_descriptors(self, model: RuntimeModel, batch, *, buffer_slot: int):
        runner = self._runners[model.config.model_id]
        return runner.lower_mixed_prefill_descriptors(model, batch, buffer_slot=buffer_slot)

    def run_prefill_with_staged_embedding(
        self, model: RuntimeModel, batch, *, buffer_slot: int, staged_embedding, mixed_descriptors=None,
    ):
        runner = self._runners[model.config.model_id]
        with profile_span("PyptoExecutor.run_prefill_in_slot", cat="executor",
                          args={"model_id": model.config.model_id, "batch_size": len(batch.request_ids)}):
            return runner.run_prefill_in_slot(
                model, batch, buffer_slot=buffer_slot, staged_embedding=staged_embedding,
                mixed_descriptors=mixed_descriptors,
            )

    def lookup_prefill_embeddings_with_staged(self, model: RuntimeModel, token_ids: torch.Tensor,
                                              staged_embedding) -> torch.Tensor:
        """Reuse the host gather only for the same table and packed token sequence."""
        compiled = self._compiled.get(model.config.model_id)
        if (compiled is not None
                and staged_embedding.weight is compiled.embedding_weight
                and token_ids.device.type == "cpu"
                and token_ids.dtype == torch.long
                and torch.equal(token_ids, staged_embedding.token_ids)):
            return staged_embedding.embeddings
        return self.lookup_embeddings(model, token_ids)

    def lookup_embeddings(self, model: RuntimeModel, token_ids: torch.Tensor) -> torch.Tensor:
        """Prefill embedding lookup from the lazily loaded DSpark table."""
        runner = self._runners.get(model.config.model_id)
        if runner is None:
            raise RuntimeError(f"DSpark model {model.config.model_id!r} is not registered")
        embed_weight = self._compiled[model.config.model_id].embedding_weight
        if embed_weight is None:
            embed_weight = self._embedding_cache.get(model.config.model_id)
        if embed_weight is None:
            embed_weight = (
                self._compiled[model.config.model_id]
                .weight_store.load_tensor("embed.weight")
                .contiguous()
            )
            if embed_weight.ndim != 2:
                raise ValueError(
                    f"embed.weight must be rank-2, got shape={tuple(embed_weight.shape)}"
                )
        self._compiled[model.config.model_id].embedding_weight = embed_weight
        self._embedding_cache[model.config.model_id] = embed_weight
        flat_ids = token_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        embeddings = embed_weight.index_select(0, flat_ids)
        return embeddings.reshape(*token_ids.shape, model.config.hidden_size).to(
            device=token_ids.device
        )

    def release_finished_requests(self, request_ids: Iterable[str]) -> None:
        """Forward request release to the runners (a no-op in M1)."""
        for runner in self._runners.values():
            release = getattr(runner, "release_finished_requests", None)
            if callable(release):
                release(request_ids)

    def _create_runner(self, model_id: str, compiled: object) -> ModelRunner:
        """Create the DSpark runtime runner."""
        if not isinstance(compiled, DSparkCompiledKernels):
            raise TypeError("DeepSeekV4DSparkPyptoExecutor requires DSpark compiled metadata.")
        return DSparkModelRunner(compiled=compiled, extension_factory=self._runner_extension_factory,
                                 execution_role=self._execution_role)

    def runtime_extensions(self):
        """Return explicitly configured runner services after model registration."""
        return tuple(runner.runtime_extension for runner in self._runners.values()
                     if runner.runtime_extension is not None)

    def _compile_model(self, model: RuntimeModel) -> DSparkCompiledKernels:
        """Validate DSpark metadata and compile the role's L3 programs."""
        metadata = model.extra
        if metadata.get("family") != "deepseek_v4":
            raise ValueError("DeepSeekV4DSparkPyptoExecutor received a non-DeepSeekV4 model")
        if metadata.get("checkpoint_format") != "w8a8-compressed-tensors":
            raise ValueError(
                "DeepSeekV4DSparkPyptoExecutor requires the W8A8 compressed-tensors checkpoint"
            )
        layout = replace(
            self._topology_layout,
            max_seq_len=model.runtime.max_seq_len,
            prefill_batch=min(
                model.runtime.max_batch_size, self._topology_layout.prefill_batch
            ),
            prefill_requests=min(
                model.runtime.max_batch_size, self._topology_layout.prefill_requests
            ),
        )
        layout.validate_runtime(model.config, model.runtime, self._device_ids)
        compress_ratios = tuple(int(ratio) for ratio in metadata["compress_ratios"])
        if len(compress_ratios) < model.config.num_hidden_layers + 1:
            raise ValueError(
                "DSpark compress_ratios must include one entry per hidden layer plus "
                "the drafter/final entries"
            )
        config_data = metadata.get("config_data", {})
        n_routed_experts = (
            int(config_data.get("n_routed_experts", 256)) if isinstance(config_data, dict) else 256
        )
        eplb_placement = None
        if self._eplb_config.enabled:
            from pypto_serving.model.common.eplb.state import Placement

            self._eplb_config.validate_topology(
                logical_experts=n_routed_experts, ranks=layout.ranks,
                tp_size=layout.tp_size, execution_role=self._execution_role,
            )
            eplb_placement = Placement.initial(
                layers=model.config.num_hidden_layers, logical_experts=n_routed_experts, ranks=layout.ranks,
                redundant_experts=self._eplb_config.num_redundant_experts,
            )
        num_hash_layers = (
            int(config_data.get("num_hash_layers", 3)) if isinstance(config_data, dict) else 3
        )
        layer_plan = build_dspark_layer_plan(
            compress_ratios=compress_ratios,
            num_hidden_layers=model.config.num_hidden_layers,
            num_hash_layers=num_hash_layers,
        )
        weight_map = dict(metadata["weight_map"])
        weight_store = DSparkWeightStore(
            model_dir=str(metadata["model_dir"]), weight_map=weight_map
        )
        weight_store.validate_startup_contract(
            num_hidden_layers=model.config.num_hidden_layers,
            n_routed_experts=n_routed_experts,
            compress_ratios=compress_ratios,
            num_hash_layers=num_hash_layers,
        )
        speculative = self._num_speculative_tokens > 0
        drafter = None
        markov = None
        state_prepare = None
        state_accept = None
        state_commit = None
        if speculative:
            self._validate_drafter_config(model, config_data)
            # The drafter weights are required (and loaded) only with speculation.
            weight_store.validate_drafter_startup_contract(
                n_routed_experts=n_routed_experts
            )

        prefill = None
        prefill_capture = None
        prefill_extract = None
        prefill_extract_batched = None
        prefill_publish = None
        bootstrap_tokens = None
        bootstrap_metadata = None
        bootstrap_one_l2 = None
        normal_speculation = speculative and os.environ.get("PYPTO_DSPARK_BOOTSTRAP_METADATA_DEVICE") != "0"
        prefill_async_flag = os.environ.get("PYPTO_DSPARK_PREFILL_ASYNC")
        source_only = self._execution_role == "prefill" and self._capture_prefill_tail
        prefill_async = (prefill_async_flag == "1" or (prefill_async_flag is None and (normal_speculation or source_only)))
        device_bootstrap_metadata = speculative and (
            os.environ.get("PYPTO_DSPARK_BOOTSTRAP_METADATA_DEVICE") == "1" or (normal_speculation and prefill_async)
        )
        bootstrap_one_l2_flag = os.environ.get("PYPTO_DSPARK_BOOTSTRAP_ONE_L2")
        bootstrap_one_l2_enabled = (
            bootstrap_one_l2_flag == "1" or (bootstrap_one_l2_flag is None and normal_speculation and prefill_async)
        )
        if bootstrap_one_l2_enabled and not device_bootstrap_metadata:
            raise ValueError("One-L2 DSpark bootstrap requires device bootstrap metadata")
        device_bootstrap = device_bootstrap_metadata or (
            speculative and os.environ.get("PYPTO_DSPARK_BOOTSTRAP_DEVICE") == "1"
        )
        prefill_device_tail = self._capture_prefill_tail or (speculative and (
            device_bootstrap or os.environ.get("PYPTO_DSPARK_PREFILL_TAIL_DEVICE") == "1"
        ))
        if prefill_async and ((not speculative and not source_only)
                              or (device_bootstrap and not device_bootstrap_metadata)):
            raise ValueError("Async DSpark prefill requires speculation or target-only source capture; bootstrap needs metadata")
        decode = None
        eplb_transfer = None
        rope: DSparkRopeTables | None = None
        if self._compile_kernels:
            if self._compiler_runtime != model.runtime.chip_runtime:
                self._compiler = self._make_compiler(model.runtime.chip_runtime)
                self._compiler_runtime = model.runtime.chip_runtime
            modules = self._load_kernel_modules(
                layout, speculative=speculative,
                hbg_program_context_limit=model.runtime.max_seq_len if model.runtime.chip_runtime == "host_build_graph" else 0,
            )
            if eplb_placement is not None:
                from pypto_serving.model.deepseek_dspark.eplb_abi import validate_kernel_contract

                validate_kernel_contract(modules, eplb_placement)
            suffix = "_eplb" if self._eplb_config.enabled else ""
            if self._execution_role != "decode":
                prefill = self._compile_l3_callable(
                    "dspark_prefill", getattr(modules["prefill_fwd"], "l3_prefill_fwd" + suffix),
                )
            if prefill_device_tail:
                prefill_capture = self._compile_l3_callable(
                    "dspark_prefill_capture", modules["prefill_state"].l3_capture_prefill_tail
                )
                if speculative:
                    prefill_extract = self._compile_l3_callable(
                        "dspark_prefill_extract", modules["prefill_state"].l3_extract_prefill_tail
                    )
                if device_bootstrap_metadata:
                    prefill_extract_batched = self._compile_l3_callable(
                        "dspark_prefill_extract_batched", modules["prefill_state"].l3_extract_prefill_tails
                    )
            if speculative:
                decode = self._compile_l3_callable(
                    "dspark_decode_one_l2",
                    getattr(modules["decode_fwd_dspark"], "l3_decode_fwd_dspark" + suffix),
                )
            elif self._execution_role != "prefill":
                decode = self._compile_l3_callable(
                    "dspark_decode", getattr(modules["decode_fwd"], "l3_decode_fwd" + suffix),
                )
            if eplb_placement is not None:
                transfer = modules["eplb"].make_eplb_transfer(
                    ranks=layout.ranks, local_slots=eplb_placement.local_slots,
                    hidden_size=model.config.hidden_size,
                    intermediate_size=int(config_data["moe_intermediate_size"]),
                )
                eplb_transfer = self._compile_l3_callable("dspark_eplb_transfer", transfer)
            if device_bootstrap:
                bootstrap_tokens = self._compile_l3_callable(
                    "dspark_bootstrap_tokens", modules["prefill_bootstrap"].l3_prepare_bootstrap_tokens
                )
                prefill_publish = self._compile_l3_callable(
                    "dspark_bootstrap_publish", modules["prefill_bootstrap"].l3_publish_bootstrap
                )
                if device_bootstrap_metadata:
                    bootstrap_metadata = self._compile_l3_callable(
                        "dspark_bootstrap_metadata", modules["prefill_bootstrap_metadata"].l3_prepare_bootstrap_metadata
                    )
                    if bootstrap_one_l2_enabled:
                        bootstrap_one_l2 = self._compile_l3_callable(
                            "dspark_bootstrap_one_l2_batched",
                            modules["prefill_bootstrap_one_l2"].l3_bootstrap_one_l2,
                        )
            if speculative:
                # The fused decode program owns every recurrent decode stage,
                # but prefill still needs one standalone draft step to seed
                # the first draft tokens. pypto-lib#1314 folded the integrated
                # draft-step+markov+state program away, so the pair now
                # dispatches split: the bare drafter, then the standalone
                # markov sampler; the persistent device state is published by
                # the runner's host copy after the first draft read.
                drafter = self._compile_l3_callable(
                    "dspark_drafter_bootstrap",
                    modules["dspark_drafter"].l3_dspark_drafter,
                )
                markov = self._compile_l3_callable(
                    "dspark_markov_sample",
                    modules["dspark_markov"].l3_distributed_markov_sample,
                )
            rope = self._build_rope_tables(
                modules["utils"],
                modules["config"],
                max_position=int(model.runtime.max_seq_len),
            )

        return DSparkCompiledKernels(
            layout=layout,
            model_dir=str(metadata["model_dir"]),
            weight_map=weight_map,
            weight_store=weight_store,
            compress_ratios=compress_ratios,
            layer_plan=layer_plan,
            kernel_dir=str(self._kernel_dir),
            runtime_model=model,
            eplb_config=self._eplb_config,
            eplb_placement=eplb_placement,
            eplb_transfer=eplb_transfer,
            execution_role=self._execution_role,
            prefill=prefill,
            prefill_async=prefill_async,
            bootstrap_one_l2_enabled=bootstrap_one_l2_enabled,
            prefill_capture=prefill_capture,
            prefill_extract=prefill_extract,
            prefill_extract_batched=prefill_extract_batched,
            prefill_publish=prefill_publish,
            bootstrap_tokens=bootstrap_tokens,
            bootstrap_metadata=bootstrap_metadata,
            bootstrap_one_l2=bootstrap_one_l2,
            decode=decode,
            drafter=drafter,
            markov=markov,
            state_prepare=state_prepare,
            state_accept=state_accept,
            state_commit=state_commit,
            decode_device_state_fused=speculative,
            # The integrated draft-step program the fused drafter dispatch
            # relied on is gone (pypto-lib#1314); the runner's split path
            # dispatches the bare drafter and the markov sampler separately.
            draft_device_state_fused=False,
            decode_full_fused=speculative,
            num_speculative_tokens=self._num_speculative_tokens,
            rope=rope,
            platform=self._platform,
            device_id=self._device_ids[0],
            device_ids=self._device_ids,
            n_routed_experts=n_routed_experts,
            num_hash_layers=num_hash_layers,
        )

    def _validate_drafter_config(self, model: RuntimeModel, config_data: object) -> None:
        """Reject checkpoints whose drafter metadata contradicts the kernels."""
        if not isinstance(config_data, dict):
            raise ValueError("DSpark speculation requires the checkpoint config data")
        hidden_layers = int(model.config.num_hidden_layers)
        expected_layers = (hidden_layers - 3, hidden_layers - 2, hidden_layers - 1)
        target_layers = tuple(int(layer) for layer in config_data.get("dspark_target_layer_ids", ()))
        if target_layers != expected_layers:
            raise ValueError(
                "DSpark speculation taps the model's final three layers "
                f"{expected_layers}; the checkpoint declares {target_layers}"
            )
        noise_token = int(config_data.get("dspark_noise_token_id", -1))
        if noise_token != DSPARK_NOISE_TOKEN_ID:
            raise ValueError(
                f"DSpark noise token {noise_token} does not match the serving "
                f"staging constant {DSPARK_NOISE_TOKEN_ID}"
            )
        if int(config_data.get("dspark_markov_rank", -1)) <= 0:
            raise ValueError("DSpark speculation requires a positive dspark_markov_rank")

    def _load_kernel_modules(
        self, layout: DSparkCacheLayout, *, speculative: bool = False, hbg_program_context_limit: int = 0
    ) -> dict[str, object]:
        """Import the DSpark pypto-lib modules with the canonical shapes frozen."""
        return load_dspark_kernel_modules(
            self._kernel_dir,
            layout,
            speculative=speculative,
            hbg_program_context_limit=hbg_program_context_limit,
            enable_eplb=self._eplb_config.enabled,
            num_redundant_experts=self._eplb_config.num_redundant_experts,
        )

    def _compile_l3_callable(self, name: str, jit_fn: object):
        """Compile one fully annotated DSpark HOST wrapper."""
        with profile_span(f"DeepSeekV4DSparkPyptoExecutor.compile.{name}", cat="executor"):
            return self._compiler.compile(name, jit_fn)

    def _build_rope_tables(
        self,
        utils_module: object,
        config_module: object,
        *,
        max_position: int,
    ) -> DSparkRopeTables:
        """Build the four position-indexed rope base tables.

        The rows are gathered per step by the runner, so one full table per
        rope profile (uncompressed, ratio-4 YaRN, ratio-128 YaRN, and the
        half-width FP32 HCA compressor variant) covers both dispatch classes.
        """
        model_config = config_module.FLASH
        positions = torch.arange(max_position, dtype=torch.int64)

        def build(ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
            cos, sin = utils_module.token_local_rope(
                model_config,
                ratio,
                positions,
                max_seq_len=max_position,
                dtype=torch.bfloat16,
            )
            return cos.contiguous(), sin.contiguous()

        swa_cos, swa_sin = build(0)
        ratio4_cos, ratio4_sin = build(4)
        ratio128_cos, ratio128_sin = build(128)
        return DSparkRopeTables(
            max_position=max_position,
            swa_cos=swa_cos,
            swa_sin=swa_sin,
            ratio4_cos=ratio4_cos,
            ratio4_sin=ratio4_sin,
            ratio128_cos=ratio128_cos,
            ratio128_sin=ratio128_sin,
            ratio128_half_cos=ratio128_cos[:, :32].float().contiguous(),
            ratio128_half_sin=ratio128_sin[:, :32].float().contiguous(),
        )
