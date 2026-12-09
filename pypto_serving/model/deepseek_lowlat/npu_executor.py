# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and register the TP8 DeepSeek V4 lowlat programs."""

import contextlib
from dataclasses import dataclass, field, replace
import importlib
import json
import os
from pathlib import Path
import sys
import threading

from pypto import CacheConfig

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.pypto_executor import PyptoExecutor
from pypto_serving.model.common.executor.utils import build_pypto_run_config

from .cache_capacity import LowlatCapacityPlan
from .contract import LowlatServingContract, validate_sampling
from .task_args import parameter_rows


class DeepSeekV4LowlatPyptoExecutor(PyptoExecutor):
    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform="a2a3",
        device_id=0,
        device_ids=None,
        pypto_build_dir=None,
        target_tp_size=8,
        lm_head_tp_size=8,
        num_speculative_tokens=5,
        compile_kernels=True,
        cache_initialization="on-demand",
        prefix_cache_namespace="",
    ):
        devices = tuple(device_ids) if device_ids is not None else (device_id,)
        if (
            len(devices) != 8
            or len(set(devices)) != 8
            or (target_tp_size, lm_head_tp_size) != (8, 8)
            or type(num_speculative_tokens) is not int or num_speculative_tokens != 5
        ):
            raise ValueError("lowlat requires TP8, head TP8, eight distinct devices and K=5")
        if not compile_kernels:
            raise ValueError("lowlat requires actual compiled kernels")
        super().__init__(
            kv_cache_manager, platform=platform, device_ids=devices, pypto_build_dir=pypto_build_dir
        )
        self.contract = LowlatServingContract(num_speculative_tokens=5)
        if cache_initialization not in ("on-demand", "request"):
            raise ValueError("unknown lowlat cache initialization policy")
        self.cache_initialization = cache_initialization
        self.prefix_cache_namespace=prefix_cache_namespace

    def _compile_model(self, model):
        self.contract = replace(self.contract, compiled_context=model.runtime.max_seq_len)
        self.contract.validate_checkpoint(model.extra["config_data"])
        if (model.runtime.num_speculative_tokens != 5 or model.runtime.max_batch_size != 1):
            raise ValueError("lowlat requires B1 and K5")
        config = build_pypto_run_config(
            platform=self._platform, device_ids=self._device_ids, pypto_build_dir=self._pypto_build_dir
        )
        programs = compile_programs(model, config)
        programs.prefix_namespace=self.prefix_cache_namespace
        from .weight_loader import LowlatWeightStore, NativeDraftWeights

        LowlatWeightStore(model, programs).validate_sources()
        compile_native_programs(programs, cycles=(1, 2))
        programs.draft_weights = NativeDraftWeights(model, programs.native_metadata[1])
        programs.draft_weights.prepare()
        return programs

    def _create_runner(self, model_id, compiled):
        from .npu_runner import LowlatModelRunner

        return LowlatModelRunner(
            compiled, self.contract, cache_initialization=self.cache_initialization
        )

    @property
    def uses_request_execution_context(self):
        return True

    def take_cache_publications(self, model):
        runner=self._runners[model.config.model_id]
        proofs=tuple(runner.cache_publications)
        runner.cache_publications.clear()
        return proofs

    def prepare_request_metadata(self, model, registrations):
        from dataclasses import asdict
        from .execution_policy import LowlatRequestContext, decode_request_metadata

        runner=self._runners[model.config.model_id]
        for registration in registrations:
            if registration.model_extension:
                descriptor=decode_request_metadata(registration.model_extension).prefix_resume
                context=runner.request_contexts[registration.request_id]
                runner.request_contexts[registration.request_id]=LowlatRequestContext(**asdict(context),prefix_resume=descriptor)

    def prepare_request_contexts(self, model, contexts):
        self._runners[model.config.model_id].register_contexts(contexts)

    def cache_group_sizes(self, model_id):
        return self._runners[model_id].cache.counts

    def lookup_embeddings(self, model, token_ids):
        return self._runners[model.config.model_id].weights.lookup_embeddings(token_ids)

    def release_finished_requests(self, request_ids):
        for runner in self._runners.values():
            runner.release_finished_requests(request_ids)

    def validate_generate_batch(self, record, batch_size, config):
        validate_sampling(config)

    @property
    def supports_device_decode_embedding(self):
        return True

    @property
    def supports_device_sampling(self):
        return True

    @property
    def max_prefill_batch_size(self):
        return 1

    @property
    def max_prefill_tokens_per_partition(self):
        return self.contract.max_prefill_tokens


_LOCK = threading.RLock()
_PREFIX = "models.deepseek_v4_flash_lowlat"


@contextlib.contextmanager
def isolated_profile(modules=None, *, context_capacity=16384):
    """Retain a private import closure, including lazy relative helper imports."""
    with _LOCK:
        old_argv, old_path = sys.argv, list(sys.path)
        before = {
            name: module
            for name, module in sys.modules.items()
            if name == _PREFIX or name.startswith(_PREFIX + ".")
        }
        missing = object()
        captured = {}
        parent = None
        previous_attribute = missing
        try:
            for name in before:
                sys.modules.pop(name, None)
            sys.argv = [
                "lowlat-serving",
                "--tp",
                "8",
                "--spec-tokens",
                "0",
                "--moe-banks",
                "43",
                "--max-seq-len",
                str(context_capacity),
            ]
            lib = Path(os.environ.get("PYPTO_LIB_ROOT", Path(__file__).resolve().parents[3] / "pypto-lib"))
            sys.path.insert(0, str(lib))
            parent = importlib.import_module("models")
            previous_attribute = getattr(parent, "deepseek_v4_flash_lowlat", missing)
            if modules:
                sys.modules.update(modules)
                setattr(parent, "deepseek_v4_flash_lowlat", modules[_PREFIX])
            yield captured
        finally:
            captured.update(
                {
                    name: module
                    for name, module in sys.modules.items()
                    if name == _PREFIX or name.startswith(_PREFIX + ".")
                }
            )
            for name in captured:
                sys.modules.pop(name, None)
            sys.modules.update(before)
            if parent is not None:
                if previous_attribute is missing:
                    if hasattr(parent, "deepseek_v4_flash_lowlat"):
                        delattr(parent, "deepseek_v4_flash_lowlat")
                else:
                    setattr(parent, "deepseek_v4_flash_lowlat", previous_attribute)
            sys.argv, sys.path[:] = old_argv, old_path


@dataclass
class LowlatPrograms:
    single: object
    prefill: object
    single_metadata: dict
    prefill_metadata: dict
    modules: dict
    output_dir: Path
    model: object
    run_config: object
    native: dict = field(default_factory=dict)
    native_metadata: dict = field(default_factory=dict)
    native_modules: dict = field(default_factory=dict)
    draft_weights: object = None
    context_capacity: int = 16384
    prefix_namespace: str = ""
    prefill_expand: object = None

    @contextlib.contextmanager
    def context(self):
        captured = {}
        try:
            with isolated_profile(self.modules, context_capacity=self.context_capacity) as captured:
                yield
        finally:
            self.modules.update(captured)


def compile_programs(model, run_config):
    compiler = KernelCompiler(run_config=replace(run_config, cache_config=CacheConfig(enabled=False)))
    runtime = model.runtime
    plan = LowlatCapacityPlan(runtime.max_seq_len, runtime.max_prefill_tokens_per_request or 128,
                             "rolling" if any(g.sliding_window for g in runtime.kv_cache_groups) else "full")
    with isolated_profile(context_capacity=plan.compiled_context) as captured:
        single_module = importlib.import_module(_PREFIX + ".native_single")
        prefill_module = importlib.import_module(_PREFIX + ".prefill_fwd")
        input_module = importlib.import_module(_PREFIX + ".prefill_input_ops")
        single = compiler.compile("lowlat_single", single_module.l3_decode_fwd)
        prefill = compiler.compile("lowlat_prefill", prefill_module.load_prefill_programs()["chunk"])
        expand = compiler.compile("lowlat_prefill_expand", input_module.l3_expand_compact_input)
        expand_rows = json.loads((Path(expand.compiled.output_dir) / "distributed_meta.json").read_text())
        if list(parameter_rows(expand_rows)) != ["embedding", "x_hc"]:
            raise ValueError("lowlat compact input ABI drift")
        metadata = []
        for program, expected in ((single, 81), (prefill, 100)):
            rows = json.loads((Path(program.compiled.output_dir) / "distributed_meta.json").read_text())
            if len(parameter_rows(rows)) != expected:
                raise ValueError(f"lowlat ABI drift: {program.name}")
            metadata.append(rows)
    directory = Path(single.compiled.output_dir).parent
    (directory / "lowlat-abi.json").write_text(
        json.dumps(
            {
                "single": metadata[0],
                "prefill": metadata[1],
                "compile_cache": False,
            },
            indent=2,
        )
        + "\n"
    )
    return LowlatPrograms(single, prefill, *metadata, captured, directory, model, run_config,
                          context_capacity=plan.compiled_context, prefill_expand=expand)


def validate_shared_rope(target_config, draft_config, context_capacity):
    fields = ("qk_rope_head_dim", "rope_theta", "original_max_position_embeddings",
              "beta_fast", "beta_slow", "rope_factor")
    if any(getattr(target_config,name)!=getattr(draft_config,name) for name in fields):
        raise ValueError("target and drafter cannot share the uncompressed RoPE table")
    # Drafter page32 tables deliberately retain their full model depth. Its
    # capacity may exceed the admitted target profile without changing RoPE.
    if (target_config.max_position_embeddings!=context_capacity
            or draft_config.max_position_embeddings<context_capacity):
        raise ValueError("native target/drafter capacity does not cover the compiled profile")


def compile_native_programs(programs, *, cycles=(1,)):
    if not cycles or any(type(c) is not int or c not in (1, 2) for c in cycles):
        raise ValueError("native programs require one or two actual cycles")
    compiler = KernelCompiler(run_config=replace(programs.run_config,
                                                 cache_config=CacheConfig(enabled=False)))
    with isolated_profile(context_capacity=programs.context_capacity) as captured:
        sys.argv = ["lowlat-native-serving", "--tp", "8", "--dp", "1", "--spec-tokens", "5",
                    "--moe-banks", "43", "--max-seq-len", str(programs.context_capacity)]
        module = importlib.import_module(_PREFIX+".native_pipeline")
        validate_shared_rope(programs.modules[_PREFIX+".config"].FLASH,
                             importlib.import_module(_PREFIX+".drafter.config").FLASH,
                             programs.context_capacity)
        for cycle in cycles:
            compiled = compiler.compile("lowlat_native_"+str(cycle), module.native_cycles,
                                        cycle_count=cycle, native_w2_fingerprint="generated")
            metadata = json.loads((Path(compiled.compiled.output_dir)/"distributed_meta.json").read_text())
            if len(parameter_rows(metadata)) != 153:
                raise ValueError("native compact ABI must have153parameters")
            programs.native[cycle], programs.native_metadata[cycle] = compiled, metadata
    baseline = next(iter(programs.native_metadata.values()))
    if any(m["params"] != baseline["params"] for m in programs.native_metadata.values()):
        raise ValueError("native one/two parameter metadata differ")
    programs.native_modules = captured
    (programs.output_dir/"lowlat-native-abi.json").write_text(json.dumps(
        dict(w2_implementation="standard_generated", compile_cache=False,
             metadata=programs.native_metadata), indent=2)+"\n")
    return programs
