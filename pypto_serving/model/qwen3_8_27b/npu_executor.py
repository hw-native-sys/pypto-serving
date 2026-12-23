# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8 kernel discovery, weight staging and compilation for one NPU."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path

import torch

from pypto_serving.config.types import RuntimeModel
from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.pypto_executor import PyptoExecutor as CorePyptoExecutor
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.common.weights.packer import pack_globals
from pypto_serving.model.qwen3_8_27b.kernel_api import (
    QWEN3_5_0_8B,
    QWEN3_8_27B,
    Qwen38Config,
    find_kernel_dir,
    load_module,
    model_config,
)
from pypto_serving.model.qwen3_8_27b.npu_runner import (
    Qwen38CompiledKernels,
    Qwen38Layout,
    layout_from_runtime,
)
from pypto_serving.model.qwen3_8_27b.weight_spec import (
    QWEN38_GLOBAL_RULES,
    Qwen38WeightStore,
    stage_qwen38_weights,
)


def load_qwen38_serving_contract(
    pypto_lib_root: str | None = None, *, config: Qwen38Config = QWEN3_8_27B,
):
    """Load the kernel-owned capability manifest without importing model kernels."""
    path = find_kernel_dir(pypto_lib_root) / "serving_contract.py"
    if not path.is_file():
        raise FileNotFoundError(f"Qwen3.8 serving contract not found at {path}")
    # Give relative imports a package rooted in this checkout, isolated from flat kernel imports.
    package_name = f"_pypto_lib_qwen38_contract_{abs(hash(path))}"
    package_spec = ModuleSpec(package_name, loader=None, is_package=True)
    package_spec.submodule_search_locations = [str(path.parent)]
    sys.modules.setdefault(package_name, module_from_spec(package_spec))
    module = importlib.import_module(f"{package_name}.serving_contract")
    if hasattr(module, "make_serving_contract"):
        contract = module.make_serving_contract(config)
    else:
        contract = module.QWEN3_8_27B_SERVING_CONTRACT
    if getattr(contract, "schema_version", None) != "1":
        raise ValueError("Qwen3.8 requires serving contract schema version 1")
    return contract


def _load_pypto_lib_qwen38_module(name: str, kernel_dir: Path):
    """Import one flat PyPTO kernel module without silently reusing another family's file."""
    path = kernel_dir / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Qwen3.8 kernel module: {path}")
    existing = sys.modules.get(name)
    if existing is not None:
        found = getattr(existing, "__file__", None)
        if found is None or Path(found).resolve() != path.resolve():
            raise RuntimeError(f"kernel module {name!r} is already loaded from {found}, not {path}")
        return existing
    sys.path.insert(0, str(kernel_dir))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != path.resolve():
        raise RuntimeError(f"kernel module {name!r} resolved to {module.__file__}, not {path}")
    return module


@contextmanager
def _qwen38_import_context(kernel_dir: Path):
    """Isolate the flat pypto-lib imports from other model families."""
    missing = object()
    previous = {path.stem: sys.modules.get(path.stem, missing) for path in kernel_dir.glob("*.py")}
    old_path = list(sys.path)
    for name in previous:
        sys.modules.pop(name, None)
    sys.path[:0] = [str(kernel_dir), str(kernel_dir.parents[1])]
    try:
        yield
    finally:
        sys.path[:] = old_path
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class Qwen38PyptoExecutor(CorePyptoExecutor):
    """Compile the Qwen3.8 text prefill, decoder stack, embedding and head."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform: str = "a2a3sim",
        device_ids: Sequence[int] = (0,),
        pypto_build_dir: str | None = None,
    ) -> None:
        super().__init__(
            kv_cache_manager,
            platform=platform,
            device_ids=device_ids,
            pypto_build_dir=pypto_build_dir,
        )
        if len(self._device_ids) != 1:
            raise ValueError("Qwen3.8 kernels currently run on one NPU per replica")
        self._compiler = KernelCompiler(
            run_config=build_pypto_run_config(
                platform=self._platform,
                device_ids=self._device_ids,
                pypto_build_dir=self._pypto_build_dir,
            ),
        )

    @property
    def supports_device_embedding(self) -> bool:
        return True

    def _create_runner(self, model_id: str, compiled: object):
        """Attach the model's compiled resources to its single-device runner."""
        from pypto_serving.model.qwen3_8_27b.npu_runner import Qwen38ModelRunner

        return Qwen38ModelRunner(model_id=model_id, compiled=compiled, device_id=self._device_ids[0])

    @staticmethod
    def _validate_model(model: RuntimeModel, platform: str = "") -> Qwen38Layout:
        config, runtime = model.config, model.runtime
        cfg = model_config(model.extra.get("family"))
        if (config.hidden_size, config.vocab_size, config.num_hidden_layers, config.head_dim) != (
            cfg.hidden_size, cfg.vocab_size, cfg.num_hidden_layers, cfg.head_dim
        ):
            raise ValueError(f"{cfg.name} runtime model disagrees with the kernel dimensions")
        contract = load_qwen38_serving_contract(config=cfg)
        if runtime.page_size != contract.kv_page_tokens or runtime.kv_dtype not in ("bfloat16", "bf16"):
            raise ValueError(f"{cfg.name} cache requires {contract.kv_page_tokens}-token BF16 attention pages")
        pages_per_seq = (runtime.max_seq_len + runtime.page_size - 1) // runtime.page_size
        layout = layout_from_runtime(
            runtime,
            num_kv_pages=runtime.max_batch_size * pages_per_seq,
            config=cfg,
            # Packed prefill produces non-finite logits for 0.8B on A5 with this pypto-lib.
            packed_prefill=not (cfg == QWEN3_5_0_8B and platform.startswith("a5")),
        )
        contract.validate_prefill_tokens(layout.prefill_tokens)
        return layout

    def _compile_model(self, model: RuntimeModel) -> Qwen38CompiledKernels:
        layout = self._validate_model(model, self._platform)
        cfg = layout.config
        family = model.extra["family"]
        kernel_dir = find_kernel_dir()
        # The original 27B factories take no model options and default to 27B.
        model_options = {"config": cfg} if cfg == QWEN3_5_0_8B else {}
        hidden_options = {"hidden": cfg.hidden_size} if cfg == QWEN3_5_0_8B else {}
        with _qwen38_import_context(kernel_dir):
            prefill_module = _load_pypto_lib_qwen38_module("prefill_text_fwd", kernel_dir)
            decode_module = _load_pypto_lib_qwen38_module("decode_fwd", kernel_dir)
            embedding_module = _load_pypto_lib_qwen38_module("embedding", kernel_dir)
            head_module = _load_pypto_lib_qwen38_module("rms_lm_head", kernel_dir)

            prefill_by_rows = {}
            for rows in range(1, layout.max_prefill_kernel_rows + 1):
                prefill_by_rows[rows] = self._compiler.compile(
                    f"{family}_prefill_text_packed_t{layout.prefill_tokens}_r{rows}"
                    f"_p{layout.max_blocks_per_seq}_k{layout.kv_layer_stride}"
                    f"_s{layout.conv_pool_shape[0]}",
                    prefill_module.build_l3_kernel(
                        t=layout.prefill_tokens, rows=rows,
                        max_pages=layout.max_blocks_per_seq,
                        kv_layer_stride=layout.kv_layer_stride,
                        state_count=layout.conv_pool_shape[0], **model_options,
                    ),
                )
            decode_fwd_by_rows = {}
            for rows in (layout.decode_batch_pad, *range(1, min(2, layout.max_batch_size) + 1)):
                active_rows = 0 if rows == layout.decode_batch_pad else rows
                suffix = f"_r{rows}_h{decode_module.ACTIVE_HEAD_TILE}" if active_rows else ""
                decode_fwd_by_rows[rows] = self._compiler.compile(
                    f"{family}_decode_fwd_b{layout.decode_batch_pad}_g{cfg.num_full_attention_layers}"
                    f"_p{layout.max_blocks_per_seq}_k{layout.kv_pool_shape[0]}"
                    f"_s{layout.conv_pool_shape[0]}{suffix}",
                    decode_module.build_l3_kernel(
                        layout.decode_batch_pad, max_pages=layout.max_blocks_per_seq,
                        kv_rows=layout.kv_pool_shape[0], state_count=layout.conv_pool_shape[0],
                        active_rows=active_rows, **model_options,
                    ),
                )
            embedding = self._compiler.compile(
                f"{family}_decode_embedding",
                embedding_module.build_l3_kernel(layout.decode_batch_pad, **hidden_options),
            )
            final_head = self._compiler.compile(
                f"{family}_decode_final_head",
                head_module.build_l3_kernel(layout.decode_batch_pad, **hidden_options),
            )

        weights, globals_ = self._stage_weights(model, cfg)
        return Qwen38CompiledKernels(
            prefill_by_rows=prefill_by_rows,
            decode_fwd_by_rows=decode_fwd_by_rows,
            decode_embedding=embedding,
            final_head=final_head,
            weights=weights,
            globals=globals_,
            layout=layout,
            kernel_dir=str(kernel_dir),
            prefill_ring_heap=tuple(prefill_module.text_ring_heap(layout.prefill_tokens)),
        )

    @staticmethod
    def _stage_weights(model: RuntimeModel, cfg: Qwen38Config):
        if cfg == QWEN3_5_0_8B:
            hf_weights = load_module("hf_weights")
            checkpoint = Path(model.extra["model_dir"])
            if not (checkpoint / "model.safetensors.index.json").is_file():
                checkpoint = checkpoint / "model.safetensors"
            tensors = hf_weights.load_checkpoint(checkpoint, cfg)
            weights = hf_weights.stack_weights(hf_weights.pack_layers(tensors, cfg), cfg)
            return weights, {name: tensors[key] for name, key in hf_weights.TEXT_TENSORS.items()}

        model_dir = model.extra.get("model_dir")
        weight_map = model.extra.get("weight_map")
        if not model_dir or not isinstance(weight_map, dict):
            raise ValueError("Qwen3.8 staging requires model_dir and weight_map metadata")
        store = Qwen38WeightStore(model_dir=model_dir, weight_map=weight_map)
        workers = min(16, os.cpu_count() or 1)
        weights = stage_qwen38_weights(
            store, workers=workers,
            allocate=lambda shape, dtype: torch.empty(shape, dtype=dtype).share_memory_(),
        )
        globals_ = pack_globals(
            QWEN38_GLOBAL_RULES,
            store.load_many(tuple(rule.source for rule in QWEN38_GLOBAL_RULES)),
        )
        globals_ = {name: tensor.share_memory_() for name, tensor in globals_.items()}
        return weights, globals_
