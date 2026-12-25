# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve the hybrid kernel package from the serving checkout or PYPTO_LIB_ROOT."""

import importlib
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
from threading import RLock
from types import ModuleType


_IMPORT_LOCK = RLock()
_CONFIGS: dict[Path, ModuleType] = {}


def find_kernel_dir(pypto_lib_root: str | None = None) -> Path:
    root = pypto_lib_root or os.environ.get("PYPTO_LIB_ROOT")
    return _resolve_kernel_dir(os.path.abspath(root) if root else None)


@lru_cache(maxsize=8)
def _resolve_kernel_dir(root: str | None) -> Path:
    """Avoid repeating filesystem discovery for every weight in the same checkout."""
    roots = [Path(root)] if root else [parent / "pypto-lib" for parent in Path(__file__).resolve().parents]
    for directory in roots:
        # The serving submodule pin predates the W8A8 directory rename.
        for name in ("qwen3_8_27b_w8a8", "qwen3_8_27b"):
            candidate = directory / "models" / name
            if (candidate / "serving_contract.py").is_file():
                return candidate.resolve()
    raise FileNotFoundError("Initialize pypto-lib or set PYPTO_LIB_ROOT to a hybrid Qwen checkout")


@contextmanager
def kernel_import_context(kernel_dir: Path):
    """Scope Lib's absolute and relative imports to one hybrid Qwen checkout."""
    package = f"models.{kernel_dir.name}"

    def scoped_names() -> list[str]:
        return [
            name for name in tuple(sys.modules)
            if name in ("models", package) or name.startswith(package + ".")
        ]

    def load(name: str) -> ModuleType:
        return importlib.import_module(f"{package}.{name}")

    with _IMPORT_LOCK:
        old_path = sys.path.copy()
        previous = {name: sys.modules.pop(name) for name in scoped_names()}
        try:
            sys.path.insert(0, str(kernel_dir.parents[1]))
            # Give Lib a private parent so imports never modify an existing models package.
            for name, directory in (("models", kernel_dir.parent), (package, kernel_dir)):
                spec = ModuleSpec(name, loader=None, is_package=True)
                spec.submodule_search_locations = [str(directory)]
                sys.modules[name] = module_from_spec(spec)
            kernels = sys.modules[package]
            setattr(sys.modules["models"], kernel_dir.name, kernels)
            # Keep config dataclass identity stable across separate imports from this checkout.
            config_name = f"{package}.config"
            if kernel_dir in _CONFIGS:
                kernels.config = _CONFIGS[kernel_dir]
                sys.modules[config_name] = kernels.config
            yield load
            if config_name in sys.modules:
                _CONFIGS[kernel_dir] = sys.modules[config_name]
        finally:
            sys.path[:] = old_path
            for name in scoped_names():
                sys.modules.pop(name, None)
            sys.modules.update(previous)


def load_module(name: str) -> ModuleType:
    """Load a kernel module without leaving its package on the import path."""
    directory = find_kernel_dir()
    if name == "config" and directory in _CONFIGS:
        return _CONFIGS[directory]
    with kernel_import_context(directory) as load:
        return load(name)


def __getattr__(name: str):
    """Resolve the existing config exports lazily for the selected checkout."""
    if name == "config":
        return load_module("config")
    if name in ("Qwen38Config", "QWEN3_8_27B"):
        return getattr(load_module("config"), name)
    if name == "QWEN3_5_0_8B":
        return getattr(load_module("config"), name, None)
    raise AttributeError(name)


def model_config(family: str):
    if family == "qwen3_8_27b":
        return load_module("config").QWEN3_8_27B
    if family == "qwen3_5_0_8b":
        config = getattr(load_module("config"), "QWEN3_5_0_8B", None)
        if config is None:
            raise ValueError("Qwen3.5-0.8B requires pypto-lib with models/qwen3_8_27b_w8a8")
        return config
    raise ValueError(f"Unsupported hybrid Qwen family: {family}")
