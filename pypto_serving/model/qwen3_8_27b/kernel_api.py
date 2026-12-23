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
from pathlib import Path


def find_kernel_dir(pypto_lib_root: str | None = None) -> Path:
    root = pypto_lib_root or os.environ.get("PYPTO_LIB_ROOT")
    roots = [Path(root)] if root else [parent / "pypto-lib" for parent in Path(__file__).resolve().parents]
    for directory in roots:
        # The serving submodule pin predates the W8A8 directory rename.
        for name in ("qwen3_8_27b_w8a8", "qwen3_8_27b"):
            candidate = directory / "models" / name
            if (candidate / "serving_contract.py").is_file():
                return candidate.resolve()
    raise FileNotFoundError("Initialize pypto-lib or set PYPTO_LIB_ROOT to a hybrid Qwen checkout")


def load_module(name: str):
    """Use one checkout for the config, weight contract and packaged kernels."""
    directory = find_kernel_dir()
    sys.path.insert(0, str(directory.parents[1]))
    try:
        module = importlib.import_module(f"models.{directory.name}.{name}")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve().parent != directory:
        raise RuntimeError(f"Hybrid Qwen module {name} was already imported from another checkout")
    return module


config = load_module("config")
Qwen38Config = config.Qwen38Config
QWEN3_8_27B = config.QWEN3_8_27B
QWEN3_5_0_8B = getattr(config, "QWEN3_5_0_8B", None)


def model_config(family: str) -> Qwen38Config:
    if family == "qwen3_8_27b":
        return QWEN3_8_27B
    if family == "qwen3_5_0_8b":
        if QWEN3_5_0_8B is None:
            raise ValueError("Qwen3.5-0.8B requires pypto-lib with models/qwen3_8_27b_w8a8")
        return QWEN3_5_0_8B
    raise ValueError(f"Unsupported hybrid Qwen family: {family}")
