# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the Host-only Fabric batch helper once before spawning the per-rank data processes."""

from functools import cache
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
from tempfile import TemporaryDirectory


@cache
def load():
    path = os.environ.get("PYPTO_PD_HCCS_LIBRARY")
    directory = None
    if not path:
        # PyTorch already ships pybind11. The helper uses ACL function pointers
        # from the data process, so neither CANN headers nor a device are needed.
        directory = TemporaryDirectory(prefix="pypto-pd-hccs-")
        path = str(Path(directory.name) / "_pd_hccs.so")
        include = Path(find_spec("torch").origin).parent / "include"
        cmd = shlex.split(os.environ.get("CXX", "g++")) + [
            "-O2", "-std=c++17", "-fPIC", "-shared", "-fvisibility=hidden",
            "-I" + sysconfig.get_path("include"), "-I" + str(include),
            str(Path(__file__).with_name("hccs.cpp")), "-o", path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"cannot build Fabric batch helper: {result.stderr.strip()}")
    spec = spec_from_file_location("_pd_hccs", path)
    if spec is None or spec.loader is None or not Path(path).is_file():
        raise ImportError(f"invalid PYPTO_PD_HCCS_LIBRARY path: {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if directory:
        module._build_dir = directory
        os.environ["PYPTO_PD_HCCS_LIBRARY"] = path
    return module
