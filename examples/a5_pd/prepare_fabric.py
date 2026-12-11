# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the A5 Fabric mapping and copy helper on the host."""

import argparse
import os
from pathlib import Path
import subprocess


def prepare(output):
    source = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        "-I", str(cann / "include"), str(source / "fabric_map.cpp"), "-L", str(cann / "lib64"), "-lascendcl",
        "-Wl,--no-undefined", "-o", str(output / "libpd-fabric.so"),
    ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
