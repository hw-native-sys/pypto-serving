# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Align Prefill and Decode ServingBench trace exports with a Router selection.

Run after orderly shutdown with a Router trace and the original bare Prefill and
Decode traces. Each peer directory receives an aligned-<router-run>.json
sidecar for the logical requests selected by the Router.
"""

import argparse
from pathlib import Path

from pypto_serving.observability.servingbench_trace import align_peer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("router", type=Path, help="Router trace.json")
    parser.add_argument("peers", type=Path, nargs="+", help="Prefill or Decode trace.json files")
    args = parser.parse_args(argv)
    for peer in args.peers:
        print(align_peer(args.router, peer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
