# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json

import pytest

from pypto_serving.cli.main import build_parser


@pytest.fixture
def dspark_args(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v4", "num_hidden_layers": 3, "compress_ratios": [0, 4, 128],
    }))

    def parse(*options, ep=16, tp=4, tokens=0):
        return build_parser().parse_args([
            "--model", str(tmp_path), "--block-size", "32",
            "--devices", ",".join(str(rank) for rank in range(ep)),
            "--tp", str(tp), "--dp", str(ep // tp), "--ep", str(ep),
            "--speculative-config", json.dumps({"method": "dspark", "num_speculative_tokens": tokens}),
            *options,
        ])

    return parse
