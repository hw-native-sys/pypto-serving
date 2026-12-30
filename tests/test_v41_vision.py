# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Opt-in single-device test of the Serving image path with checkpoint weights."""
import base64
import io
import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(not (os.getenv("PYPTO_V41_VISION") == "1" and os.getenv("TASK_DEVICE")
                         and os.getenv("PYPTO_DSV41_MODEL_DIR")), reason="requires allocated A5 and checkpoint")
def test_checkpoint_vision(monkeypatch):
    import torch.nn.functional as F
    from models.deepseek_v4_1_flash import vision as lib
    from PIL import Image

    from pypto_serving.model.deepseek_v41.vision import V41VisionResources, VisionSession
    from pypto_serving.model.deepseek_v41.vision_inputs import image_patches
    from pypto_serving.model.deepseek_v41.weight_loader import V41WeightLoader
    from pypto_serving.model.tokenizer import load_tokenizer

    root = Path(os.environ["PYPTO_DSV41_MODEL_DIR"])
    raw = json.loads((root / "config.json").read_text())
    buf = io.BytesIO()
    image = Image.frombytes("RGB", (546, 546), random.Random(41).randbytes(546 * 546 * 3))
    image.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    prompt = load_tokenizer(root).apply_chat_template([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe."}
    ]}], tokenize=False)
    res = V41VisionResources(raw, SimpleNamespace(world=1, capacity=256, tp=1),
                             V41WeightLoader(root, ep_size=4), None, None)
    record = prompt.images[0]
    h, w = record["grid_h"], record["grid_w"]
    print("grid", h, w, "tokens", len(prompt.token_ids), flush=True)
    calls = []
    original = lib.VisionEncoder.__call__

    def capture(self, *args):
        result = original(self, *args)
        calls.append(result[0])
        return result

    monkeypatch.setattr(lib.VisionEncoder, "__call__", capture)
    session = VisionSession(root, int(os.environ["TASK_DEVICE"]))
    try:
        records = list(session.encode(prompt.images))
    finally:
        session.close()
    res.register("photo", records, len(prompt.token_ids))
    span = res.requests["photo"][1][0][1]
    res.register("photo", records, len(prompt.token_ids))
    assert res.requests["photo"][1][0][1] is span
    assert len(calls) == 1
    cfg = session.encoder.cfg
    lh, lw = math.ceil(h / cfg.downsample), math.ceil(w / cfg.downsample)
    aligned = span[1:-1].view(lh, lw + 1, res.dim)[:, :-1].reshape(-1, res.dim)
    patches = image_patches(record["data"], raw["vision_config"], (h, w)).flatten(1)
    features, expected = lib.golden_vision(patches, session.weights, h, w, cfg)
    compare = lib.validation_comparators(cfg)
    feature_ok, message = compare["features"](calls[0], features)
    print("features", message)
    r = cfg.downsample
    weights = session.weights
    grid = calls[0].view(h, w, cfg.dim).permute(2, 0, 1)
    grid = F.pad(grid, (0, -w % r, 0, -h % r))
    patches = F.unfold(grid.unsqueeze(0), r, stride=r).squeeze(0).t().contiguous()

    def project(x, key):
        return F.linear(x.float(), weights[key + "_w"].t().float(), weights[key + "_b"].float()).bfloat16()

    isolated = project(F.gelu(project(patches, "align1")), "align2")
    align_ok, align_detail = compare["embeddings"](aligned, isolated)
    print("aligner", align_detail)
    ok, detail = compare["embeddings"](aligned, expected)
    print(aligned.shape, detail)
    assert feature_ok, message
    assert align_ok, align_detail
    assert ok, detail
    res.release_request("photo")
    assert not res.requests
