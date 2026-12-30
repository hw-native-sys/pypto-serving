# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Image placement, cache isolation and bounded input checks for V4.1."""

import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.model.deepseek_v41.encoding import IMAGE_TOKEN, DeepSeekV41TokenizerAdapter
from pypto_serving.model.deepseek_v41.vision_inputs import image_grid, image_patches, image_span_length
from pypto_serving.model.tokenizer import MultimodalPrompt
from pypto_serving.serving.server.server import ChatCompletionRequest
from tests.unit.serving.server.test_tool_calls import _replay_server


_CONFIG = dict(patch_size=14, downsample_ratio=3, max_image_tokens=1024, min_pixels=0)


def _image(color="red"):
    image = pytest.importorskip("PIL.Image")
    stream = io.BytesIO()
    image.new("RGB", (42, 42), color).save(stream, format="PNG")
    data = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("PYPTO_V41_VISION", "1")
    tokenizer = SimpleNamespace(
        eos_token_id=0, bos_token_id=None, encode=lambda text, **kwargs: list(map(ord, text))
    )
    adapter = DeepSeekV41TokenizerAdapter(tokenizer)
    adapter.model_config = dict(vision_config=_CONFIG, image_token_id=129264)
    return adapter


def test_prepare_chat_orders_images_and_preserves_text_path(adapter):
    server = _replay_server(tokenizer=adapter)
    server.engine.config.executor_cls = "PyptoDeepSeekV41Executor"

    def render(parts):
        request = ChatCompletionRequest(messages=[dict(role="user", content=parts)], thinking=False)
        return asyncio.run(server.prepare_chat(request))[0]

    text = {"type": "text", "text": "compare"}
    assert render([text, text]) == render("compare\n\ncompare")
    prompt = render([_image(), text, _image("blue")])
    assert isinstance(prompt, MultimodalPrompt)
    assert IMAGE_TOKEN + "compare" + IMAGE_TOKEN in prompt.text
    first, last = prompt.images
    assert first["length"] == last["length"] == 4
    assert last["start"] == first["start"] + 4 + len("compare")
    for record in prompt.images:
        start = record["start"]
        assert prompt.token_ids[start:start + 4] == (129264,) * 4
    assert render([_image(), text, _image("blue")]) == prompt
    swapped = render([_image("blue"), text, _image()])
    assert swapped.token_ids == prompt.token_ids
    assert swapped.cache_salt != prompt.cache_salt
    assert render([text, _image(), _image("blue")]).cache_salt != prompt.cache_salt
    patches = image_patches(first["data"], _CONFIG, (3, 3))
    assert patches.shape == (9, 3, 14, 14)
    assert patches.dtype == torch.bfloat16
    assert torch.all(patches[:, 0] == 1) and torch.all(patches[:, 1:] == -1)
    server.engine.config.executor_cls = "PyptoDeepSeekV41A3Executor"
    with pytest.raises(ValueError, match="unsupported content block"):
        render([_image()])


def test_image_validation(adapter, monkeypatch):
    def render(blocks):
        return adapter.apply_chat_template([{"role": "user", "content": blocks}])

    for url in ("https://host/image.png", "data:image/png;base64,@@@", "data:image/jpeg;base64,YQ=="):
        with pytest.raises(ValueError):
            render([{"type": "image_url", "image_url": {"url": url}}])
    with pytest.raises(ValueError, match="four images"):
        render([_image()] * 5)
    monkeypatch.setattr("pypto_serving.model.deepseek_v41.vision_inputs._MAX_BYTES", 12)
    with pytest.raises(ValueError, match="per-request limit"):
        render([_image()])
    monkeypatch.delenv("PYPTO_V41_VISION")
    with pytest.raises(ValueError, match="PYPTO_V41_VISION"):
        render([_image()])


@pytest.mark.parametrize("width,height", [(1, 1), (3000, 2000), (42, 20000), (20000, 42)])
def test_grid_includes_image_delimiters_in_budget(width, height):
    config = dict(_CONFIG, min_pixels=295936)
    h, w = image_grid(width, height, config)
    assert 0 < image_span_length(h, w, 3) <= config["max_image_tokens"]
