# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare bounded, inline V4.1 image payloads before prefill admission."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import uuid

from pypto_serving.model.tokenizer import MultimodalPrompt

_MAX_IMAGES = 4
_MAX_BYTES = 8 * 1024 * 1024
_MAX_PIXELS = 16_000_000


def _read_image(data):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Install pypto-serving[vision] to use image inputs") from exc

    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > _MAX_PIXELS or getattr(image, "is_animated", False):
                raise ValueError("Expected a still image of at most 16 megapixels")
            return image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid PNG or JPEG image") from exc


def _image_data(block, remaining):
    field = block.get("image_url")
    url = field.get("url") if isinstance(field, dict) else None
    if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
        raise ValueError("image_url requires an inline base64 PNG or JPEG data URL")
    payload = url.partition(",")[2]
    if len(payload) > 4 * ((remaining + 2) // 3):
        raise ValueError("Image data exceeds the 8 MiB per-request limit")
    try:
        data = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 image data") from exc
    if len(data) > remaining:
        raise ValueError("Image data exceeds the 8 MiB per-request limit")
    return data


def image_grid(width, height, config):
    """Apply the released processor's resize and total image-token budget."""
    patch, downsample = config["patch_size"], config["downsample_ratio"]
    maximum = config["max_image_tokens"]
    max_ratio = config.get("max_wh_ratio")
    if max_ratio is not None and width > height * max_ratio:
        width = height * max_ratio
    if 0 < width * height < config["min_pixels"]:
        scale = math.sqrt(config["min_pixels"] / (width * height))
        width, height = int(width * scale), int(height * scale)
    target_w = math.ceil(width / patch) * patch
    target_h = math.ceil(height / patch) * patch
    grid_h = math.ceil((target_h // patch) / downsample)
    grid_w = math.ceil((target_w // patch) / downsample)
    if grid_h * (grid_w + 1) + 2 > maximum:
        ratio = height / width
        float_w = math.sqrt((maximum - 2) / ratio + 0.25) - 0.5
        float_h = float_w * ratio
        cell = patch * downsample
        if float_w < 1:
            target_h, target_w = (maximum - 2) // 2 * cell, cell
        elif float_h < 1:
            target_h, target_w = cell, (maximum - 3) * cell
        else:
            scale = min(math.floor(float_w) * cell / width, math.floor(float_h) * cell / height)
            target_h = math.floor(height * scale / patch) * patch
            target_w = math.floor(width * scale / patch) * patch
    if min(target_h, target_w) <= 0:
        raise ValueError("image dimensions cannot fit the configured vision token budget")
    return target_h // patch, target_w // patch


def image_span_length(h, w, downsample):
    return math.ceil(h / downsample) * (math.ceil(w / downsample) + 1) + 2


def image_patches(data, config, grid):
    import numpy as np
    import torch
    from PIL import ImageOps

    patch = config["patch_size"]
    h, w = grid
    image = _read_image(data)
    if image_grid(image.width, image.height, config) != (h, w):
        raise ValueError("image grid differs from the admitted prompt")
    max_ratio = config.get("max_wh_ratio")
    size = (w * patch, h * patch)
    if max_ratio is not None and image.width >= max_ratio * image.height:
        image = image.resize(size)
    else:
        image = ImageOps.pad(image, size, color=(127, 127, 127))
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    pixels = ((pixels - 0.5) / 0.5).bfloat16()
    return pixels.reshape(3, h, patch, w, patch).permute(1, 3, 0, 2, 4).reshape(h * w, 3, patch, patch)


def prepare_chat(messages, adapter, options):
    from .encoding import IMAGE_TOKEN

    if os.environ.get("PYPTO_V41_VISION") != "1":
        raise ValueError("Image inputs require PYPTO_V41_VISION=1")
    if options.get("tokenize"):
        raise ValueError("Image inputs require tokenize=False to preserve image spans")
    remaining = _MAX_BYTES

    config = getattr(adapter, "model_config", {}).get("vision_config")
    if not config or "image_token_id" not in adapter.model_config:
        raise ValueError("the selected checkpoint has no vision configuration")
    image_token = adapter.model_config["image_token_id"]
    records, rendered_messages = [], []
    marker_prefix = f"PYPTO_IMAGE_{uuid.uuid4().hex}_"
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list) or not any(
            isinstance(block, dict) and block.get("type") == "image_url" for block in content
        ):
            rendered_messages.append(dict(message))
            continue
        parts = []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("message content blocks must be objects")
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block.get("type") == "image_url" and message.get("role") == "user":
                if len(records) >= _MAX_IMAGES:
                    raise ValueError("At most four images are supported per request")
                data = _image_data(block, remaining)
                remaining -= len(data)
                with _read_image(data) as image:
                    h, w = image_grid(image.width, image.height, config)
                marker = f"{marker_prefix}{len(records)}_END"
                records.append(dict(data=data, grid_h=h, grid_w=w, marker=marker))
                parts.append(marker)
            else:
                raise ValueError("V4.1 supports text blocks and user image_url blocks")
        rendered_messages.append(dict(message, content="".join(parts)))
    text = adapter.apply_chat_template(rendered_messages, **dict(options, tokenize=False))
    tokens, images, cursor = [], [], 0
    digest = hashlib.sha256()
    for record in records:
        position = text.index(record["marker"], cursor)
        tokens.extend(adapter.encode(text[cursor:position]))
        count = image_span_length(record["grid_h"], record["grid_w"], config["downsample_ratio"])
        image = {name: value for name, value in record.items() if name != "marker"}
        image.update(start=len(tokens), length=count)
        images.append(image)
        digest.update(hashlib.sha256(record["data"]).digest())
        digest.update(f"/{len(tokens)}/{count}/{image['grid_h']}/{image['grid_w']}/".encode())
        tokens.extend([image_token] * count)
        cursor = position + len(record["marker"])
    tokens.extend(adapter.encode(text[cursor:]))
    for record in records:
        text = text.replace(record["marker"], IMAGE_TOKEN)
    return MultimodalPrompt(text, tuple(tokens), tuple(images), digest.digest())
