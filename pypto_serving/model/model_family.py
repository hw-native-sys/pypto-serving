# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal


ModelFamily = Literal["deepseek_v41", "deepseek_v4", "glm53", "qwen3_5_0_8b", "qwen3_8_27b", "qwen"]


def read_model_config(model_dir: str | Path) -> dict[str, object]:
    """Read model config metadata used for family detection and validation."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def is_deepseek_v4_config(config_data: dict[str, object]) -> bool:
    """Return whether config metadata names DeepSeek V4."""
    model_type = str(config_data.get("model_type") or "").lower()
    raw_architectures = config_data.get("architectures") or ()
    architectures = (
        {str(item).lower() for item in raw_architectures}
        if isinstance(raw_architectures, (list, tuple))
        else set()
    )
    return model_type == "deepseek_v4" or "deepseekv4forcausallm" in architectures


def is_deepseek_v41_config(config_data: dict[str, object]) -> bool:
    """Identify V4.1 before the V4 and generic Hugging Face paths."""
    architectures = config_data.get("architectures", ())
    return str(config_data.get("model_type", "")).lower() == "deepseek_v41" or (
        isinstance(architectures, (list, tuple))
        and any(str(name).lower() == "deepseekv41forcausallm" for name in architectures)
    )


def is_glm53_config(config_data: dict[str, object]) -> bool:
    """Identify GLM-5.3's conditional-generation checkpoint metadata."""
    architectures = config_data.get("architectures") or ()
    return str(config_data.get("model_type", "")).lower() == "glm5_next" or (
        isinstance(architectures, (list, tuple))
        and "glm5nextforconditionalgeneration" in {str(item).lower() for item in architectures}
    )


def qwen38_text_config(config_data: dict[str, object]) -> dict[str, object]:
    """Return the text model fields from a flat or multimodal Qwen config."""
    text = config_data.get("text_config")
    return text if isinstance(text, dict) else config_data


def _has_qwen_name(config_data: dict[str, object], text: dict[str, object], family: str) -> bool:
    """Match dotted or underscored Qwen names in checkpoint metadata."""
    names = [config_data.get("model_type"), text.get("model_type")]
    architectures = config_data.get("architectures")
    if isinstance(architectures, (list, tuple)):
        names.extend(architectures)
    return any(family in name.lower().replace(".", "_") for name in names if isinstance(name, str))


def is_qwen38_config(config_data: dict[str, object]) -> bool:
    """Recognise the hybrid Qwen3.8 family before the Qwen3-14B fallback."""
    text = qwen38_text_config(config_data)
    hybrid = "linear_num_value_heads" in text or "full_attention_interval" in text
    named = _has_qwen_name(config_data, text, "qwen3_8")
    # Some multimodal configs expose only the text dimensions. Keep those on
    # this family so validation can reject a malformed checkpoint explicitly.
    identified_dimensions = (
        text.get("hidden_size") == 5120
        and text.get("num_hidden_layers") == 64
        and text.get("num_attention_heads") == 24
    )
    return named or (hybrid and identified_dimensions)


def detect_model_family(config_data: dict[str, object]) -> ModelFamily:
    """Return the serving model family inferred from config metadata."""
    if is_deepseek_v41_config(config_data):
        return "deepseek_v41"
    if is_glm53_config(config_data):
        return "glm53"
    if is_deepseek_v4_config(config_data):
        return "deepseek_v4"
    # Both hybrid checkpoints can advertise Qwen3_5ForConditionalGeneration.
    text = qwen38_text_config(config_data)
    if (
        text.get("hidden_size") == 1024
        and text.get("num_hidden_layers") == 24
        and _has_qwen_name(config_data, text, "qwen3_5")
    ):
        return "qwen3_5_0_8b"
    if is_qwen38_config(config_data):
        return "qwen3_8_27b"
    return "qwen"
