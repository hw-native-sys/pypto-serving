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
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch

from pypto_serving.config.types import (
    LayerSpec,
    LoadedModel,
    ModelConfig,
    RuntimeConfig,
    RuntimeModel,
)

from .model_family import (
    detect_model_family,
    is_deepseek_v4_config,
    is_deepseek_v41_config,
    is_glm53_config,
    qwen38_text_config,
    read_model_config,
)
from .tokenizer import TokenizerAdapter, load_tokenizer


def _torch_dtype_from_name(name: str) -> torch.dtype:
    """Convert a config dtype string into a torch dtype."""
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    lowered = name.lower()
    if lowered not in mapping:
        raise ValueError(f"Unsupported dtype name: {name}")
    return mapping[lowered]


@dataclass(frozen=True)
class ModelLoadRequest:
    """Normalized request passed from ``ModelLoader`` to a format loader."""

    model_id: str
    model_dir: str
    runtime_config: RuntimeConfig | None = None
    model_format: str | None = None
    loader_options: dict[str, object] = field(default_factory=dict)


class ModelFormatLoader(Protocol):
    """Protocol implemented by model-format-specific loaders."""

    format_names: tuple[str, ...]

    def supports_format(self, model_format: str) -> bool:
        """Return whether this loader handles the explicit format name."""
        raise NotImplementedError

    def can_load(self, model_path: Path) -> bool:
        """Return whether this loader can infer support for a model path."""
        raise NotImplementedError

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        """Load tensors, tokenizer, and metadata for one model request."""
        raise NotImplementedError


class SafetensorsDirectoryLoader:
    """Shared behaviour for loaders that read a local safetensors checkpoint directory.

    Only what is genuinely common lives here. Format matching is identical for every such
    loader, and every one needs a `config.json` before any of its own checks can mean anything,
    so `can_load` splits into that precondition plus a family-specific `_recognises` hook.

    `load` is deliberately not here: the two families produce different things from a
    directory — one stages layers lazily from a Hugging Face tree, the other validates a
    quantized checkpoint contract — and a shared skeleton would be a hook for every step.
    """

    format_names: tuple[str, ...] = ()

    def supports_format(self, model_format: str) -> bool:
        """Return whether ``model_format`` names this loader."""
        return model_format.lower() in self.format_names

    def can_load(self, model_path: Path) -> bool:
        """Return whether this loader recognises *model_path*."""
        if not (model_path / "config.json").exists():
            return False
        return self._recognises(model_path)

    def _recognises(self, model_path: Path) -> bool:
        """Family-specific detection, given that ``config.json`` exists."""
        raise NotImplementedError


def _load_safetensors_weight_map(model_dir: Path) -> dict[str, str]:
    """Return the ``{tensor_name: shard_filename}`` map from a safetensors index.

    Reads ``model.safetensors.index.json`` when present; otherwise synthesizes a
    flat map from every ``*.safetensors`` shard in the directory (each shard
    owning all of its tensors, which is only correct for the single-shard case).
    Shared by every format loader that needs checkpoint layout without reading
    tensor payloads.
    """
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text())
        return dict(index_data.get("weight_map", {}))
    shards = sorted(path.name for path in model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    if len(shards) == 1:
        try:
            from safetensors import safe_open

            with safe_open(str(model_dir / shards[0]), framework="pt", device="cpu") as reader:
                return {name: shards[0] for name in reader.keys()}
        except ImportError:
            raise RuntimeError("safetensors is required to read weight names from a single-shard checkpoint.")
    raise FileNotFoundError(
        f"{model_dir} has multiple safetensors shards but no model.safetensors.index.json; "
        "the index is required to map tensor names to shards."
    )


def _safetensors_shard_filenames(weight_map: dict[str, str]) -> list[str]:
    """Return the sorted unique shard filenames referenced by a weight map."""
    return sorted(set(weight_map.values()))


def _load_safetensors_subset(
    model_dir: Path,
    weight_map: dict[str, str],
    names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    """Load only *names*, opening each shard once and skipping absent optional weights.

    Reads through `safe_open` rather than `load_file` so a shard contributes only the tensors
    asked for: the point of this path is that the checkpoint is never fully resident, and
    `load_file` would materialize a whole shard to reach one tensor in it.
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors is required to load weights from a local model directory.") from exc

    wanted: dict[str, list[str]] = {}
    for name in names:
        filename = weight_map.get(name)
        if filename is None:
            # Optional weights (a tied `lm_head`, an alternative final-norm name) are absent by
            # design; the caller decides what a missing one means.
            continue
        wanted.setdefault(filename, []).append(name)

    state_dict: dict[str, torch.Tensor] = {}
    for filename, shard_names in wanted.items():
        with safe_open(str(model_dir / filename), framework="pt", device="cpu") as reader:
            for name in shard_names:
                state_dict[name] = reader.get_tensor(name)
    return state_dict


def _require_tensor(state_dict: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """Return a required tensor or raise a key error with its weight name."""
    if name not in state_dict:
        raise KeyError(f"Missing weight tensor: {name}")
    return state_dict[name]


def _optional_tensor(state_dict: dict[str, torch.Tensor], names: list[str]) -> torch.Tensor | None:
    """Return the first available tensor from a list of candidate names."""
    for name in names:
        if name in state_dict:
            return state_dict[name]
    return None


def _build_model_config(model_id: str, config_data: dict, tokenizer: TokenizerAdapter) -> ModelConfig:
    """Build internal model metadata from Hugging Face config JSON."""
    hidden_size = int(config_data["hidden_size"])
    num_heads = int(config_data["num_attention_heads"])
    num_kv_heads = int(config_data.get("num_key_value_heads", num_heads))
    head_dim = hidden_size // num_heads
    return ModelConfig(
        model_id=model_id,
        architecture=str(config_data.get("architectures", [config_data.get("model_type", "unknown")])[0]),
        vocab_size=int(config_data["vocab_size"]),
        hidden_size=hidden_size,
        intermediate_size=int(config_data["intermediate_size"]),
        num_hidden_layers=int(config_data["num_hidden_layers"]),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=int(config_data.get("max_position_embeddings", config_data.get("seq_length", 4096))),
        rms_norm_eps=float(config_data.get("rms_norm_eps", config_data.get("layer_norm_epsilon", 1e-6))),
        rope_theta=float(config_data.get("rope_theta", 10000.0)),
        bos_token_id=config_data.get("bos_token_id", tokenizer.bos_token_id),
        eos_token_id=config_data.get("eos_token_id", tokenizer.eos_token_id),
        pad_token_id=config_data.get("pad_token_id", tokenizer.pad_token_id),
        torch_dtype=str(config_data.get("torch_dtype", "float16")),
    )


def _build_layer_specs(config: ModelConfig) -> list[LayerSpec]:
    """Build per-layer shape specs from model metadata."""
    return [
        LayerSpec(
            layer_idx=layer_idx,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
        )
        for layer_idx in range(config.num_hidden_layers)
    ]


def _cast_weight(weight: torch.Tensor, runtime: RuntimeConfig) -> torch.Tensor:
    """Move a weight tensor to the configured runtime device and dtype."""
    dtype = _torch_dtype_from_name(runtime.weight_dtype)
    return weight.to(device=runtime.device, dtype=dtype)


class HuggingFaceDirectoryLoader(SafetensorsDirectoryLoader):
    """Loader for local Hugging Face-style decoder model directories."""

    format_names = ("huggingface", "hf")

    def _recognises(self, model_path: Path) -> bool:
        """Accept any directory carrying safetensors weights, indexed or single-shard."""
        if (model_path / "model.safetensors.index.json").exists():
            return True
        return any(model_path.glob("*.safetensors"))

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        """Load a supported Hugging Face directory into runtime tensors."""
        model_path = Path(request.model_dir)
        config_path = model_path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_path}")

        trust_remote_code = bool(request.loader_options.get("trust_remote_code", False))
        tokenizer = load_tokenizer(model_path, trust_remote_code=trust_remote_code)
        config_data = json.loads(config_path.read_text())
        config = _build_model_config(request.model_id, config_data, tokenizer)
        runtime = request.runtime_config or RuntimeConfig(max_seq_len=config.max_position_embeddings)
        layer_specs = _build_layer_specs(config)
        weight_map = _load_safetensors_weight_map(model_path)
        # Metadata plus the globals only. `embed_tokens` has to stay resident because
        # `Executor.lookup_embeddings` reads it at request time; the other two are one tensor
        # each. Every per-layer tensor is read later, while it is staged.
        state_dict = _load_safetensors_subset(
            model_path,
            weight_map,
            (
                "model.embed_tokens.weight",
                "model.norm.weight",
                "model.final_layernorm.weight",
                "lm_head.weight",
            ),
        )

        if config.architecture.lower() not in {"qwen2forcausallm", "qwen3forcausallm", "qwen2model", "qwen3model"}:
            raise ValueError(
                f"Unsupported architecture {config.architecture}. "
                "Current Hugging Face adapter supports Qwen2/Qwen3-style decoder-only models."
            )

        embed_tokens = _cast_weight(_require_tensor(state_dict, "model.embed_tokens.weight"), runtime)
        final_norm = _optional_tensor(state_dict, ["model.norm.weight", "model.final_layernorm.weight"])
        if final_norm is None:
            final_norm = _require_tensor(state_dict, "model.norm.weight")
        final_norm_weight = _cast_weight(final_norm, runtime)
        lm_head = _optional_tensor(state_dict, ["lm_head.weight"])
        if lm_head is None:
            lm_head = embed_tokens
        else:
            lm_head = _cast_weight(lm_head, runtime)

        runtime_model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=embed_tokens,
            final_norm_weight=final_norm_weight,
            lm_head=lm_head,
            # `layers` is left at its default: the executor stages each layer as it reads it,
            # through the metadata below. Populating it eagerly cost a second copy of the model
            # at the staging peak.
            extra={"model_dir": str(model_path), "weight_map": weight_map},
        )

        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=layer_specs,
            runtime_model=runtime_model,
        )


class DeepSeekV4W8A8DirectoryLoader(SafetensorsDirectoryLoader):
    """Lazy loader for the local DeepSeekV4 Flash W8A8 checkpoint."""

    format_names = ("deepseek_v4_w8a8", "deepseek-v4-w8a8", "dsv4-w8a8")

    def _recognises(self, model_path: Path) -> bool:
        """Require a shard index and a config that names DeepSeekV4.

        Stricter than the Hugging Face loader on purpose: this one only claims a directory it
        can actually serve, so an unreadable config is a "no" rather than an error — the
        registry goes on to ask the next loader.
        """
        if not (model_path / "model.safetensors.index.json").exists():
            return False
        config_data = read_model_config(model_path)
        return is_deepseek_v4_config(config_data)

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        """Load tokenizer and metadata without materializing all quantized weights."""
        model_path = Path(request.model_dir)
        config_path = model_path / "config.json"
        index_path = model_path / "model.safetensors.index.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.json in {model_path}")
        if not index_path.exists():
            raise FileNotFoundError(f"Missing model.safetensors.index.json in {model_path}")

        config_data = json.loads(config_path.read_text())
        if not is_deepseek_v4_config(config_data):
            raise ValueError(f"{model_path} is not a DeepSeekV4 checkpoint")
        quantization = config_data.get("quantization_config", {})
        if quantization.get("quant_method") != "compressed-tensors":
            raise ValueError(
                "DeepSeekV4 serving requires the W8A8 compressed-tensors checkpoint; "
                f"got quant_method={quantization.get('quant_method')!r}"
            )

        trust_remote_code = bool(request.loader_options.get("trust_remote_code", False))
        tokenizer = load_tokenizer(model_path, trust_remote_code=trust_remote_code)
        config = _build_deepseek_v4_model_config(request.model_id, config_data, tokenizer)
        runtime = request.runtime_config or RuntimeConfig(max_seq_len=min(config.max_position_embeddings, 8192))
        layer_specs = _build_layer_specs(config)
        weight_map = _load_safetensors_weight_map(model_path)
        _validate_deepseek_v4_weight_index(weight_map, config_data)

        placeholder = torch.empty(0, config.hidden_size, dtype=torch.bfloat16)
        runtime_model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=placeholder,
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=placeholder,
            extra={
                "family": "deepseek_v4",
                "checkpoint_format": "w8a8-compressed-tensors",
                "config_data": config_data,
                "quantization_config": quantization,
                "weight_map": weight_map,
                "model_dir": str(model_path),
                "compress_ratios": tuple(int(ratio) for ratio in config_data["compress_ratios"]),
            },
        )

        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=layer_specs,
            runtime_model=runtime_model,
        )


class HybridQwenDirectoryLoader(SafetensorsDirectoryLoader):
    """Validate hybrid text metadata before staging weights in the executor."""

    family: str
    index_filename: str
    checkpoint_format: str

    def _recognises(self, model_path: Path) -> bool:
        return detect_model_family(read_model_config(model_path)) == self.family

    def _required_weights(self) -> set[str]:
        raise NotImplementedError

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        from pypto_serving.model.qwen3_8_27b.kernel_api import model_config

        model_path = Path(request.model_dir)
        config_data = read_model_config(model_path)
        cfg = model_config(self.family)
        if detect_model_family(config_data) != self.family:
            raise ValueError(f"{model_path} is not a {cfg.name} checkpoint")
        index_path = model_path / self.index_filename
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError(f"{index_path} has no weight_map object")
        elif self.family == "qwen3_5_0_8b" and (model_path / "model.safetensors").is_file():
            weight_map = _load_safetensors_weight_map(model_path)
        else:
            raise FileNotFoundError(f"Missing {self.index_filename} in {model_path}")

        text = qwen38_text_config(config_data)
        expected = {name: getattr(cfg, name) for name in (
            "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "linear_num_value_heads", "linear_num_key_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim", "full_attention_interval",
        )}
        mismatch = [
            f"{name}={text.get(name)!r} (expected {value})"
            for name, value in expected.items() if text.get(name) != value
        ]
        if mismatch:
            raise ValueError(f"Unsupported {cfg.name} text configuration: " + ", ".join(mismatch))

        fixed_options = {
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "attention_bias": False,
            "hidden_act": "silu",
            "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", False),
        }
        for name, value in fixed_options.items():
            if text.get(name, value) != value:
                raise ValueError(f"Unsupported {cfg.name} {name}: {text[name]!r}; expected {value!r}")
        layer_types = list(cfg.layer_types)
        if text.get("layer_types", layer_types) != layer_types:
            raise ValueError(f"{cfg.name} layer_types must match the hybrid attention layout")
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError(f"{cfg.name} supports only default text RoPE")
        if rope.get("partial_rotary_factor", 0.25) != 0.25:
            raise ValueError(f"{cfg.name} RoPE partial_rotary_factor must be 0.25")
        rope_theta = float(rope.get("rope_theta", text.get("rope_theta", 10_000_000.0)))
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError(f"{cfg.name} rope_theta must be finite and positive")

        missing = sorted(self._required_weights() - weight_map.keys())
        if missing:
            preview = ", ".join(missing[:8])
            raise KeyError(f"{cfg.name} checkpoint is missing {len(missing)} required tensors: {preview}")

        tokenizer = load_tokenizer(
            model_path,
            trust_remote_code=bool(request.loader_options.get("trust_remote_code", False)),
        )
        architectures = config_data.get("architectures")
        architecture = (
            str(architectures[0]) if isinstance(architectures, list) and architectures
            else "Qwen3_5ForConditionalGeneration"
        )
        config = ModelConfig(
            model_id=request.model_id,
            architecture=architecture,
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 262144)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            bos_token_id=config_data.get("bos_token_id", tokenizer.bos_token_id),
            eos_token_id=config_data.get("eos_token_id", tokenizer.eos_token_id),
            pad_token_id=config_data.get("pad_token_id", tokenizer.pad_token_id),
            torch_dtype=str(text.get("torch_dtype", "bfloat16")),
        )
        runtime = request.runtime_config or RuntimeConfig(max_seq_len=min(config.max_position_embeddings, 8192))
        placeholder = torch.empty(0, config.hidden_size, dtype=torch.bfloat16)
        runtime_model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=placeholder,
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=placeholder,
            extra={
                "family": self.family,
                "checkpoint_format": self.checkpoint_format,
                "config_data": config_data,
                "weight_map": weight_map,
                "model_dir": str(model_path),
            },
        )
        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=_build_layer_specs(config),
            runtime_model=runtime_model,
        )


class Qwen38W8A8DirectoryLoader(HybridQwenDirectoryLoader):
    """Eco-Tech Qwen3.8-27B ModelSlim weights."""

    family = "qwen3_8_27b"
    format_names = ("qwen3_8_w8a8", "qwen3.8-w8a8")
    index_filename = "quant_model_weights.safetensors.index.json"
    checkpoint_format = "w8a8-modelslim"

    def _required_weights(self) -> set[str]:
        from pypto_serving.model.qwen3_8_27b.weight_spec import (
            QWEN38_GLOBAL_RULES,
            QWEN38_NUM_LAYERS,
            qwen38_layer_weight_names,
        )

        required = {rule.source for rule in QWEN38_GLOBAL_RULES}
        for layer_id in range(QWEN38_NUM_LAYERS):
            required.update(qwen38_layer_weight_names(layer_id))
        return required


class Qwen35DirectoryLoader(HybridQwenDirectoryLoader):
    """Qwen3.5-0.8B BF16 weights with tied embeddings, packed by pypto-lib."""

    family = "qwen3_5_0_8b"
    format_names = ("qwen3_5_0_8b",)
    index_filename = "model.safetensors.index.json"
    checkpoint_format = "safetensors"

    def _required_weights(self) -> set[str]:
        from pypto_serving.model.qwen3_8_27b.kernel_api import load_module, model_config

        return {
            spec.name for spec in load_module("contract").text_weight_specs(model_config(self.family))
            if not spec.is_zero_offset and spec.role != "weight_scale" and spec.name != "lm_head.weight"
        }


def _build_deepseek_v4_model_config(
    model_id: str,
    config_data: dict,
    tokenizer: TokenizerAdapter,
) -> ModelConfig:
    """Build internal metadata for DeepSeekV4 Flash."""
    return ModelConfig(
        model_id=model_id,
        architecture=str(config_data.get("architectures", ["DeepseekV4ForCausalLM"])[0]),
        vocab_size=int(config_data["vocab_size"]),
        hidden_size=int(config_data["hidden_size"]),
        intermediate_size=int(config_data["moe_intermediate_size"]),
        num_hidden_layers=int(config_data["num_hidden_layers"]),
        num_attention_heads=int(config_data["num_attention_heads"]),
        num_key_value_heads=int(config_data.get("num_key_value_heads", 1)),
        head_dim=int(config_data["head_dim"]),
        max_position_embeddings=int(config_data["max_position_embeddings"]),
        rms_norm_eps=float(config_data["rms_norm_eps"]),
        rope_theta=float(config_data["rope_theta"]),
        bos_token_id=config_data.get("bos_token_id", tokenizer.bos_token_id),
        eos_token_id=config_data.get("eos_token_id", tokenizer.eos_token_id),
        pad_token_id=config_data.get("pad_token_id", tokenizer.pad_token_id),
        torch_dtype=str(config_data.get("torch_dtype", "bfloat16")),
    )


def _validate_deepseek_v4_weight_index(weight_map: dict[str, str], config_data: dict) -> None:
    """Fail early if the W8A8 checkpoint does not expose required tensor names."""
    required = [
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.wq_b.weight",
        "layers.0.attn.wq_b.scale",
        "layers.0.attn.wo_b.weight",
        "layers.0.attn.wo_b.scale",
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w1.scale",
    ]
    missing = [name for name in required if name not in weight_map]
    if missing:
        raise KeyError(f"DeepSeekV4 W8A8 checkpoint is missing required tensors: {', '.join(missing)}")
    ratios = config_data.get("compress_ratios")
    # One entry per hidden layer plus one per MTP/DSpark draft layer.  The MTP
    # release ships a single extra entry, the DSpark release three; serving
    # consumes only the hidden-layer prefix, so anything at least that long
    # with the final entry present is valid.
    if not isinstance(ratios, list) or len(ratios) < int(config_data["num_hidden_layers"]) + 1:
        raise ValueError(
            "DeepSeekV4 config compress_ratios must include one entry per hidden layer "
            "plus the draft/final entries"
        )


class Glm53W8A8DirectoryLoader(SafetensorsDirectoryLoader):
    """Load GLM metadata before executor-owned kernel and weight preparation."""

    format_names = ("glm53_w8a8", "glm53-w8a8")

    def _recognises(self, model_path: Path) -> bool:
        return is_glm53_config(read_model_config(model_path))

    def load(self, request: ModelLoadRequest) -> LoadedModel:
        from pypto_serving.model.glm53.weight_loader import load_checkpoint

        return load_checkpoint(request.model_id, request.model_dir, request.runtime_config)


class ModelLoader:
    """Registry that selects a model-format loader and loads models."""

    def __init__(self, format_loaders: list[ModelFormatLoader] | None = None) -> None:
        """Create a loader registry with optional custom format loaders."""
        from .deepseek_v41_a3.npu_executor import DeepSeekV41A3DirectoryLoader
        from .deepseek_v41.npu_executor import DeepSeekV41DirectoryLoader

        self._format_loaders = format_loaders or [
            Glm53W8A8DirectoryLoader(),
            DeepSeekV41A3DirectoryLoader(),
            DeepSeekV41DirectoryLoader(),
            DeepSeekV4W8A8DirectoryLoader(),
            Qwen38W8A8DirectoryLoader(),
            Qwen35DirectoryLoader(),
            HuggingFaceDirectoryLoader(),
        ]

    def register(self, format_loader: ModelFormatLoader) -> None:
        """Register an additional model format loader."""
        self._format_loaders.append(format_loader)

    def load(
        self,
        model_id: str,
        model_dir: str,
        runtime_config: RuntimeConfig | None = None,
        model_format: str | None = None,
        **loader_options: object,
    ) -> LoadedModel:
        """Load a model directory using an explicit or inferred format."""
        if model_format is not None and is_deepseek_v41_config(read_model_config(model_dir)):
            from .deepseek_v41.npu_executor import DeepSeekV41DirectoryLoader
            from .deepseek_v41_a3.npu_executor import DeepSeekV41A3DirectoryLoader

            a3 = DeepSeekV41A3DirectoryLoader()
            expected = a3 if a3.can_load(Path(model_dir)) else DeepSeekV41DirectoryLoader()
            if not expected.supports_format(model_format):
                raise ValueError(f"a V4.1 checkpoint requires model_format={expected.format_names[0]!r}")
        request = ModelLoadRequest(
            model_id=model_id,
            model_dir=model_dir,
            runtime_config=runtime_config,
            model_format=model_format,
            loader_options=loader_options,
        )
        loader = self._select_loader(request)
        return loader.load(request)

    def _select_loader(self, request: ModelLoadRequest) -> ModelFormatLoader:
        """Select the first registered loader that can handle a request."""
        model_path = Path(request.model_dir)
        if request.model_format is not None:
            for loader in self._format_loaders:
                if loader.supports_format(request.model_format):
                    return loader
            supported = sorted({name for loader in self._format_loaders for name in loader.format_names})
            raise ValueError(
                f"Unsupported model_format={request.model_format!r}. "
                f"Registered formats: {', '.join(supported)}"
            )

        for loader in self._format_loaders:
            if loader.can_load(model_path):
                return loader
        raise ValueError(
            f"Could not detect a supported model format in {model_path}. "
            "Pass model_format explicitly or register another format loader."
        )
