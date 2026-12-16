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
import logging
from dataclasses import dataclass
from pathlib import Path

from pypto_serving.model.model_family import detect_model_family, read_model_config


logger = logging.getLogger(__name__)


class TokenizerAdapter:
    """Minimal tokenizer interface required by the generation engine."""

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs without adding prompt specials."""
        raise NotImplementedError

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs into text."""
        raise NotImplementedError

    def get_vocab(self) -> dict[str, int]:
        """Return the vocabulary used to resolve model control tokens."""
        raise NotImplementedError

    @property
    def all_special_ids(self) -> tuple[int, ...]:
        """Return token IDs that must not leak into public text."""
        return ()

    @property
    def output_parser_id(self) -> str | None:
        """Return the Serving output parser registered for this tokenizer."""
        return None

    @property
    def output_parser_requires_tool_context(self) -> bool:
        """Whether parsing is needed only for requests with tool context."""
        return False

    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs) -> str:
        """Encode chat messages into the model's generation prompt."""
        raise NotImplementedError

    @property
    def bos_token_id(self) -> int | None:
        """Return the beginning-of-sequence token ID, if available."""
        return None

    @property
    def eos_token_id(self) -> int | None:
        """Return the end-of-sequence token ID, if available."""
        return None

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """Return all model termination tokens, including the primary EOS."""
        return () if self.eos_token_id is None else (int(self.eos_token_id),)

    @property
    def pad_token_id(self) -> int | None:
        """Return the padding token ID, if available."""
        return None


@dataclass
class TransformersTokenizerAdapter(TokenizerAdapter):
    """Tokenizer adapter backed by ``transformers.AutoTokenizer``."""

    tokenizer: object

    @classmethod
    def from_pretrained(cls, model_dir: str, trust_remote_code: bool = False) -> "TransformersTokenizerAdapter":
        """Load a local Hugging Face tokenizer directory."""
        try:
            from transformers import AutoTokenizer, PreTrainedTokenizerFast
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for the current local Hugging Face tokenizer adapter."
            ) from exc

        fallback_errors: tuple[type[BaseException], ...] = (OSError, ValueError, TypeError, AttributeError)
        try:
            from huggingface_hub.errors import StrictDataclassFieldValidationError
        except ImportError:
            pass
        else:
            fallback_errors += (StrictDataclassFieldValidationError,)

        model_path = Path(model_dir)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path),
                local_files_only=True,
                trust_remote_code=trust_remote_code,
                use_fast=True,
            )
        except fallback_errors as exc:
            if not (model_path / "tokenizer.json").exists():
                raise
            logger.warning(
                "AutoTokenizer.from_pretrained failed for %s: %s; falling back to local tokenizer.json",
                model_path,
                exc,
            )
            tokenizer = _load_fast_tokenizer_from_file(model_path, PreTrainedTokenizerFast)
        return cls(tokenizer=tokenizer)

    @classmethod
    def from_tokenizer_file(cls, model_dir: str) -> "TransformersTokenizerAdapter":
        """Load ``tokenizer.json`` directly without consulting model config."""
        try:
            from transformers import PreTrainedTokenizerFast
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for the current local Hugging Face tokenizer adapter."
            ) from exc

        return cls(tokenizer=_load_fast_tokenizer_from_file(Path(model_dir), PreTrainedTokenizerFast))

    def encode(self, text: str) -> list[int]:
        """Encode text using the wrapped Hugging Face tokenizer."""
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return encoded if type(encoded) is list else list(encoded)

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs with request-selectable special-token handling."""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def convert_tokens_to_ids(self, tokens):
        """Resolve token string(s) via the wrapped tokenizer when supported."""
        convert = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            return convert(tokens)
        return None

    @property
    def unk_token_id(self) -> int | None:
        """Return the wrapped tokenizer UNK token ID, if any."""
        return getattr(self.tokenizer, "unk_token_id", None)

    def get_vocab(self) -> dict[str, int]:
        """Return a stable copy of the wrapped tokenizer vocabulary."""
        return dict(self.tokenizer.get_vocab())

    @property
    def all_special_ids(self) -> tuple[int, ...]:
        """Return all special-token IDs exposed by the wrapped tokenizer."""
        return tuple(int(token_id) for token_id in self.tokenizer.all_special_ids)

    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs) -> str:
        """Apply the Hugging Face chat template loaded with the tokenizer."""
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    @property
    def bos_token_id(self) -> int | None:
        """Return the wrapped tokenizer BOS token ID."""
        return self.tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int | None:
        """Return the wrapped tokenizer EOS token ID."""
        return self.tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int | None:
        """Return the wrapped tokenizer PAD token ID."""
        return self.tokenizer.pad_token_id


@dataclass
class DeepSeekV4TokenizerAdapter(TransformersTokenizerAdapter):
    """Tokenizer adapter for DeepSeek V4's Python-defined chat encoding."""

    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs) -> str:
        from pypto_serving.model.deepseek.encoding import encode_messages

        thinking = bool(kwargs.get("thinking", False) or kwargs.get("enable_thinking", False))
        reasoning_effort = kwargs.get("reasoning_effort")
        if reasoning_effort == "none":
            thinking = False
            reasoning_effort = None
        return encode_messages(
            messages,
            thinking=thinking,
            reasoning_effort=reasoning_effort if isinstance(reasoning_effort, str) else None,
            tools=kwargs.get("tools"),
            drop_thinking=kwargs.get("drop_thinking", True),
        )

    @property
    def output_parser_id(self) -> str | None:
        """DeepSeek V4 emits reasoning control tokens understood by Serving."""
        return "deepseek_v4"


@dataclass
class Glm53TokenizerAdapter(TransformersTokenizerAdapter):
    """GLM tokenizer with the published generation termination tokens."""

    termination_ids: tuple[int, ...] = ()

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self.termination_ids or super().eos_token_ids


def load_tokenizer(model_dir: str | Path, *, trust_remote_code: bool = False) -> TokenizerAdapter:
    """Load a local tokenizer and select any model-specific chat encoding."""
    model_path = Path(model_dir)
    model_config = read_model_config(model_path)
    family = detect_model_family(model_config)
    if family == "deepseek_v41":
        from .deepseek_v41.encoding import DeepSeekV41TokenizerAdapter

        adapter_cls = DeepSeekV41TokenizerAdapter
    elif family == "deepseek_v4":
        adapter_cls = DeepSeekV4TokenizerAdapter
    elif model_config.get("model_type") == "qwen3":
        from .qwen.encoding import Qwen3TokenizerAdapter

        adapter_cls = Qwen3TokenizerAdapter
    elif family == "glm53":
        adapter_cls = Glm53TokenizerAdapter
    else:
        # Qwen3.8 (model_type "qwen3_5") lands here deliberately, and needs no adapter of its
        # own: transformers already aliases the reasoning field Qwen3-14B's adapter renames,
        # and declaring no output parser is what makes Serving reject a tools request up front.
        #
        # Do not route it to Qwen3TokenizerAdapter to "enable" tool calls. Qwen3.8 emits
        # <tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>,
        # while Qwen3ToolParser hands that body to json.loads, so every call would raise
        # part-way through a generation that had already been paid for. Qwen3.8's shape is the
        # one serving/reasoning/deepseek_v4_tools.py parses, so a parser for it belongs beside
        # that one -- and needs the request's parameter types, which OutputParserSpec does not
        # carry, because <parameter=KEY> has no inline type tag the way DSML's string= does.
        adapter_cls = TransformersTokenizerAdapter
    if (model_path / "tokenizer.json").exists():
        adapter = adapter_cls.from_tokenizer_file(str(model_path))
    else:
        adapter = adapter_cls.from_pretrained(
            str(model_path),
            trust_remote_code=trust_remote_code,
        )
    generation_path = model_path / "generation_config.json"
    if isinstance(adapter, Glm53TokenizerAdapter) and generation_path.exists():
        eos = json.loads(generation_path.read_text()).get("eos_token_id")
        values = eos if isinstance(eos, list) else [] if eos is None else [eos]
        adapter.termination_ids = tuple(int(value) for value in values)
    return adapter

def _token_content(value: object) -> str | None:
    """Extract a special token string from tokenizer_config JSON."""
    if isinstance(value, dict):
        content = value.get("content")
        return content if isinstance(content, str) else None
    return value if isinstance(value, str) else None


def _load_fast_tokenizer_from_file(model_path: Path, tokenizer_cls: type) -> object:
    """Load a local tokenizer.json with special tokens from tokenizer_config."""
    tokenizer_file = model_path / "tokenizer.json"
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_path}")
    tokenizer_payload = json.loads(tokenizer_file.read_text())
    config_path = model_path / "tokenizer_config.json"
    tokenizer_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    special_tokens: dict[str, object] = {
        name: _token_content(tokenizer_config.get(name))
        for name in ("bos_token", "eos_token", "pad_token", "unk_token")
        if _token_content(tokenizer_config.get(name)) is not None
    }
    registered = set(special_tokens.values())
    additional_special_tokens: list[str] = []
    for token in tokenizer_payload.get("added_tokens", ()):
        if not isinstance(token, dict) or token.get("special") is not True:
            continue
        content = token.get("content")
        if (
            isinstance(content, str)
            and content not in registered
        ):
            additional_special_tokens.append(content)
            registered.add(content)
    if additional_special_tokens:
        special_tokens["additional_special_tokens"] = additional_special_tokens
    chat_template = tokenizer_config.get("chat_template")
    if not chat_template and (model_path / "chat_template.jinja").is_file():
        chat_template = (model_path / "chat_template.jinja").read_text()
    if isinstance(chat_template, (str, dict)):
        special_tokens["chat_template"] = chat_template
    return tokenizer_cls(tokenizer_file=str(tokenizer_file), **special_tokens)
