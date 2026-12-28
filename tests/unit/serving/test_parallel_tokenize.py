# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for bit-exact special-token parallel prompt tokenization."""

from types import SimpleNamespace

from pypto_serving.serving.engine.async_engine import (
    _PARALLEL_ENCODE_MIN_CHARS,
    _build_parallel_encode_plan,
    _encode_prompt_with_plan,
)


class _FakeEncoding:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _FakeRustBackend:
    def __init__(self, added_tokens, *, add_prefix_space: bool = False):
        self._added = added_tokens
        self._add_prefix_space = add_prefix_space
        self.batch_calls: list[list[str]] = []

    def get_added_tokens_decoder(self):
        return self._added

    def encode_piece(self, text: str) -> list[int]:
        if self._add_prefix_space and text and not text.startswith(" "):
            text = " " + text
        return [ord(ch) for ch in text]

    def encode_batch(self, texts: list[str], *, add_special_tokens: bool = False):
        self.batch_calls.append(list(texts))
        return [_FakeEncoding(self.encode_piece(t)) for t in texts]


class _FakeFastTokenizer:
    def __init__(
        self,
        *,
        bos: list[int] | None = None,
        eos: list[int] | None = None,
        lstrip: bool = False,
        add_prefix_space: bool = False,
        dedup_bos: bool = False,
    ):
        self.is_fast = True
        self._bos = bos or []
        self._eos = eos or []
        self._dedup_bos = dedup_bos
        self.bos_token = "<|bos|>" if bos else None
        self.all_special_tokens = ["<|bos|>", "<|eos|>"]
        self._special_ids = {"<|bos|>": 1000, "<|eos|>": 1001}
        added = {
            1000: SimpleNamespace(
                content="<|bos|>", special=True, lstrip=lstrip, rstrip=False,
                single_word=False, normalized=False,
            ),
            1001: SimpleNamespace(
                content="<|eos|>", special=True, lstrip=False, rstrip=False,
                single_word=False, normalized=False,
            ),
        }
        self._tokenizer = _FakeRustBackend(added, add_prefix_space=add_prefix_space)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special_ids[token]

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        raw: list[int] = []
        idx = 0
        while idx < len(text):
            matched = None
            for tok_str, tid in self._special_ids.items():
                if text.startswith(tok_str, idx):
                    matched = (tok_str, tid)
                    break
            if matched is not None:
                raw.append(matched[1])
                idx += len(matched[0])
            else:
                next_pos = len(text)
                for tok_str in self._special_ids:
                    pos = text.find(tok_str, idx)
                    if pos != -1 and pos < next_pos:
                        next_pos = pos
                raw.extend(self._tokenizer.encode_piece(text[idx:next_pos]))
                idx = next_pos
        if self._tokenizer._add_prefix_space and text and not text.startswith(" "):
            # Simulate SentencePiece prepend_scheme='first': leading space only at string start.
            raw = []
            idx = 0
            first_piece = True
            while idx < len(text):
                matched = None
                for tok_str, tid in self._special_ids.items():
                    if text.startswith(tok_str, idx):
                        matched = (tok_str, tid)
                        break
                if matched is not None:
                    raw.append(matched[1])
                    idx += len(matched[0])
                    first_piece = False
                else:
                    next_pos = len(text)
                    for tok_str in self._special_ids:
                        pos = text.find(tok_str, idx)
                        if pos != -1 and pos < next_pos:
                            next_pos = pos
                    seg = text[idx:next_pos]
                    if first_piece and seg and not seg.startswith(" "):
                        seg = " " + seg
                    raw.extend([ord(ch) for ch in seg])
                    first_piece = False
                    idx = next_pos
        if not add_special_tokens:
            return raw
        prefix = self._bos
        if self._dedup_bos and prefix and raw[:len(prefix)] == prefix:
            prefix = []
        return [*prefix, *raw, *self._eos]


def test_parallel_encode_bit_exact_and_uses_encode_batch_for_long_prompts():
    tok = _FakeFastTokenizer(bos=[1000], eos=[1002])
    plan = _build_parallel_encode_plan(tok)
    assert plan is not None

    # Short prompts bypass batch split.
    short = "<|bos|>hello<|eos|>world"
    assert _encode_prompt_with_plan(tok, short, plan) == tok.encode(short)
    assert tok._tokenizer.batch_calls == []

    # Long multi-turn prompts split across special tokens and match bit-for-bit.
    turn = "abcdef0123456789" * 200
    long_prompt = "<|bos|>" + "<|eos|>".join(f"turn-{i}:{turn}" for i in range(10)) + "<|eos|>"
    assert len(long_prompt) >= _PARALLEL_ENCODE_MIN_CHARS
    got = _encode_prompt_with_plan(tok, long_prompt, plan)
    assert got == tok.encode(long_prompt)
    assert len(tok._tokenizer.batch_calls) == 1
    assert len(tok._tokenizer.batch_calls[0]) == 10

    # Also works through TransformersTokenizerAdapter (add_special_tokens=False).
    from pypto_serving.model.tokenizer import TransformersTokenizerAdapter

    tok_wrapped = _FakeFastTokenizer(bos=[1000], eos=[1002])
    adapter = TransformersTokenizerAdapter(tokenizer=tok_wrapped)
    adapter_plan = _build_parallel_encode_plan(adapter)
    assert adapter_plan is not None and adapter_plan[3] == () and adapter_plan[4] == ()
    assert _encode_prompt_with_plan(adapter, long_prompt, adapter_plan) == adapter.encode(long_prompt)
    assert len(tok_wrapped._tokenizer.batch_calls) == 1


def test_parallel_encode_rejects_add_prefix_space_and_lstrip_and_bos_dedup():
    # SentencePiece-like add_prefix_space violates split invariance -> rejected.
    tok_sp = _FakeFastTokenizer(add_prefix_space=True)
    assert _build_parallel_encode_plan(tok_sp) is None

    # lstrip special token is excluded while clean <|eos|> remains eligible.
    tok_lstrip = _FakeFastTokenizer(lstrip=True)
    plan_lstrip = _build_parallel_encode_plan(tok_lstrip)
    assert plan_lstrip is not None
    assert "<|bos|>" not in plan_lstrip[2]
    assert "<|eos|>" in plan_lstrip[2]

    # Conditional BOS dedup is rejected outright to prevent double-BOS on rendered chat prompts.
    tok_dedup = _FakeFastTokenizer(bos=[1000], dedup_bos=True)
    assert _build_parallel_encode_plan(tok_dedup) is None

    # Active padding or truncation on the Rust backend must reject parallel batching.
    tok_pad = _FakeFastTokenizer()
    tok_pad._tokenizer.padding = {"pad_id": 0}
    assert _build_parallel_encode_plan(tok_pad) is None
    tok_trunc = _FakeFastTokenizer()
    tok_trunc._tokenizer.truncation = {"max_length": 128}
    assert _build_parallel_encode_plan(tok_trunc) is None

    # Verified special token that is a substring of an unverified added token is excluded.
    tok_sub = _FakeFastTokenizer()
    orig_decoder = tok_sub._tokenizer.get_added_tokens_decoder
    tok_sub._tokenizer.get_added_tokens_decoder = lambda: {
        **orig_decoder(),
        9999: SimpleNamespace(
            content="<|eos|>extra",
            special=True,
            lstrip=False,
            rstrip=True,
            single_word=False,
            normalized=False,
        ),
    }
    plan_sub = _build_parallel_encode_plan(tok_sub)
    assert plan_sub is not None
    assert "<|eos|>" not in plan_sub[2]
    assert "<|bos|>" in plan_sub[2]
