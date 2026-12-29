# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for V4.1 routed-weight staging limits and rank ownership."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.model.deepseek_v41 import weight_loader
from pypto_serving.model.deepseek_v41.weight_loader import _ByteBudget


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("parallel_experts", [False, True])
@pytest.mark.parametrize("native_moe", [False, True])
@pytest.mark.parametrize("stack_ranks", [False, True])
def test_rank_local_decode_matches_stacked_slices(
    tmp_path, monkeypatch, world, parallel_experts, native_moe, stack_ranks,
):
    text = {
        "model_type": "deepseek_v41_text", "num_hidden_layers": 40, "n_routed_experts": 2 * world,
        "vocab_size": 8, "hidden_size": 4, "num_attention_heads": 1, "max_position_embeddings": 32,
        "head_dim": 4, "index_head_dim": 2, "hc_mult": 1, "rms_norm_eps": 1e-6,
        "kv_source_layer_ids": [2, 8, 14, 20], "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "candidate_source_layer_id": 20, "compress_ratios": [0] * 40,
    }
    for layer in text["index_source_layer_ids"]:
        text["compress_ratios"][layer] = 2 if layer < 20 else 1
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "text_config": text}))
    opened = []

    def create_loader(path, *, ep_rank, ep_size, **kwargs):
        assert ep_size == world
        assert kwargs["native_moe"] is native_moe
        opened.append(ep_rank)

        def load(name, *, session):
            value = 255
            if ".experts." in name:
                expert = int(name.split(".")[4])
                assert expert // 2 == ep_rank
                value = expert + 1
            payload = torch.full((2, 16), value, dtype=torch.uint8)
            return SimpleNamespace(weight=payload, scale=payload)

        return SimpleNamespace(
            model_dir=path, ep_rank=ep_rank, ep_size=ep_size, text=text, load=load,
            config=SimpleNamespace(num_hidden_layers=40), store=SimpleNamespace(slice_session=nullcontext),
            **kwargs,
        )

    def reservation(loader, layer, rank, ep_size, name):
        assert loader.ep_rank == rank and ep_size == world
        return 3 * 2 * 2 * 32  # Two experts, each with a 32-byte weight and scale.

    monkeypatch.setattr(weight_loader, "V41WeightLoader", create_loader)
    monkeypatch.setattr(weight_loader, "_routed_projection_reservation", reservation)
    monkeypatch.setattr(weight_loader, "pack_qkv_proj_weights", lambda first, *args: first.flatten())
    topology = SimpleNamespace(world=world, tp=1, dp=world)

    def slices(**kwargs):
        return list(weight_loader.iter_decode_weight_slices(
            tmp_path, topology, parallel_experts=parallel_experts, native_moe=native_moe, **kwargs,
        ))

    stacked = slices()
    assert opened == list(range(world))
    if not stack_ranks:
        opened.clear()
        grouped = slices(stack_ranks=False)
        assert opened == list(range(world))
        routed_group = next(item.value for item in grouped if item.name == "routed_w1")
        assert isinstance(routed_group, weight_loader._RankTensorGroup)
        reference = next(item.value for item in stacked if item.name == "routed_w1")
        for rank in range(world):
            assert torch.equal(routed_group[rank], reference[rank])
    for rank in (0, world - 1):
        opened.clear()
        local = slices(ep_rank=rank, max_bundle_bytes=8 << 10, stack_ranks=stack_ranks)
        assert opened == [rank]
        for one, all_ranks in zip(local, stacked, strict=True):
            assert (one.name, one.slot) == (all_ranks.name, all_ranks.slot)
            assert one.value.is_contiguous()
            assert torch.equal(one.value, all_ranks.value[rank:rank + 1])
        routed = next(item.value for item in local if item.name == "routed_w1")
        assert routed[0, :, 0, 0].tolist() == [2 * rank + 1, 2 * rank + 2]
        assert [(item.name, item.slot) for item in local[-8:]] == [
            (name, slot) for slot in range(4, 8) for name in ("index_wk", "index_norm_weight")
        ]
        assert all(not item.value.any() for item in local[-8:])
    opened.clear()
    for invalid in (-1, world, True):
        with pytest.raises(ValueError, match="EP rank"):
            slices(ep_rank=invalid)
    assert not opened


def test_routed_projection_budget_bounds_in_flight_bytes():
    budget = _ByteBudget(10)
    active = 0
    peak = 0
    lock = threading.Lock()

    def task():
        nonlocal active, peak
        budget.acquire(6)
        try:
            with lock:
                active += 6
                peak = max(peak, active)
            time.sleep(0.01)
            with lock:
                active -= 6
        finally:
            budget.release(6)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: task(), range(2)))
    assert peak == 6

    with pytest.raises(ValueError, match="requires 11 bytes"):
        budget.acquire(11)
