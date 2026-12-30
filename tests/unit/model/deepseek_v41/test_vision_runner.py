# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU contracts for optional P-side V4.1 vision prefill."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.model.deepseek_v41 import vision
from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner
from pypto_serving.model.deepseek_v41.resident_resources import PrefillForwardSegment
from pypto_serving.model.deepseek_v41.task_args import ForwardStep, RequestSlice


@dataclass(frozen=True)
class _Config:
    ring_heap: int = 0


class _Encoder:
    cfg = None
    run_config = _Config()
    calls = 0

    def __call__(self, patches, weights, h, w):
        self.calls += 1
        return None, torch.full((1, 2), 21, dtype=torch.bfloat16)


@pytest.fixture
def resources():
    raw = dict(vision_config=dict(downsample_ratio=2), image_token_id=99,
               text_config=dict(num_hidden_layers=4, n_routed_experts=2, hidden_size=2))
    topology = SimpleNamespace(world=2, tp=1, capacity=5)
    obj = vision.V41VisionResources(
        raw, topology, SimpleNamespace(tp_size=1), object(),
        lambda loaders, ids: ids[:, None].expand(-1, 2).bfloat16(),
    )
    obj.special = dict(image_start=20, image_newline=22, image_end=23)
    obj.text_bias = torch.zeros(4, 2)
    obj.vision_bias = torch.ones(4, 2)
    return obj


class _Host:
    def stage_full(self, step, embeddings, engram):
        self.step = step
        self.fields = {
            "full_embedding_ids": torch.zeros(2, 5, dtype=torch.long),
            "full_replay_rows": torch.tensor([[2, 3, 4, -1, -1], [0, -1, -1, -1, -1]]),
            "engram_ids": torch.ones(2, 10, 1, dtype=torch.int32),
        }
        return (5, 1)


def test_image_spans_cached_across_chunks_with_text_and_bounded_replay(resources):
    records = [dict(grid_h=2, grid_w=2, start=1, length=4, aligned=torch.full((2,), 21, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes())]
    image = RequestSlice("a", 0, 0, 0, (7, 99, 99), 6, {})
    text = RequestSlice("b", 0, 1, 0, (9, 8), 2, {})
    neighbour = RequestSlice("c", 1, 0, 0, (6,), 1, {})
    host = _Host()
    engram = SimpleNamespace(host=SimpleNamespace(pad_token_id=2))
    for i, chunk in enumerate((image, replace(image, start=3, token_ids=(99, 99, 5)))):
        resources.register("a", records, 6)
        step = ForwardStep("prefill", (chunk, text, neighbour), i)
        assert resources.overlaps(step)
        assert resources.stage(step, host, engram) == (5, 1)
        assert host.step.requests[0].token_ids == ((7, 2, 2), (2, 2, 5))[i]
        assert resources.embedding_weight[0, :, 0].tolist() == ([7, 20, 21, 9, 8], [22, 23, 5, 9, 8])[i]
        assert resources.embedding_weight[1, :, 0].tolist() == [6, 0, 0, 0, 0]
        assert host.fields["full_embedding_ids"].tolist() == [list(range(5))] * 2
        bias = resources.routing_bias.view(2, 4, 5, 2)
        assert bias[0, 0, :, 0].tolist() == ([0, 1, 1, 0, 0], [1, 1, 0, 0, 0])[i]
        assert bias[0, 2, :, 0].tolist() == [1 - i, 0, 0, 0, 0]
        assert not bias[1].any()
        hashes = host.fields["engram_ids"].view(2, 2, 5)
        assert torch.equal(hashes[0] == -1, bias[0, :2, :, 0].bool())
    with pytest.raises(ValueError, match="changed"):
        resources.register("a", [dict(records[0], aligned=b"different")], 6)
    with pytest.raises(ValueError, match="placeholder"):
        resources.stage(replace(step, requests=(replace(image, token_ids=(7, 8, 9)),)), host, engram)
    resources.release_request("a")
    assert not resources.overlaps(step)


def test_companion_bindings_do_not_replace_text_program_arguments(resources):
    segment = object.__new__(PrefillForwardSegment)
    segment.worker = segment.program = object()
    segment.metadata = SimpleNamespace(dynamic_full_arguments=lambda: {})
    segment.arguments = dict(embedding_weight=object(), correction_bias=object())
    segment.param_names = tuple(segment.arguments)
    args = segment._build_arguments(vision=resources)
    assert args["embedding_weight"] is resources.embedding_weight
    assert args["correction_bias"] is resources.routing_bias
    assert segment._build_arguments() == segment.arguments
    batch = SimpleNamespace(multimodal_inputs={"a": [object()]})
    assert V41ModelRunner.prepare_prefill(None, None, batch) is None

def test_transaction_resets_before_registration_and_releases_on_failure(resources):
    image = RequestSlice("a", 0, 0, 0, (7, 99, 99), 6, {})
    step = ForwardStep("prefill", (image,), 1)
    images = {"a": [dict(grid_h=2, grid_w=2, start=1, length=4, aligned=torch.full((2,), 21, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes())]}
    runner = object.__new__(V41ModelRunner)
    runner.resources = SimpleNamespace(vision_host=resources)
    runner.ledger = SimpleNamespace(owners={"a": image}, abort=lambda step, reset: reset("a", image))
    runner._reset_request = lambda key, _owner: resources.release_request(key)

    def execute(step, embeddings):
        assert resources.overlaps(step)
        raise ValueError("mock prefill failure")

    runner._execute_step = execute
    with pytest.raises(ValueError, match="mock prefill failure"):
        runner._run_transaction(step, None, initialize_requests=("a",), images=images)
    assert not resources.requests


def test_prefill_rejects_unencoded_images(resources):
    with pytest.raises(ValueError, match="packed BF16"):
        resources.register("a", [dict(grid_h=2, grid_w=2, start=1, length=4, data=b"image")], 6)


def test_vision_layer_heap_tracks_lib_query_tile():
    cfg = SimpleNamespace(dim=1024, intermediate=2816, language_dim=5120, downsample=3)
    cfg.attention_scratch_bytes = lambda rows: 4 * 32 * 128 * ((rows + 63) // 64 * 64)
    assert vision.vision_ring_heaps(cfg, 50, 52)[2] == 512 << 20


def test_vision_session_reuses_worker_after_ring_normalization(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    @dataclass
    class Config:
        ring_heap: object = ()

        def __post_init__(self):
            self.ring_heap = list(self.ring_heap)

    worker = MagicMock()
    monkeypatch.setitem(sys.modules, "pypto.runtime", SimpleNamespace(ChipWorker=worker))
    monkeypatch.delenv("PYPTO_V41_VISION_RING_HEAP", raising=False)
    monkeypatch.setattr(vision, "image_patches", lambda *_: None)
    monkeypatch.setattr(vision, "vision_ring_heaps", lambda cfg, h, w: (1, 1, h << 20, 1))
    session = vision.VisionSession(".", 0)
    session.encoder = _Encoder()
    session.encoder.run_config = Config()
    session.weights = session.config = None
    for height in [256, 512, 256, 1024, 512]:
        session.encode([dict(data=b"", grid_h=height, grid_w=1, start=0, length=4)])
    assert session.encoder.calls == 5
    assert worker.call_count == 2
    assert worker.return_value.__exit__.call_count == 1
    session.close()
    assert worker.return_value.__exit__.call_count == 2
