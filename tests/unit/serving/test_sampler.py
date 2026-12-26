# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests for nucleus top-p truncation and candidate filtering in Sampler."""

from __future__ import annotations

import pytest
import torch

from pypto_serving.config.types import SamplingCandidates, SamplingParams
from pypto_serving.model.common.executor.sampler import Sampler


def test_sample_top_p_includes_crossing_token_for_two_tokens():
    sampler = Sampler()
    logits = torch.log(torch.tensor([0.51, 0.49], dtype=torch.float32))
    seen = {
        sampler.sample(logits, SamplingParams(temperature=1.0, top_p=0.99, seed=seed))
        for seed in range(64)
    }
    assert seen == {0, 1}


def test_sample_top_p_includes_crossing_token_and_excludes_tail():
    sampler = Sampler()
    logits = torch.log(torch.tensor([0.45, 0.44, 0.11], dtype=torch.float32))
    seen = {
        sampler.sample(logits, SamplingParams(temperature=1.0, top_p=0.8, seed=seed))
        for seed in range(128)
    }
    assert seen == {0, 1}


def test_sample_from_candidates_top_p_includes_crossing_token():
    sampler = Sampler()
    two_token_candidates = SamplingCandidates(
        values=torch.log(torch.tensor([[0.51, 0.49]], dtype=torch.float32)),
        token_ids=torch.tensor([[10, 20]], dtype=torch.long),
    )
    seen_two = {
        sampler.sample_from_candidates(
            two_token_candidates,
            0,
            SamplingParams(temperature=1.0, top_p=0.99, seed=seed),
        )
        for seed in range(64)
    }
    assert seen_two == {10, 20}

    three_token_candidates = SamplingCandidates(
        values=torch.log(torch.tensor([[0.45, 0.44, 0.11]], dtype=torch.float32)),
        token_ids=torch.tensor([[10, 20, 30]], dtype=torch.long),
    )
    seen_three = {
        sampler.sample_from_candidates(
            three_token_candidates,
            0,
            SamplingParams(temperature=1.0, top_p=0.8, seed=seed),
        )
        for seed in range(128)
    }
    assert seen_three == {10, 20}


def test_sample_from_candidates_filters_forbidden_before_top_k():
    sampler = Sampler()
    candidates = SamplingCandidates(
        values=torch.tensor([[10.0, 9.0, 8.0]], dtype=torch.float32),
        token_ids=torch.tensor([[100, 200, 300]], dtype=torch.long),
    )

    assert sampler.sample_from_candidates(
        candidates,
        0,
        SamplingParams(temperature=0.0, top_p=1.0, top_k=1, forbidden_token_ids=(100,)),
    ) == 200

    sampled = {
        sampler.sample_from_candidates(
            candidates,
            0,
            SamplingParams(temperature=1.0, top_p=1.0, top_k=1, seed=seed, forbidden_token_ids=(100,)),
        )
        for seed in range(16)
    }
    assert sampled == {200}

    with pytest.raises(ValueError, match="no allowed tokens"):
        sampler.sample_from_candidates(
            candidates,
            0,
            SamplingParams(temperature=0.0, top_p=1.0, top_k=1, forbidden_token_ids=(100, 200, 300)),
        )
