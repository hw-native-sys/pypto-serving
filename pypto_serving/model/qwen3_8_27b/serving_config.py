# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Serving configuration for the hybrid Qwen W8A8 kernels."""

from dataclasses import replace

from pypto_serving.model.model_family import detect_model_family
from pypto_serving.model.qwen3_8_27b.cache import build_qwen38_cache_group_specs
from pypto_serving.model.qwen3_8_27b.kernel_api import model_config
from pypto_serving.model.qwen3_8_27b.npu_executor import load_qwen38_serving_contract, uses_packed_prefill
from pypto_serving.model.serving_config import ModelServingConfig, ServingOptions


def configure(options: ServingOptions) -> ModelServingConfig:
    parallel = options.parallel_config("replica")
    if parallel.tensor_parallel_size != 1 or parallel.expert_parallel_size != 1:
        raise ValueError("Hybrid Qwen kernels currently require --tp 1 and --ep 1")
    family = detect_model_family(options.checkpoint)
    config = model_config(family)
    contract = load_qwen38_serving_contract(config=config)
    runtime = options.runtime
    if runtime.page_size != contract.kv_page_tokens:
        raise ValueError(f"Hybrid Qwen kernels require --block-size {contract.kv_page_tokens}")
    if runtime.max_batch_size > contract.max_decode_batch_size:
        raise ValueError(f"Hybrid Qwen decode supports at most --max-num-seqs {contract.max_decode_batch_size}")

    prefill_tokens = min(
        runtime.max_num_batched_tokens,
        options.long_prefill_token_threshold or runtime.max_num_batched_tokens,
        runtime.max_seq_len,
    )
    if uses_packed_prefill(family, options.platform):
        contract.validate_prefill_tokens(prefill_tokens)
    elif type(prefill_tokens) is not int or prefill_tokens <= 0:
        raise ValueError("The prefill token budget must be a positive integer")
    runtime = replace(
        runtime,
        kv_cache_groups=build_qwen38_cache_group_specs(runtime.max_seq_len, config),
        max_prefill_tokens_per_request=prefill_tokens,
        requires_homogeneous_prefill_decode=contract.requires_homogeneous_prefill_decode,
        preserve_prefill_chunks=contract.preserve_prefill_chunks,
    )
    return ModelServingConfig("PyptoQwen38Executor", parallel, runtime)
