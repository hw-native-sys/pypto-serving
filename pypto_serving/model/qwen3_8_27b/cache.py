# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cache geometry for the hybrid text kernels in pypto-lib."""

from __future__ import annotations

import math

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.model.qwen3_8_27b.kernel_api import QWEN3_8_27B, Qwen38Config, config as kernel_config


# The ModelSlim weight packer only handles the 27B checkpoint.
QWEN38_NUM_LAYERS = QWEN3_8_27B.num_hidden_layers
QWEN38_ATTENTION_LAYERS = QWEN3_8_27B.layers_of_type(kernel_config.FULL_ATTENTION)
QWEN38_GDN_LAYERS = QWEN3_8_27B.layers_of_type(kernel_config.LINEAR_ATTENTION)


def build_qwen38_cache_group_specs(
    max_seq_len: int, config: Qwen38Config = QWEN3_8_27B,
) -> tuple[KVCacheGroupSpec, KVCacheGroupSpec]:
    """Declare independent attention KV and per-sequence GDN state pools.

    The attention group reports the primary page capacity. The state group
    needs one block per live sequence, covering the full configured context;
    mutable state must not be shared as a partial prefix-cache page.
    """
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int):
        raise ValueError("max_seq_len must be a non-boolean integer")
    if not 0 < max_seq_len <= config.max_position_embeddings:
        raise ValueError(
            f"max_seq_len must be in [1, {config.max_position_embeddings}]"
        )

    # BF16 K/V pages and convolution windows, FP32 recurrent matrices.
    kv_bytes = config.num_full_attention_layers * 2 * kernel_config.KV_PAGE_SIZE * config.attention_kv_width * 2
    conv_bytes = (config.linear_conv_kernel_dim - 1) * config.qkv_width * 2
    recurrent_bytes = config.linear_num_value_heads * config.linear_value_head_dim * config.linear_key_head_dim * 4
    state_bytes = config.num_linear_layers * (conv_bytes + recurrent_bytes)
    return (
        KVCacheGroupSpec(
            name="attn_kv",
            layer_indices=config.layers_of_type(kernel_config.FULL_ATTENTION),
            spec=KVCacheSpec(
                block_size=kernel_config.KV_PAGE_SIZE,
                page_size_bytes=kv_bytes,
            ),
            max_blocks_per_seq=math.ceil(max_seq_len / kernel_config.KV_PAGE_SIZE),
        ),
        KVCacheGroupSpec(
            name="gdn_state",
            layer_indices=config.layers_of_type(kernel_config.LINEAR_ATTENTION),
            spec=KVCacheSpec(block_size=max_seq_len, page_size_bytes=state_bytes),
            max_blocks_per_seq=1,
        ),
    )
