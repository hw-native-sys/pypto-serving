# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host unit tests for generic KV prefix cache hash ownership."""

from __future__ import annotations

from pypto_serving.serving.memory.kv_cache import KvCacheManager


def test_duplicate_publish_release_and_eviction_preserves_live_owner():
    manager = KvCacheManager(num_blocks=2, block_size=4, enable_prefix_cache=True)
    owner, duplicate = manager.allocate_blocks(2)
    block_hash = b"shared-prefix-block"

    manager.cache_block(owner, block_hash)
    manager.cache_block(duplicate, block_hash)

    assert manager.hash_to_block.get(block_hash) is owner
    assert owner.block_hash == block_hash
    assert duplicate.block_hash is None

    manager.release(duplicate)
    reallocated = manager.allocate_blocks(1)
    assert reallocated == [duplicate]
    assert manager.hash_to_block.get(block_hash) is owner

    cached = manager.get_cached_block(block_hash)
    assert cached is owner
    assert owner.ref_cnt == 2


def test_duplicate_publish_invalidates_unowned_block_old_hash_without_touching_owner():
    manager = KvCacheManager(num_blocks=2, block_size=4, enable_prefix_cache=True)
    owner, other = manager.allocate_blocks(2)
    hash_a = b"prefix-a"
    hash_b = b"prefix-b"

    manager.cache_block(owner, hash_a)
    manager.cache_block(other, hash_b)
    manager.cache_block(other, hash_a)

    assert manager.hash_to_block.get(hash_a) is owner
    assert hash_b not in manager.hash_to_block
    assert other.block_hash is None


def test_evicting_unowned_stale_hash_block_does_not_evict_live_owner():
    manager = KvCacheManager(num_blocks=2, block_size=4, enable_prefix_cache=True)
    owner, stale = manager.allocate_blocks(2)
    block_hash = b"live-owner-hash"

    manager.cache_block(owner, block_hash)
    stale.block_hash = block_hash

    manager.release(stale)
    reallocated = manager.allocate_blocks(1)
    assert reallocated == [stale]
    assert stale.block_hash is None
    assert manager.hash_to_block.get(block_hash) is owner


def test_recaching_unowned_stale_hash_block_does_not_evict_live_owner():
    manager = KvCacheManager(num_blocks=2, block_size=4, enable_prefix_cache=True)
    owner, stale = manager.allocate_blocks(2)
    owner_hash = b"owner-hash"
    new_hash = b"new-hash"

    manager.cache_block(owner, owner_hash)
    stale.block_hash = owner_hash
    manager.cache_block(stale, new_hash)

    assert manager.hash_to_block.get(owner_hash) is owner
    assert manager.hash_to_block.get(new_hash) is stale
    assert stale.block_hash == new_hash
