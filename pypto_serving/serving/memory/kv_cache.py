# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import array
import hashlib
import math
import struct
import sys
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import torch

from pypto_serving.config.types import KVCacheGroupSpec, KvAllocation, ModelConfig, RuntimeConfig
from pypto_serving.tools.profile import profile_span
from .checkpoint import GroupCheckpointWriter, GroupPrefixCheckpoints
from .reservation import GroupCacheReservation, GroupedCacheReservations


NONE_HASH = hashlib.sha256(b"pypto-serving-prefix-root/v1").digest()


def aligned_prefix_cache_boundary(token_count: int, alignment: int, *, replay_tokens: int = 0) -> int:
    """Return the common page boundary before the required local replay."""
    return max(0, token_count - max(1, replay_tokens)) // alignment * alignment


class KVCacheCapacityError(RuntimeError):
    """Raised when a cache allocation cannot fit in the physical pools."""


_NEEDS_BYTESWAP = sys.byteorder == "little"
_ARRAY_Q_IS_8 = array.array("q").itemsize == 8


def _packed_tokens(token_ids: Sequence[int]) -> memoryview | None:
    if not _ARRAY_Q_IS_8:
        return None
    try:
        buf = array.array("q", token_ids)
    except (TypeError, OverflowError):
        return None
    if _NEEDS_BYTESWAP:
        buf.byteswap()
    return memoryview(buf)


def _hash_payload(parent_hash, length, payload):
    digest = hashlib.sha256(parent_hash)
    digest.update(struct.pack(">I", length))
    digest.update(payload)
    return digest.digest()


def hash_block_tokens(parent_hash: bytes, token_ids: tuple[int, ...]) -> bytes:
    """Return a stable chained digest suitable for cross-process identity."""
    payload = _packed_tokens(token_ids)
    if payload is None:
        payload = struct.pack(f">{len(token_ids)}q", *map(int, token_ids))
    return _hash_payload(parent_hash, len(token_ids), payload)


@dataclass(slots=True)
class KVCacheBlock:
    """Metadata for one physical KV cache page/block."""

    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    prev_free: "KVCacheBlock | None" = field(default=None, repr=False)
    next_free: "KVCacheBlock | None" = field(default=None, repr=False)


class _PrefixHistory:
    """Track page demand as candidate boundaries move backwards."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.length = 0
        self.required = 0
        self.load_bytes = 0
        self.offloaded = 0

    def demand(self, length, measure):
        if length > self.length:
            start, stop, direction = self.length, length, 1
        else:
            start, stop, direction = length, self.length, -1
        for index in range(start, stop):
            required, size, offloaded = measure(self.blocks[index])
            self.required += direction * required
            self.load_bytes += direction * size
            self.offloaded += direction * offloaded
        self.length = length
        return self.required, self.load_bytes, self.offloaded


@dataclass(frozen=True)
class KVCacheBlocks:
    """Scheduler-facing KV blocks grouped by cache group."""

    blocks: tuple[list[KVCacheBlock], ...]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return tuple([block.block_id for block in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        if len(self.blocks) != 1:
            raise ValueError("get_unhashed_block_ids requires one KV cache group")
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]


class FreeKVCacheBlockQueue:
    """Doubly-linked free block queue in eviction order."""

    def __init__(self) -> None:
        self.head: KVCacheBlock | None = None
        self.tail: KVCacheBlock | None = None
        self.count: int = 0

    def append(self, block: KVCacheBlock) -> None:
        block.prev_free = self.tail
        block.next_free = None
        if self.tail is not None:
            self.tail.next_free = block
        else:
            self.head = block
        self.tail = block
        self.count += 1

    def append_n(self, blocks: Sequence[KVCacheBlock], *, front: bool = False) -> None:
        """Link a known batch once, preserving its supplied eviction order."""
        if not blocks:
            return
        first, last = blocks[0], blocks[-1]
        previous = None
        for block in blocks:
            block.prev_free = previous
            if previous is not None:
                previous.next_free = block
            previous = block
        if front:
            last.next_free = self.head
            if self.head is not None:
                self.head.prev_free = last
            else:
                self.tail = last
            self.head = first
        else:
            first.prev_free = self.tail
            last.next_free = None
            if self.tail is not None:
                self.tail.next_free = first
            else:
                self.head = first
            self.tail = last
        self.count += len(blocks)

    def move_to_front(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Relink known queued nodes in O(batch size), without scanning the queue."""
        blocks = list({block.block_id: block for block in blocks}.values())
        for block in blocks:
            self.remove(block)
        self.append_n(blocks, front=True)

    def popleft(self) -> KVCacheBlock | None:
        if self.head is None:
            return None
        block = self.head
        self.remove(block)
        return block

    def remove(self, block: KVCacheBlock) -> None:
        if block != self.head and block != self.tail and block.prev_free is None and block.next_free is None:
            return
        prev_b = block.prev_free
        next_b = block.next_free
        if prev_b is not None:
            prev_b.next_free = next_b
        else:
            self.head = next_b
        if next_b is not None:
            next_b.prev_free = prev_b
        else:
            self.tail = prev_b
        block.prev_free = None
        block.next_free = None
        self.count -= 1

    def __len__(self) -> int:
        return self.count


@dataclass
class _CachePool:
    """Paged KV cache storage for one registered model.

    ``key_pages`` / ``value_pages`` are allocated lazily on first access
    via ``write_tokens`` or ``read_context``.  NPU serving paths never
    trigger the allocation — they manage KV cache on-device through the
    runner.
    """

    page_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_blocks_per_seq: int
    num_pages: int
    kv_dtype: torch.dtype
    key_pages: torch.Tensor | None = None
    value_pages: torch.Tensor | None = None


@dataclass
class _GroupBlockPool:
    """Rank-partitioned physical block namespaces for one cache family."""

    spec: KVCacheGroupSpec
    blocks: list[KVCacheBlock]
    blocks_per_partition: int
    free_queues: tuple[FreeKVCacheBlockQueue, ...]
    request_blocks: dict[str, list[KVCacheBlock | None]] = field(default_factory=dict)
    request_local_ids: dict[str, list[int]] = field(default_factory=dict)
    request_partitions: dict[str, int] = field(default_factory=dict)
    request_logical_blocks: dict[str, int] = field(default_factory=dict)
    hash_to_block: dict[tuple[int, bytes], KVCacheBlock] = field(default_factory=dict)
    partition_hash_to_block: tuple[dict[bytes, KVCacheBlock], ...] = field(init=False)
    token_capacity: int = field(init=False)
    is_sliding: bool = field(init=False)
    max_blocks_per_seq: int = field(init=False)
    prefix_cacheable: bool = field(init=False)
    is_eagle_group: bool = field(init=False)
    is_checkpoint_state: bool = field(init=False)
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.partition_hash_to_block = tuple({} for _ in range(len(self.free_queues)))
        self.token_capacity = self.spec.spec.token_capacity
        self.is_sliding = self.spec.sliding_window is not None
        self.max_blocks_per_seq = self.spec.max_blocks_per_seq
        self.prefix_cacheable = self.spec.prefix_cacheable
        self.is_eagle_group = self.spec.is_eagle_group
        self.is_checkpoint_state = self.spec.is_checkpoint_state
        self.name = self.spec.name

    def num_free_blocks_in(self, partition: int) -> int:
        return len(self.free_queues[partition])

    def local_block_id(self, block: KVCacheBlock) -> int:
        return block.block_id % self.blocks_per_partition

    def block_from_local_id(self, partition: int, block_id: int) -> KVCacheBlock:
        if not 0 <= partition < len(self.free_queues):
            raise ValueError(f"Invalid cache partition {partition}")
        if not 0 <= block_id < self.blocks_per_partition:
            raise ValueError(
                f"Invalid local block ID {block_id} for cache group {self.spec.name!r}"
            )
        return self.blocks[partition * self.blocks_per_partition + block_id]


class _RequestPinToken:
    """Per-request-ownership pin state for O(1) full-history snapshot fencing."""

    __slots__ = ("live_snapshots", "deferred_groups")

    def __init__(self) -> None:
        # Maps each live snapshot id -> {group_name: visible_block_count}.
        self.live_snapshots: dict[int, dict[str, int]] = {}
        self.deferred_groups: dict[str, tuple[_GroupBlockPool, int, list[KVCacheBlock]]] | None = None


@dataclass(slots=True, eq=False)
class GroupBlockSnapshot:
    """Host-only pin returned by the cache manager; release through that manager."""

    _owner: KvCacheManager | None = field(repr=False)
    # The ring endpoint is frozen at capture; live tables may subsequently wrap/COW.
    _groups: tuple[tuple[_GroupBlockPool, int, tuple[KVCacheBlock, ...], int | None], ...] = field(repr=False)
    _request_pin: _RequestPinToken | None = field(default=None, repr=False)


class KvCacheManager:
    """Unified KV block metadata and paged KV tensor storage manager."""

    def __init__(
        self,
        *,
        num_blocks: int | None = None,
        block_size: int = 64,
        enable_prefix_cache: bool = True,
        enable_dplb: bool = False,
    ) -> None:
        """Create an empty registry of model-specific KV pools."""
        self._pools: dict[str, _CachePool] = {}
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        self.blocks: list[KVCacheBlock] = []
        self.free_queue = FreeKVCacheBlockQueue()
        self.hash_to_block: dict[bytes, KVCacheBlock] = {}
        self.request_blocks: dict[str, list[KVCacheBlock]] = {}
        self._group_pools: dict[str, _GroupBlockPool] = {}
        self._group_pool_items: tuple[tuple[str, _GroupBlockPool], ...] = ()
        self._group_pool_names: frozenset[str] = frozenset()
        self._has_checkpoint_state_groups: bool = False
        self._group_request_partitions: dict[str, int] = {}
        self._request_pin_tokens: dict[str, _RequestPinToken] = {}
        self._group_revisions: list[int] = []
        self.enable_dplb = enable_dplb
        # PD installs role-specific compute load; allocator capacity checks
        # continue to count every owner, including remote-write reservations.
        self.dplb_partition_load: Callable[[int], dict[int, tuple]] | None = None
        self._group_request_tokens: dict[str, int] = {}
        self._next_group_partition = 0
        self._group_checkpoints: GroupPrefixCheckpoints | None = None
        self.checkpoint_writer = GroupCheckpointWriter(self)
        self._reservations: GroupedCacheReservations | None = None
        self.tiering = None
        if num_blocks is not None:
            self._init_blocks(num_blocks, block_size)

    @property
    def num_free_blocks(self) -> int:
        """Return the number of immediately allocatable KV blocks."""
        return self.free_queue.count

    @property
    def num_blocks(self) -> int:
        """Return the total number of physical KV blocks."""
        return len(self.blocks)

    @property
    def usage(self) -> float:
        """Return the highest allocation pressure across configured cache pools."""
        if self._group_pools:
            usages = []
            for pool in self._group_pools.values():
                total = len(pool.blocks)
                free = sum(queue.count for queue in pool.free_queues)
                usages.append((total - free) / total if total else 0.0)
            return max(usages, default=0.0)
        total = self.num_blocks
        return (total - self.num_free_blocks) / total if total else 0.0

    def initialize(
        self,
        runtime: RuntimeConfig,
        *,
        num_blocks: int,
        group_num_blocks: dict[str, int] | None = None,
    ) -> None:
        """Initialize scheduler-visible pools from the runtime cache topology.

        ``num_blocks`` is the device-reported capacity of the primary cache
        group, or the complete capacity for a generic single cache pool.
        ``group_num_blocks`` supplies independently planned per-group sizes.
        """
        num_blocks = int(num_blocks)
        if num_blocks <= 0:
            raise RuntimeError(
                f"Worker reported invalid KV cache block count: {num_blocks}"
            )
        if runtime.kv_cache_groups:
            groups = runtime.kv_cache_groups
            if group_num_blocks is not None:
                if set(group_num_blocks) != {group.name for group in groups}:
                    raise ValueError("worker must report capacity for every cache group")
                if group_num_blocks[groups[0].name] != num_blocks:
                    raise ValueError("primary cache capacity disagrees with group report")
                groups = tuple(replace(group, num_blocks=group_num_blocks[group.name]) for group in groups)
            self.init_groups(
                groups,
                max_batch_size=runtime.max_batch_size,
                primary_num_blocks=None if group_num_blocks is not None else num_blocks,
            )
            return
        self._init_blocks(num_blocks, runtime.page_size)

    def _init_blocks(self, num_blocks: int, block_size: int) -> None:
        if self.blocks:
            if len(self.blocks) != num_blocks or self.block_size != block_size:
                raise ValueError("KV block pool is already initialized with different dimensions")
            return
        self.block_size = block_size
        self.blocks = [KVCacheBlock(block_id=i) for i in range(num_blocks)]
        for block in self.blocks:
            self.free_queue.append(block)

    def register_model(
        self,
        model_id: str,
        config: ModelConfig,
        runtime: RuntimeConfig,
        *,
        num_pages: int | None = None,
    ) -> None:
        """Register model metadata using the device-reported page capacity when supplied."""
        max_blocks_per_seq = math.ceil(runtime.max_seq_len / runtime.page_size)
        if num_pages is None:
            num_pages = runtime.total_kv_pages
            if num_pages is None:
                num_pages = runtime.max_batch_size * max_blocks_per_seq
        if num_pages <= 0:
            raise ValueError(f"KV cache page count must be positive, got {num_pages}")
        if model_id in self._pools:
            if self._pools[model_id].num_pages != num_pages:
                raise ValueError(
                    f"Model {model_id} is already registered with "
                    f"{self._pools[model_id].num_pages} KV pages, not {num_pages}"
                )
            return
        self._init_blocks(num_pages, runtime.page_size)
        kv_dtype = getattr(torch, runtime.kv_dtype)
        self._pools[model_id] = _CachePool(
            page_size=runtime.page_size,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            max_blocks_per_seq=max_blocks_per_seq,
            num_pages=num_pages,
            kv_dtype=kv_dtype,
        )

    def allocate_for_prompt(self, model_id: str, request_id: str, prompt_len: int) -> KvAllocation:
        """Allocate enough KV pages to store a prompt of ``prompt_len`` tokens."""
        pool = self._pool(model_id)
        num_pages = max(1, math.ceil(prompt_len / pool.page_size))
        blocks = self.allocate_blocks(num_pages)
        if blocks is None:
            raise RuntimeError("Insufficient KV cache blocks.")
        self.request_blocks[request_id] = blocks
        page_ids = [block.block_id for block in blocks]
        return KvAllocation(
            request_id=request_id,
            model_id=model_id,
            page_ids=page_ids,
            tokens_capacity=len(page_ids) * pool.page_size,
            tokens_used=0,
        )

    def allocate_blocks(self, num_blocks: int) -> list[KVCacheBlock] | None:
        """Allocate physical KV blocks, evicting stale prefix hashes as needed."""
        if num_blocks <= 0:
            return []
        if self.num_free_blocks < num_blocks:
            return None
        blocks: list[KVCacheBlock] = []
        for _ in range(num_blocks):
            block = self.free_queue.popleft()
            if block is None:
                for allocated in blocks:
                    self.release(allocated)
                return None
            if block.block_hash is not None:
                self.hash_to_block.pop(block.block_hash, None)
                block.block_hash = None
            block.ref_cnt = 1
            blocks.append(block)
        return blocks

    def allocate_block_ids(self, num_blocks: int) -> list[int] | None:
        """Allocate physical KV blocks and return their IDs."""
        blocks = self.allocate_blocks(num_blocks)
        if blocks is None:
            return None
        return [block.block_id for block in blocks]

    def release_blocks_by_ids(self, *block_id_groups: list[int]) -> None:
        """Release request references for one or more groups of physical block IDs."""
        for block_ids in block_id_groups:
            for block_id in block_ids:
                self.release(self.blocks[block_id])

    def release_cached_blocks(self, blocks: list[KVCacheBlock]) -> None:
        """Release cached block objects returned by ``get_computed_blocks``."""
        for block in blocks:
            self.release(block)

    def release_request(self, request_id: str) -> None:
        """Release all blocks tracked for a request."""
        blocks = self.request_blocks.pop(request_id, [])
        for block in blocks:
            self.release(block)

    def get_cached_block(self, block_hash: bytes) -> KVCacheBlock | None:
        """Return and reference a cached block for one block hash."""
        if not self.enable_prefix_cache:
            return None
        block = self.hash_to_block.get(block_hash)
        if block is None:
            return None
        if block.ref_cnt == 0:
            self.free_queue.remove(block)
        block.ref_cnt += 1
        return block

    def cache_block(self, block: KVCacheBlock, block_hash: bytes) -> None:
        """Publish a full block to the prefix cache."""
        if not self.enable_prefix_cache:
            return
        if block.block_hash is not None and block.block_hash in self.hash_to_block:
            del self.hash_to_block[block.block_hash]
        block.block_hash = block_hash
        self.hash_to_block[block_hash] = block

    def cache_block_ids(
        self,
        block_ids: list[int],
        block_hashes: list[bytes],
        start: int,
        end: int,
    ) -> None:
        """Publish a range of full blocks to the prefix cache."""
        if not self.enable_prefix_cache:
            return
        for idx in range(start, end):
            if idx >= len(block_hashes) or idx >= len(block_ids):
                break
            self.cache_block(self.blocks[block_ids[idx]], block_hashes[idx])

    def release(self, block: KVCacheBlock) -> None:
        """Release one request reference to a block."""
        if block.ref_cnt <= 0:
            return
        block.ref_cnt -= 1
        if block.ref_cnt == 0:
            self.free_queue.append(block)

    @staticmethod
    def _iter_token_block_hashes(token_ids: Sequence[int], block_size: int, *, packed=None, eagle=False):
        """EAGLE/MTP pages also depend on the token following each full page."""
        parent_hash = NONE_HASH
        width = block_size + int(eagle)
        num_full_blocks = (len(token_ids) - int(eagle)) // block_size
        for i in range(num_full_blocks):
            start = i * block_size
            if packed is None:
                parent_hash = hash_block_tokens(parent_hash, tuple(token_ids[start:start + width]))
            else:
                parent_hash = _hash_payload(parent_hash, width, packed[start:start + width])
            yield i, parent_hash

    def _iter_block_hashes(self, token_ids: list[int]):
        """Yield hashes at the generic cache pool's block granularity."""
        yield from self._iter_token_block_hashes(token_ids, self.block_size)

    def get_computed_blocks(
        self,
        token_ids: list[int],
        *,
        max_cache_hit_tokens: int | None = None,
    ) -> list[KVCacheBlock]:
        """Find the longest full-block cached prefix for the token sequence."""
        if not self.enable_prefix_cache:
            return []
        if max_cache_hit_tokens is None:
            # Keep one token uncached so the scheduler can recompute logits
            # without writing into the final shared prefix-cache block.
            max_cache_hit_tokens = max(0, len(token_ids) - 1)
        max_hit_blocks = max(0, int(max_cache_hit_tokens)) // self.block_size
        hit_blocks: list[KVCacheBlock] = []
        for _, block_hash in self._iter_block_hashes(token_ids):
            if len(hit_blocks) >= max_hit_blocks:
                break
            block = self.get_cached_block(block_hash)
            if block is None:
                break
            hit_blocks.append(block)
        return hit_blocks

    def compute_block_hashes(self, token_ids: list[int]) -> list[bytes]:
        """Compute chained hashes for all full blocks in the token sequence."""
        return [block_hash for _, block_hash in self._iter_block_hashes(token_ids)]

    def ensure_one_more_slot(self, alloc: KvAllocation) -> int:
        """Ensure a request has capacity for one more token and return its slot."""
        pool = self._pool(alloc.model_id)
        if alloc.tokens_used >= alloc.tokens_capacity:
            blocks = self.allocate_blocks(1)
            if blocks is None:
                raise RuntimeError("Insufficient KV cache blocks.")
            self.request_blocks.setdefault(alloc.request_id, []).extend(blocks)
            alloc.page_ids.extend(block.block_id for block in blocks)
            alloc.tokens_capacity = len(alloc.page_ids) * pool.page_size
        return self.slot_mapping_for_request(alloc, alloc.tokens_used)

    def slot_mapping_for_request(self, alloc: KvAllocation, token_index: int | None = None) -> int:
        """Return the physical slot index for a request token."""
        pool = self._pool(alloc.model_id)
        logical_index = alloc.tokens_used if token_index is None else token_index
        page_idx = logical_index // pool.page_size
        offset = logical_index % pool.page_size
        return alloc.page_ids[page_idx] * pool.page_size + offset

    def slot_mapping_for_batch(self, allocations: list[KvAllocation]) -> torch.Tensor:
        """Return current decode slot mappings for a batch."""
        return torch.tensor(
            [self.slot_mapping_for_request(alloc) for alloc in allocations],
            dtype=torch.int32,
        )

    def _ensure_host_pool(self, model_id: str) -> _CachePool:
        """Return the pool, allocating host-side tensors on first access.

        The host-side :class:`torch.Tensor` pool is only needed by the CPU
        executor (``write_tokens`` / ``read_context``).  NPU serving paths
        never call these methods, so the tensors are never allocated.
        """
        pool = self._pool(model_id)
        if pool.key_pages is None:
            key_pages = torch.zeros(
                pool.num_layers,
                pool.num_pages,
                pool.num_kv_heads,
                pool.page_size,
                pool.head_dim,
                dtype=pool.kv_dtype,
                device="cpu",
            )
            value_pages = torch.zeros_like(key_pages)
            pool.key_pages = key_pages
            pool.value_pages = value_pages
        return pool

    def write_tokens(
        self,
        layer_idx: int,
        alloc: KvAllocation,
        start_token_index: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write key/value rows for consecutive tokens into paged cache."""
        pool = self._ensure_host_pool(alloc.model_id)
        if keys.shape != values.shape:
            raise ValueError("keys and values must have the same shape")
        for row in range(keys.shape[0]):
            token_index = start_token_index + row
            page_idx = token_index // pool.page_size
            offset = token_index % pool.page_size
            physical_page = alloc.page_ids[page_idx]
            pool.key_pages[layer_idx, physical_page, :, offset, :] = keys[row]
            pool.value_pages[layer_idx, physical_page, :, offset, :] = values[row]
        alloc.tokens_used = max(alloc.tokens_used, start_token_index + keys.shape[0])

    def read_context(
        self,
        layer_idx: int,
        alloc: KvAllocation,
        upto_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read contiguous K/V context for one request and layer."""
        pool = self._ensure_host_pool(alloc.model_id)
        token_count = alloc.tokens_used if upto_tokens is None else upto_tokens
        keys = torch.empty(
            token_count,
            pool.num_kv_heads,
            pool.head_dim,
            dtype=pool.key_pages.dtype,
            device=pool.key_pages.device,
        )
        values = torch.empty_like(keys)
        for token_index in range(token_count):
            page_idx = token_index // pool.page_size
            offset = token_index % pool.page_size
            physical_page = alloc.page_ids[page_idx]
            keys[token_index] = pool.key_pages[layer_idx, physical_page, :, offset, :]
            values[token_index] = pool.value_pages[layer_idx, physical_page, :, offset, :]
        return keys, values

    def materialize_single_layer_cache(
        self,
        model_id: str,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return flattened K/V cache views for exactly one model layer.

        The returned tensors are zero-copy views over the selected layer of
        the paged cache, shaped ``[num_pages * num_kv_heads * page_size,
        head_dim]``. Use this API for kernels that receive one layer's cache
        at a time.
        """
        pool = self._ensure_host_pool(model_id)
        return (
            pool.key_pages[layer_idx].reshape(-1, pool.head_dim),
            pool.value_pages[layer_idx].reshape(-1, pool.head_dim),
        )

    def free(self, alloc: KvAllocation) -> None:
        """Return an allocation's pages to the model pool."""
        self.release_request(alloc.request_id)
        alloc.page_ids.clear()
        alloc.tokens_capacity = 0
        alloc.tokens_used = 0

    @property
    def has_groups(self) -> bool:
        """Return whether model-specific cache groups are configured."""
        return bool(self._group_pools)

    @property
    def group_names(self) -> tuple[str, ...]:
        """Return cache group names in stable allocation order."""
        return tuple(self._group_pools)

    @property
    def group_specs(self) -> tuple[KVCacheGroupSpec, ...]:
        """Return the immutable scheduler/runner cache geometry in group order."""
        return tuple(pool.spec for pool in self._group_pools.values())

    def init_groups(
        self,
        group_specs: tuple[KVCacheGroupSpec, ...],
        *,
        max_batch_size: int,
        primary_num_blocks: int | None = None,
    ) -> None:
        """Initialize independent physical pools for model-specific caches.

        ``primary_num_blocks`` is the device-reported capacity of the first
        group. All groups are scaled to the same number of
        ``max_blocks_per_seq`` capacity slots, keeping heterogeneous physical
        pools in lockstep with the runner's allocation. Explicit ``num_blocks``
        values must agree with the device-reported capacity.
        """
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if not group_specs:
            return
        names = [group.name for group in group_specs]
        if len(names) != len(set(names)):
            raise ValueError("KV cache group names must be unique")

        partition_counts = {group.num_partitions for group in group_specs}
        if len(partition_counts) != 1:
            raise ValueError("KV cache groups must use the same num_partitions")
        request_limits = {group.max_requests_per_partition for group in group_specs}
        if len(request_limits) != 1:
            raise ValueError("KV cache groups must use the same per-partition request limit")

        capacity_slots = None
        if primary_num_blocks is not None:
            primary_num_blocks = int(primary_num_blocks)
            primary_stride = group_specs[0].max_blocks_per_seq
            if primary_num_blocks <= 0 or primary_num_blocks % primary_stride:
                raise ValueError(
                    "primary_num_blocks must be a positive multiple of the first "
                    "KV cache group's max_blocks_per_seq"
                )
            capacity_slots = primary_num_blocks // primary_stride
        if capacity_slots is not None:
            requested_sizes = {
                group.name: capacity_slots * group.max_blocks_per_seq
                for group in group_specs
            }
            conflicting_sizes = [
                (
                    group.name,
                    group.num_blocks,
                    requested_sizes[group.name],
                )
                for group in group_specs
                if group.num_blocks is not None
                and group.num_blocks != requested_sizes[group.name]
            ]
            if conflicting_sizes:
                details = ", ".join(
                    f"{name} configured={configured}, device={device}"
                    for name, configured, device in conflicting_sizes
                )
                raise ValueError(
                    "KV cache group num_blocks conflicts with device-reported capacity: "
                    + details
                )
        else:
            requested_sizes = {
                group.name: (
                    group.num_blocks
                    if group.num_blocks is not None
                    else max_batch_size * group.max_blocks_per_seq
                )
                for group in group_specs
            }
        undersized = [
            group.name
            for group in group_specs
            if requested_sizes[group.name] < group.max_blocks_per_seq
        ]
        if undersized:
            raise ValueError(
                "KV cache groups cannot hold one maximum-length sequence: " + ", ".join(undersized)
            )
        if self._group_pools:
            existing = {
                name: (pool.spec, pool.blocks_per_partition)
                for name, pool in self._group_pools.items()
            }
            requested = {
                group.name: (group, requested_sizes[group.name])
                for group in group_specs
            }
            if existing != requested:
                raise ValueError("KV cache groups are already initialized with different specifications")
            return

        self._group_revisions = [0] * group_specs[0].num_partitions
        for group in group_specs:
            blocks_per_partition = requested_sizes[group.name]
            total_blocks = blocks_per_partition * group.num_partitions
            blocks = [KVCacheBlock(block_id=block_id) for block_id in range(total_blocks)]
            free_queues = tuple(FreeKVCacheBlockQueue() for _ in range(group.num_partitions))
            for partition, free_queue in enumerate(free_queues):
                start = partition * blocks_per_partition
                free_queue.append_n(blocks[start : start + blocks_per_partition])
            self._group_pools[group.name] = _GroupBlockPool(
                spec=group,
                blocks=blocks,
                blocks_per_partition=blocks_per_partition,
                free_queues=free_queues,
            )
        self._group_pool_items = tuple(self._group_pools.items())
        self._group_pool_names = frozenset(self._group_pools)
        self._has_checkpoint_state_groups = any(
            pool.is_checkpoint_state for pool in self._group_pools.values()
        )

    @property
    def has_checkpoint_state_groups(self) -> bool:
        """Return whether any configured cache group publishes checkpoint state."""
        return self._has_checkpoint_state_groups

    def required_group_block_counts(self, token_count: int) -> dict[str, int]:
        """Return the per-group allocation size needed for ``token_count``."""
        if token_count < 0:
            raise ValueError("token_count must not be negative")
        counts = {}
        for name, pool in self._group_pools.items():
            logical_blocks = math.ceil(token_count / pool.spec.spec.token_capacity)
            if pool.spec.sliding_window is not None:
                logical_blocks = min(logical_blocks, pool.spec.max_blocks_per_seq)
            counts[name] = logical_blocks
        return counts

    def completed_group_block_counts(self, token_count: int) -> dict[str, int]:
        """Return absolute full-page counts at a logical token boundary."""
        if token_count < 0:
            raise ValueError("token_count must not be negative")
        return {
            name: token_count // pool.spec.spec.token_capacity
            for name, pool in self._group_pools.items()
        }

    def published_group_block_counts(self, token_count: int) -> dict[str, int]:
        """Return the full-page counts eligible for prefix-cache publication."""
        if token_count < 0:
            raise ValueError("token_count must not be negative")
        counts = {}
        for name, pool in self._group_pools.items():
            if not pool.spec.prefix_cacheable:
                counts[name] = 0
                continue
            safe_tokens = token_count
            if pool.spec.is_eagle_group:
                safe_tokens = max(0, safe_tokens - 1)
            counts[name] = safe_tokens // pool.spec.spec.token_capacity
        return counts

    @property
    def group_prefix_cache_alignment(self) -> int:
        """Return the source-token boundary shared by every cache group.

        Strict zero-copy reuse requires every referenced physical page to be
        immutable. A grouped hit is therefore aligned to the least common
        multiple of each group's full-page logical token capacity.
        """
        alignment = 1
        for pool in self._group_pools.values():
            if not pool.spec.prefix_cacheable:
                continue
            alignment = math.lcm(alignment, pool.spec.spec.token_capacity)
        return alignment

    def group_prefix_cache_boundary(self, token_count: int, *, replay_tokens: int = 0) -> int:
        """Align a complete prompt's reuse limit after its required local replay."""
        alignment = self.group_prefix_cache_alignment
        return aligned_prefix_cache_boundary(token_count, alignment, replay_tokens=replay_tokens)

    @property
    def has_eagle_groups(self) -> bool:
        """Return whether grouped lookup uses shifted EAGLE/MTP page hashes."""
        return any(pool.spec.is_eagle_group for pool in self._group_pools.values())

    def compute_group_block_hashes(
        self,
        token_ids: Sequence[int],
        *,
        group_names: tuple[str, ...] | None = None,
    ) -> dict[str, list[bytes]]:
        """Compute full-page prefix hashes independently for every cache group."""
        selected = (tuple(name for name, pool in self._group_pools.items() if pool.spec.prefix_cacheable)
                    if group_names is None else group_names)
        if len(selected) != len(set(selected)) or set(selected) - set(self._group_pools):
            raise ValueError("prefix hash groups must be unique configured cache groups")
        hashes = {}
        # All groups hash the same big-endian int64 stream at their own page boundaries.
        packed = _packed_tokens(token_ids) if selected else None
        computed_by_kind: dict[tuple[bool, int], list[bytes]] = {}
        for name in selected:
            pool = self._group_pools[name]
            kind = (pool.spec.is_eagle_group, pool.spec.spec.token_capacity)
            cached = computed_by_kind.get(kind)
            if cached is not None:
                hashes[name] = list(cached)
                continue
            group_hashes = [
                block_hash
                for _, block_hash in self._iter_token_block_hashes(
                    token_ids, pool.spec.spec.token_capacity, packed=packed, eagle=pool.spec.is_eagle_group,
                )
            ]
            computed_by_kind[kind] = group_hashes
            hashes[name] = group_hashes
        return hashes

    def group_history_prefix_hit(self, block_hashes, max_tokens):
        """Find a shared full-history boundary for sparse state publication."""
        if not self.enable_prefix_cache:
            return 0
        history = [pool for pool in self._group_pools.values()
                   if pool.spec.prefix_cacheable and pool.spec.sliding_window is None]
        best = 0
        for partition in range(self.group_partition_count):
            candidate = max_tokens
            for pool in history:
                page = pool.spec.spec.token_capacity
                part_map = pool.partition_hash_to_block[partition]
                if not part_map:
                    candidate = 0
                    break
                hashes = block_hashes[pool.spec.name]
                limit = min(candidate // page, len(hashes))
                count = 0
                for idx in range(limit):
                    if hashes[idx] not in part_map:
                        break
                    count += 1
                candidate = min(candidate, count * page)
            best = max(best, candidate)
        return best // self.group_prefix_cache_alignment * self.group_prefix_cache_alignment

    def acquire_group_prefix_blocks(
        self,
        request_id: str,
        block_hashes: dict[str, list[bytes]],
        *,
        max_cache_hit_tokens: int,
        shareable_group_names: tuple[str, ...] | None = None,
        partition: int | None = None,
        preferred_partition: int | None = None,
        partitions: Sequence[int] | None = None,
        token_count: int | None = None,
        load_tokens: int | None = None,
        allocation_tokens: int | None = None,
        prefill_target: Callable[[int, int], int] | None = None,
        probe_slot_blocked_prefixes: bool = False,
        candidate_filter=None,
        placement_score=None,
    ) -> tuple[dict[str, list[int]], int, int | None]:
        if not self.enable_prefix_cache or not self._group_pools:
            return {}, 0, None
        if request_id in self._group_request_partitions:
            raise ValueError(f"Request {request_id!r} already owns grouped KV cache blocks")
        capacity_score = None
        if allocation_tokens is None and token_count is not None:
            capacity_score = lambda owner, blocks, hit: () if self.can_place_group_prefix(
                owner, blocks, hit, token_count,
            ) else None
        best_blocks, best_hit_tokens, best_partition = self.select_group_prefix_blocks(
            block_hashes, max_cache_hit_tokens=max_cache_hit_tokens,
            shareable_group_names=shareable_group_names, partition=partition,
            preferred_partition=preferred_partition, partitions=partitions,
            score=capacity_score, load_tokens=load_tokens, allocation_tokens=allocation_tokens,
            prefill_target=prefill_target, probe_slot_blocked_prefixes=probe_slot_blocked_prefixes,
            candidate_filter=candidate_filter, placement_score=placement_score,
        )
        if placement_score is not None and best_partition is not None:
            self._next_group_partition = (best_partition + 1) % self.group_partition_count
        if best_partition is None or not best_hit_tokens:
            return {}, 0, best_partition
        return self.claim_group_prefix_blocks(
            request_id, best_blocks, best_hit_tokens, best_partition, load_tokens=load_tokens,
        )

    def claim_group_prefix_blocks(self, request_id, blocks, boundary, partition, *, load_tokens=None):
        """Take ownership of a match selected in the current scheduler pass."""
        if request_id in self._group_request_partitions:
            raise ValueError(f"Request {request_id!r} already owns grouped KV cache blocks")
        self._group_request_partitions[request_id] = partition
        if self.enable_dplb:
            self._next_group_partition = (partition + 1) % self.group_partition_count
        self._group_request_tokens[request_id] = max(boundary, load_tokens or 0)
        for name, pool in self._group_pools.items():
            owned = blocks[name]
            pool.request_blocks[request_id] = list(owned)
            pool.request_partitions[request_id] = partition
            pool.request_logical_blocks[request_id] = boundary // pool.spec.spec.token_capacity
            if all(block is not None for block in owned):
                pool.request_local_ids[request_id] = [pool.local_block_id(block) for block in owned]
            else:
                pool.request_local_ids.pop(request_id, None)
            for block in owned:
                if block is None:
                    continue
                if block.ref_cnt == 0:
                    pool.free_queues[partition].remove(block)
                block.ref_cnt += 1
        return ({name: [pool.local_block_id(block) for block in blocks[name] if block is not None]
                 for name, pool in self._group_pools.items()}, boundary, partition)

    def select_group_prefix_blocks(
        self, block_hashes, *, max_cache_hit_tokens, shareable_group_names=None, partition=None,
        lookup=None, shared_checkpoint_boundaries=(), score=None, preferred_partition=None,
        equivalent_partitions=(), partitions=None, load_tokens=None,
        allocation_tokens=None, prefill_target=None, page_needs_block=None,
        probe_slot_blocked_prefixes=False, candidate_filter=None, placement_score=None,
    ):
        """Select the longest feasible grouped prefix without mutating ownership.

        Evaluate the eligible partitions and prefer the longest complete hit.
        A preferred partition breaks ties unless a score is supplied.
        Full-history groups
        match from the start. Rolling groups match only the immutable tail
        needed to resume at the candidate boundary. EAGLE/MTP page hashes
        already include the boundary token consumed by their last shifted KV
        row, so a matching page is self-validating. Partial pages are never
        shared. Sparse rolling rows are completed by ``ensure_group_blocks``
        before they are sent to a worker.

        When probing slot-blocked prefixes, report their hits to
        ``prefill_target`` so the scheduler can defer single-dispatch requests.
        ``candidate_filter`` can reject a match using additional admission
        budgets. Without an allocation target, retries pass full-history
        cursors separately from the rolling tables.

        ``placement_score(partition, hit)`` ranks even cold candidates.
        In this mode ``score`` returns None for an infeasible candidate, ()
        for a capacity-only check or (total_bytes, fresh_bytes) with tiering.
        A policy can opt into ``with_restore(partition, hit, total_bytes,
        fresh_bytes)``. Its zero-copy rank must be an optimistic bound.
        """
        if not self.enable_prefix_cache or not self._group_pools:
            return {}, 0, None
        if placement_score is not None and score is None:
            raise ValueError("placement scoring requires a prompt capacity check")
        restore_rank = getattr(placement_score, "with_restore", None)
        default_lookup = lookup is None
        if default_lookup:
            lookup = lambda pool, owner, value: pool.partition_hash_to_block[owner].get(value)
        selected_names = (
            tuple(name for name, pool in self._group_pools.items() if pool.spec.prefix_cacheable)
            if shareable_group_names is None
            else shareable_group_names
        )
        if len(selected_names) != len(set(selected_names)):
            raise ValueError("shareable cache groups must be unique")
        if not selected_names:
            raise ValueError("shareable cache groups must not be empty")
        expected_names = set(selected_names)
        unknown = expected_names - set(self._group_pools)
        if unknown:
            raise ValueError(
                "unknown shareable cache groups: " + ", ".join(sorted(unknown))
            )
        if set(block_hashes) != expected_names:
            missing = sorted(expected_names - set(block_hashes))
            extra = sorted(set(block_hashes) - expected_names)
            details = []
            if missing:
                details.append("missing=" + ",".join(missing))
            if extra:
                details.append("extra=" + ",".join(extra))
            raise ValueError("Grouped prefix hashes do not match cache groups (" + "; ".join(details) + ")")

        alignment = self.group_prefix_cache_alignment
        max_hit_tokens = max(0, int(max_cache_hit_tokens))
        # EAGLE hashes include one boundary token in the page being matched.
        # Do not also reserve or require another whole page here: publication
        # and hash availability already prove that the shifted page is safe.
        max_candidate = max_hit_tokens
        max_candidate -= max_candidate % alignment
        if max_candidate == 0 and placement_score is None:
            return {}, 0, None

        best_partition: int | None = None
        best_hit_tokens = 0
        best_blocks: dict[str, list[KVCacheBlock | None]] = {}
        best_score = ()
        equivalent_match = None
        candidate_partitions = range(self.group_partition_count) if partitions is None else partitions
        if partition is not None and not 0 <= partition < self.group_partition_count:
            raise ValueError(f"Invalid cache partition {partition}")
        if partition is not None:
            candidate_partitions = (partition,) if partition in candidate_partitions else ()
        elif self._balances_group_load and preferred_partition is None:
            candidate_partitions = self._rank_group_partitions(list(candidate_partitions), load_tokens or max_hit_tokens)
        elif preferred_partition in candidate_partitions:
            candidate_partitions = (preferred_partition, *(owner for owner in candidate_partitions
                                                           if owner != preferred_partition))
        request_limit = next(iter(self._group_pools.values())).spec.max_requests_per_partition
        def eligible(owner, tables, boundary, slots_full):
            target = prefill_target(owner, boundary) if prefill_target is not None else allocation_tokens
            if slots_full or (prefill_target is not None and not target):
                return False
            if fixed_target:
                if not self._fixed_target_history_fits(
                    history_reusable, candidate_partition, boundary, target,
                ):
                    return False
                return self._prefix_fits_allocation(
                    {name: values for name, values in tables.items()
                     if self._group_pools[name].spec.sliding_window is not None},
                    boundary, owner, target, page_needs_block, prefill=False,
                )
            return target is None or self._prefix_fits_allocation(
                tables, boundary, owner, target, page_needs_block, prefill=prefill_target is not None,
            )

        def history_tables(blocks_by_group, boundary):
            return {
                name: blocks[:boundary // self._group_pools[name].spec.spec.token_capacity]
                for name, blocks in blocks_by_group.items()
            }

        check_capacity = (allocation_tokens is not None or prefill_target is not None
                          or candidate_filter is not None)
        fixed_target = (allocation_tokens is not None and prefill_target is None
                        and max_candidate <= allocation_tokens)
        defer_history = candidate_filter is not None and allocation_tokens is None and prefill_target is None
        for candidate_partition in candidate_partitions:
            slots_full = (
                request_limit is not None
                and sum(owner == candidate_partition for owner in self._group_request_partitions.values()) >= request_limit
            )
            if slots_full and not probe_slot_blocked_prefixes:
                continue
            equivalent = not check_capacity and candidate_partition in equivalent_partitions
            if equivalent and equivalent_match is not None:
                candidate, candidate_blocks = equivalent_match
            else:
                candidate = max_candidate
                history_blocks = {}
                for name in selected_names:
                    pool = self._group_pools[name]
                    if pool.spec.sliding_window is not None:
                        continue
                    token_capacity = pool.spec.spec.token_capacity
                    hashes = block_hashes[name]
                    max_blocks = min(
                        candidate // token_capacity,
                        pool.spec.max_blocks_per_seq,
                        len(hashes),
                    )
                    history = history_blocks[name] = []
                    if max_blocks > 0:
                        if default_lookup:
                            part_map = pool.partition_hash_to_block[candidate_partition]
                            if part_map:
                                hget = part_map.get
                                append = history.append
                                for idx in range(max_blocks):
                                    block = hget(hashes[idx])
                                    if block is None:
                                        break
                                    append(block)
                        else:
                            append = history.append
                            for idx in range(max_blocks):
                                block = lookup(pool, candidate_partition, hashes[idx])
                                if block is None:
                                    break
                                append(block)
                    candidate = min(candidate, len(history) * token_capacity)

                candidate -= candidate % alignment
                history_prefixes = None
                minimum_boundary = 1
                if fixed_target:
                    history_reusable = self._history_reusable_counts(
                        history_blocks, candidate_partition, page_needs_block,
                    )
                    minimum = self._minimum_history_boundary(
                        history_reusable, candidate_partition, candidate, allocation_tokens,
                    )
                    if minimum is None:
                        continue
                    minimum_boundary = max(minimum_boundary, minimum)
                candidate_blocks: dict[str, list[KVCacheBlock | None]] = {}
                if any(self._group_pools[name].spec.is_checkpoint_state for name in selected_names):
                    # State is materialized at sparse publication boundaries, not at
                    # every computed token. Validate only resident joint candidates.
                    keys = () if equivalent or self._group_checkpoints is None else self._group_checkpoints.checkpoints
                    boundaries = {key[1] for key in keys
                                  if key[0] == candidate_partition and minimum_boundary <= key[1] <= candidate}
                    boundaries.update(boundary for boundary in shared_checkpoint_boundaries
                                      if minimum_boundary <= boundary <= candidate)
                    candidates = sorted(boundaries, reverse=True)
                else:
                    candidates = range(candidate, minimum_boundary - 1, -alignment)
                candidate = 0
                for boundary in candidates:
                    candidate = boundary
                    candidate_blocks = {}
                    valid = True
                    for name, pool in self._group_pools.items():
                        if name not in expected_names:
                            candidate_blocks[name] = []
                            continue
                        if fixed_target and pool.spec.sliding_window is None:
                            continue
                        token_capacity = pool.spec.spec.token_capacity
                        end_block = candidate // token_capacity
                        if end_block > len(block_hashes[name]):
                            valid = False
                            break

                        if pool.spec.sliding_window is None:
                            if history_prefixes is None:
                                candidate_blocks[name] = history_blocks[name][:end_block]
                            continue
                        table_size = min(end_block, pool.spec.max_blocks_per_seq)
                        selected: list[KVCacheBlock | None] = [None] * table_size
                        tail_blocks = min(end_block, pool.spec.sliding_window // token_capacity)

                        hashes = block_hashes[name]
                        if default_lookup:
                            hget = pool.partition_hash_to_block[candidate_partition].get
                            for block_index in range(end_block - tail_blocks, end_block):
                                block = hget(hashes[block_index])
                                if block is None:
                                    valid = False
                                    break
                                selected[block_index % table_size] = block
                        else:
                            for block_index in range(end_block - tail_blocks, end_block):
                                block = lookup(pool, candidate_partition, hashes[block_index])
                                if block is None:
                                    valid = False
                                    break
                                selected[block_index % table_size] = block
                        if not valid:
                            break
                        candidate_blocks[name] = selected

                    if valid and (not check_capacity or eligible(
                        candidate_partition, candidate_blocks, candidate, slots_full,
                    )):
                        if fixed_target:
                            candidate_blocks.update(history_tables(history_blocks, candidate))
                        if candidate_filter is None or candidate_filter(
                            candidate_partition, candidate_blocks, candidate, history_prefixes,
                        ):
                            if history_prefixes is not None:
                                candidate_blocks.update(history_tables(history_blocks, candidate))
                            break
                        if defer_history and history_prefixes is None:
                            history_prefixes = {
                                name: _PrefixHistory(blocks) for name, blocks in history_blocks.items()
                            }
                    candidate = 0
                    if valid and slots_full:
                        break
                if equivalent:
                    equivalent_match = candidate, candidate_blocks

            if placement_score is not None:
                # Include cold alternatives, subject to the same prompt-capacity check.
                rank = placement_score(candidate_partition, candidate)
                if best_partition is not None and rank >= best_score:
                    continue
                if not candidate:
                    candidate_blocks = {}
                cost = score(candidate_partition, candidate_blocks, candidate)
                if cost is None:
                    continue
                if cost and cost[0] and restore_rank is not None:
                    rank = restore_rank(candidate_partition, candidate, *cost)
                    if best_partition is not None and rank >= best_score:
                        continue
            else:
                if not candidate or candidate < best_hit_tokens:
                    continue
                rank = score(candidate_partition, candidate_blocks, candidate) if score is not None else ()
                if rank is None or (candidate == best_hit_tokens and rank >= best_score):
                    continue
            best_partition = candidate_partition
            best_hit_tokens = candidate
            best_blocks = candidate_blocks
            best_score = rank

        if best_partition is None:
            return {}, 0, None

        return best_blocks, best_hit_tokens, best_partition

    def group_cache_valid_from_after_prefill(
        self,
        num_computed_tokens: int,
        num_prefill_tokens: int,
        valid_from: dict[str, int],
    ) -> dict[str, int]:
        """Track the contiguous valid suffix after a confirmed MTP prefill."""
        updated = dict(valid_from)
        for name, pool in self._group_pools.items():
            tail_tokens = pool.spec.prefill_tail_tokens
            if tail_tokens is not None and num_prefill_tokens >= tail_tokens:
                # A full tail replaces the window without computing the prior
                # chunk's pending row. Shorter chunks complete that row and
                # extend the existing valid suffix instead.
                updated[name] = max(
                    updated.get(name, 0),
                    num_computed_tokens - tail_tokens,
                )
        return updated

    def cache_group_blocks(
        self,
        request_id: str,
        block_hashes: dict[str, list[bytes]],
        num_computed_tokens: int,
        already_cached: dict[str, int],
        *,
        valid_from: dict[str, int] | None = None,
        checkpoint_boundary: int | None = None,
    ) -> dict[str, int]:
        """Publish newly completed grouped pages and return cached counts."""
        if not self.enable_prefix_cache:
            return dict(already_cached)
        partition = self._group_request_partitions.get(request_id)
        if partition is None:
            return dict(already_cached)

        cached_counts = dict(already_cached)
        for name, pool in self._group_pools.items():
            hashes = block_hashes.get(name, ())
            owned = pool.request_blocks.get(request_id, ())
            safe_computed_tokens = int(num_computed_tokens)
            if pool.spec.is_eagle_group:
                # MTP KV row p consumes token p + 1. The newest main-model row
                # is therefore pending until another prompt/generated token is
                # known, so a page ending at that row is not immutable yet.
                safe_computed_tokens = max(0, safe_computed_tokens - 1)
            completed = min(
                safe_computed_tokens // pool.spec.spec.token_capacity,
                len(hashes),
            )
            if pool.spec.is_checkpoint_state:
                if checkpoint_boundary is None:
                    continue
                completed = min(completed, checkpoint_boundary // pool.spec.spec.token_capacity)
            start = min(cached_counts.get(name, 0), completed)
            if pool.spec.is_checkpoint_state:
                start = max(start, max(0, checkpoint_boundary - pool.spec.sliding_window)
                            // pool.spec.spec.token_capacity)
            if valid_from is not None:
                token_capacity = pool.spec.spec.token_capacity
                start = max(start, (valid_from.get(name, 0) + token_capacity - 1) // token_capacity)
            if pool.spec.sliding_window is not None:
                allocated = pool.request_logical_blocks.get(request_id, 0)
                start = max(start, allocated - len(owned))
            for index in range(start, completed):
                slot = index if pool.spec.sliding_window is None else index % len(owned)
                block = owned[slot]
                if block is None:
                    raise RuntimeError(
                        f"KV cache group {name!r} has an unallocated table slot"
                    )
                self._cache_group_block(pool, partition, block, hashes[index])
            cached_counts[name] = completed
        # Decode without newly publishable prompt pages must not replace the
        # prompt's replay checkpoint with a later, non-reusable boundary.
        if cached_counts != already_cached:
            self._protect_group_checkpoint(request_id, block_hashes, num_computed_tokens, partition,
                                           valid_from, checkpoint_boundary)
        return cached_counts

    def retain_group_prefill_history(
        self, request_id: str, token_count: int,
    ) -> tuple[dict[str, dict[int, int]], GroupBlockSnapshot | None]:
        """Retain entry state before an entire Prefill chunk rebinds its ring."""
        if token_count <= 0:
            return {}, None
        read_blocks = {}
        pin_blocks = {name: [] for name in self._group_pools}
        for name, pool in self._group_pools.items():
            if not pool.spec.preserve_prefill_history:
                continue
            page = pool.spec.spec.token_capacity
            owned = pool.request_blocks.get(request_id, ())
            pages = {}
            for logical in range(max(0, token_count - pool.spec.sliding_window) // page,
                                 (token_count + page - 1) // page):
                slot = logical % pool.spec.max_blocks_per_seq
                block = owned[slot] if slot < len(owned) else None
                if block is None:
                    raise RuntimeError(f"Missing Prefill history for {name}:{logical}")
                pages[logical] = pool.local_block_id(block)
            read_blocks[name] = pages
            pin_blocks[name] = list(dict.fromkeys(pages.values()))
        if not read_blocks:
            return {}, None
        partition = self._group_request_partitions[request_id]
        return read_blocks, self.retain_group_block_snapshot(pin_blocks, partition)

    def retain_group_block_snapshot(
        self,
        block_ids_by_group: dict[str, Sequence[int]],
        partition: int,
        *,
        token_count: int | None = None,
        record_span: bool = True,
    ) -> GroupBlockSnapshot:
        """Pin one scheduled grouped block-table snapshot until its step settles.

        Async scheduling may advance a rolling request table before an older
        device step returns. The scheduled table must remain physically valid
        until that step is confirmed or discarded, matching vLLM's in-flight
        block lifetime fence.
        """
        if record_span:
            with profile_span("cache.snapshot.retain", cat="cache"):
                return self._retain_group_block_snapshot_impl(
                    block_ids_by_group, partition, token_count=token_count,
                )
        return self._retain_group_block_snapshot_impl(
            block_ids_by_group, partition, token_count=token_count,
        )

    def _retain_group_block_snapshot_impl(
        self,
        block_ids_by_group: dict[str, Sequence[int]],
        partition: int,
        *,
        token_count: int | None = None,
    ) -> GroupBlockSnapshot:
        if block_ids_by_group and (
            len(block_ids_by_group) != len(self._group_pool_names)
            or block_ids_by_group.keys() != self._group_pool_names
        ):
            raise ValueError("Grouped block snapshot does not match configured cache groups")

        groups = []
        for name, block_ids in block_ids_by_group.items():
            pool = self._group_pools[name]
            if not 0 <= partition < len(pool.free_queues):
                raise ValueError(f"Invalid cache partition {partition}")
            if len(block_ids) > 1 and len(block_ids) != len(set(block_ids)):
                raise ValueError(f"Cache group {name!r} snapshot contains duplicate block IDs")
            bpp = pool.blocks_per_partition
            base = partition * bpp
            pool_blocks = pool.blocks
            blocks = []
            for block_id in block_ids:
                if not 0 <= block_id < bpp:
                    raise ValueError(
                        f"Invalid local block ID {block_id} for cache group {pool.spec.name!r}"
                    )
                block = pool_blocks[base + block_id]
                if block.ref_cnt <= 0:
                    raise RuntimeError(
                        f"Cannot retain unowned grouped KV block {name}:{block_id}"
                    )
                blocks.append(block)
            end = (self._logical_group_blocks(pool, token_count)
                   if token_count is not None and pool.spec.sliding_window is not None else None)
            groups.append((pool, partition, tuple(blocks), end))

        # Resolve and validate everything before acquiring any references.
        snapshot = GroupBlockSnapshot(self, tuple(groups))
        for _, _, blocks, _ in snapshot._groups:
            for block in blocks:
                block.ref_cnt += 1
        return snapshot

    def retain_request_group_block_snapshot(
        self,
        request_id: str,
        block_ids_by_group: dict[str, Sequence[int]],
        partition: int,
        *,
        token_count: int | None = None,
        record_span: bool = True,
    ) -> GroupBlockSnapshot:
        """Pin a live request's current grouped block tables in O(sliding_blocks + 1).

        Sliding-window pools (which rotate/COW per step) are pinned per block as
        usual. Full-history pools (which only release on request free/abort/preempt)
        are fenced via a per-ownership pin token that defers block release until
        all in-flight snapshots settle.
        """
        if record_span:
            with profile_span("cache.snapshot.retain", cat="cache"):
                return self._retain_request_group_block_snapshot_impl(
                    request_id, block_ids_by_group, partition, token_count=token_count,
                )
        return self._retain_request_group_block_snapshot_impl(
            request_id, block_ids_by_group, partition, token_count=token_count,
        )

    def _retain_request_group_block_snapshot_impl(
        self,
        request_id: str,
        block_ids_by_group: dict[str, Sequence[int]],
        partition: int,
        *,
        token_count: int | None = None,
    ) -> GroupBlockSnapshot:
        if (
            self._group_request_partitions.get(request_id) != partition
            or len(block_ids_by_group) != len(self._group_pools)
        ):
            return self._retain_group_block_snapshot_impl(
                block_ids_by_group, partition, token_count=token_count,
            )

        sliding_groups = []
        non_sliding_counts: dict[str, int] = {}
        for name, pool in self._group_pool_items:
            block_ids = block_ids_by_group.get(name)
            owned = pool.request_blocks.get(request_id)
            if block_ids is None or owned is None or len(owned) != len(block_ids):
                return self._retain_group_block_snapshot_impl(
                    block_ids_by_group, partition, token_count=token_count,
                )
            if pool.is_sliding:
                blocks_tuple = tuple(owned)
                if block_ids is pool.request_local_ids.get(request_id):
                    for block in blocks_tuple:
                        if block is None or block.ref_cnt <= 0:
                            return self._retain_group_block_snapshot_impl(
                                block_ids_by_group, partition, token_count=token_count,
                            )
                else:
                    base = partition * pool.blocks_per_partition
                    for block, bid in zip(blocks_tuple, block_ids):
                        if block is None or block.ref_cnt <= 0 or block.block_id != base + bid:
                            return self._retain_group_block_snapshot_impl(
                                block_ids_by_group, partition, token_count=token_count,
                            )
                if token_count is not None:
                    cap = pool.token_capacity
                    end = (token_count + cap - 1) // cap if token_count > 0 else 0
                else:
                    end = None
                sliding_groups.append((pool, partition, blocks_tuple, end))
            else:
                expected_ids = pool.request_local_ids.get(request_id)
                if expected_ids is None or (
                    block_ids is not expected_ids
                    and (
                        block_ids != expected_ids
                        if type(block_ids) is list
                        else list(block_ids) != expected_ids
                    )
                ):
                    return self._retain_group_block_snapshot_impl(
                        block_ids_by_group, partition, token_count=token_count,
                    )
                non_sliding_counts[name] = len(block_ids)

        token: _RequestPinToken | None = None
        if non_sliding_counts:
            token = self._request_pin_tokens.get(request_id)
            if token is None:
                token = _RequestPinToken()
                self._request_pin_tokens[request_id] = token

        for _, _, blocks_tuple, _ in sliding_groups:
            for block in blocks_tuple:
                block.ref_cnt += 1
        snapshot = GroupBlockSnapshot(self, tuple(sliding_groups), _request_pin=token)
        if token is not None:
            token.live_snapshots[id(snapshot)] = non_sliding_counts
        return snapshot

    def release_group_block_snapshot(
        self,
        snapshot: GroupBlockSnapshot,
        *,
        record_span: bool = True,
    ) -> None:
        """Release pins acquired by :meth:`retain_group_block_snapshot`."""
        if record_span:
            with profile_span("cache.snapshot.release", cat="cache"):
                self._release_group_block_snapshot_impl(snapshot)
        else:
            self._release_group_block_snapshot_impl(snapshot)

    def _release_group_block_snapshot_impl(self, snapshot: GroupBlockSnapshot) -> None:
        if snapshot._owner is not self:
            raise RuntimeError("Grouped KV snapshot belongs to another manager or was already released")
        for pool, partition, blocks, end in snapshot._groups:
            if end is None:
                self._release_group_blocks(pool, partition, reversed(blocks))
            else:
                self._release_group_blocks_ring_tail(pool, partition, blocks, end)
        pin = snapshot._request_pin
        if pin is not None:
            snapshot._request_pin = None
            pin.live_snapshots.pop(id(snapshot), None)
            if pin.deferred_groups is not None:
                if not pin.live_snapshots:
                    deferred = pin.deferred_groups
                    pin.deferred_groups = None
                    for pool, partition, blocks in deferred.values():
                        self._release_group_blocks(pool, partition, reversed(blocks))
                else:
                    # Shrink any deferred prefix whose tail is no longer covered by a live snapshot.
                    for name in list(pin.deferred_groups):
                        pool, partition, blocks = pin.deferred_groups[name]
                        new_pinned = max(
                            (counts.get(name, 0) for counts in pin.live_snapshots.values()),
                            default=0,
                        )
                        if new_pinned < len(blocks):
                            self._release_group_blocks(pool, partition, reversed(blocks[new_pinned:]))
                            if new_pinned == 0:
                                del pin.deferred_groups[name]
                            else:
                                pin.deferred_groups[name] = (pool, partition, blocks[:new_pinned])
                    if not pin.deferred_groups:
                        pin.deferred_groups = None
        # A retired handle must not keep the manager or its pages alive.
        snapshot._groups = ()
        snapshot._owner = None
        self._maintain_group_checkpoints()

    @staticmethod
    def _group_tail(blocks: Sequence, end: int | None = None):
        """Iterate a logical vector/ring tail first, without sorting physical IDs."""
        if end is None:
            return reversed(blocks)
        size = len(blocks)
        return (blocks[index % size] for index in range(end - 1, end - size - 1, -1))

    def _release_group_blocks_ring_tail(self, pool, partition, blocks: Sequence[KVCacheBlock | None], end: int):
        """Release a sliding ring snapshot in tail order without generator overhead."""
        size = len(blocks)
        if size == 0:
            return
        released = None
        orphaned = None
        checkpoints = self._group_checkpoints
        is_sliding = pool.spec.sliding_window is not None
        gname = pool.spec.name
        for offset in range(1, size + 1):
            block = blocks[(end - offset) % size]
            if block is None:
                continue
            rc = block.ref_cnt
            if rc <= 0:
                raise RuntimeError(f"Grouped KV block {block.block_id} has invalid ref_cnt={rc}")
            rc -= 1
            block.ref_cnt = rc
            if rc == 0:
                if checkpoints is not None and is_sliding and (gname, block.block_id) not in checkpoints.pages:
                    if orphaned is None:
                        orphaned = [block]
                    else:
                        orphaned.append(block)
                else:
                    if released is None:
                        released = [block]
                    else:
                        released.append(block)
        if released is not None or orphaned is not None:
            queue = pool.free_queues[partition]
            if released is not None:
                queue.append_n(released)
            if orphaned is not None:
                queue.append_n(orphaned, front=True)
            self._group_revisions[partition] += 1

    def _release_group_blocks(self, pool, partition, blocks: Iterable[KVCacheBlock | None]):
        """Return references in supplied tail order; pins remain allocator fences."""
        released = None
        orphaned = None
        checkpoints = self._group_checkpoints
        is_sliding = pool.spec.sliding_window is not None
        for block in blocks:
            if block is None:
                continue
            rc = block.ref_cnt
            if rc <= 0:
                raise RuntimeError(f"Grouped KV block {block.block_id} has invalid ref_cnt={rc}")
            rc -= 1
            block.ref_cnt = rc
            if rc == 0:
                if checkpoints is not None and is_sliding and (pool.spec.name, block.block_id) not in checkpoints.pages:
                    if orphaned is None:
                        orphaned = [block]
                    else:
                        orphaned.append(block)
                else:
                    if released is None:
                        released = [block]
                    else:
                        released.append(block)
        if released is not None or orphaned is not None:
            queue = pool.free_queues[partition]
            if released is not None:
                queue.append_n(released)
            if orphaned is not None:
                queue.append_n(orphaned, front=True)
            self._group_revisions[partition] += 1

    def _maintain_group_checkpoints(self):
        """Batch joint invalidation and relink only known, currently free orphans."""
        checkpoints = self._group_checkpoints
        if checkpoints is None or not (checkpoints.history_changed or checkpoints.orphans):
            return
        checkpoints.prune(self._group_pools)
        batches = {}
        for name, block_id in checkpoints.orphans:
            pool = self._group_pools[name]
            block = pool.blocks[block_id]
            if block.ref_cnt == 0 and (name, block_id) not in checkpoints.pages:
                partition = block_id // pool.blocks_per_partition
                batches.setdefault(pool.free_queues[partition], []).append(block)
        checkpoints.orphans.clear()
        for queue, blocks in batches.items():
            queue.move_to_front(blocks)

    def cache_group_blocks_from_snapshot(
        self,
        block_hashes: dict[str, list[bytes]],
        num_computed_tokens: int,
        already_cached: dict[str, int],
        block_ids_by_group: dict[str, list[int]],
        partition: int,
        *,
        request_id: str,
        valid_from: dict[str, int] | None = None,
        checkpoint_boundary: int | None = None,
        allocated_tokens: int | None = None,
    ) -> dict[str, int]:
        """Publish confirmed pages using the exact table used by one step.

        Unlike ``cache_group_blocks``, this method never consults the request's
        latest rolling table. That table may already describe a newer in-flight
        chunk when async scheduling depth is greater than one.
        """
        if not self.enable_prefix_cache:
            return dict(already_cached)
        if block_hashes and not (block_hashes.keys() <= self._group_pool_names):
            raise ValueError("Grouped prefix hashes contain an unknown cache group")
        if block_ids_by_group.keys() != self._group_pool_names:
            raise ValueError("Grouped block snapshot does not match configured cache groups")
        if not block_hashes:
            return already_cached

        cached_counts: dict[str, int] | None = None
        num_computed = int(num_computed_tokens)
        for name, pool in self._group_pool_items:
            hashes = block_hashes.get(name)
            if not hashes:
                continue
            safe_computed_tokens = num_computed
            if pool.is_eagle_group:
                safe_computed_tokens = max(0, safe_computed_tokens - 1)
            completed = min(
                safe_computed_tokens // pool.token_capacity,
                len(hashes),
            )
            if pool.is_checkpoint_state:
                if checkpoint_boundary is None:
                    continue
                completed = min(completed, checkpoint_boundary // pool.token_capacity)
            prev_cached = already_cached.get(name, 0)
            if completed == prev_cached:
                continue
            block_ids = block_ids_by_group[name]
            start = min(prev_cached, completed)
            if pool.spec.is_checkpoint_state:
                start = max(start, max(0, checkpoint_boundary - pool.spec.sliding_window)
                            // pool.spec.spec.token_capacity)
            if valid_from is not None:
                token_capacity = pool.spec.spec.token_capacity
                start = max(start, (valid_from.get(name, 0) + token_capacity - 1) // token_capacity)
            if pool.spec.sliding_window is not None:
                if completed and not block_ids:
                    raise RuntimeError(f"Cache group {name!r} has an empty scheduled table")
                # A rolling snapshot may already have wrapped for a partial or
                # speculative tail block beyond ``completed``.
                capacity = pool.spec.spec.token_capacity
                snapshot_tokens = (
                    int(num_computed_tokens)
                    if allocated_tokens is None
                    else max(int(num_computed_tokens), int(allocated_tokens))
                )
                allocated = (snapshot_tokens + capacity - 1) // capacity
                start = max(start, allocated - len(block_ids))

            for index in range(start, completed):
                slot = index if pool.spec.sliding_window is None else index % len(block_ids)
                if slot >= len(block_ids):
                    raise RuntimeError(
                        f"Cache group {name!r} scheduled table cannot address logical block {index}"
                    )
                block = pool.block_from_local_id(partition, block_ids[slot])
                self._cache_group_block(pool, partition, block, hashes[index])
            if cached_counts is None:
                cached_counts = dict(already_cached)
            cached_counts[name] = completed
        if cached_counts is None:
            return already_cached
        if cached_counts != already_cached:
            self._protect_group_checkpoint(request_id, block_hashes, num_computed_tokens, partition,
                                           valid_from, checkpoint_boundary)
        return cached_counts

    def _protect_group_checkpoint(self, request_id, hashes, tokens, partition, valid_from, boundary):
        if boundary is None:
            # Publishers without a local replay target (e.g. an external fill)
            # retain the allocator's latest checkpoint for future requests.
            boundary = self.group_prefix_cache_boundary(tokens)
            if not boundary:
                boundary = tokens // self.group_prefix_cache_alignment * self.group_prefix_cache_alignment
        if not 0 < boundary <= tokens:
            return
        if self._group_checkpoints is None:
            if not any(pool.spec.prefix_cacheable and pool.spec.sliding_window is not None
                       for pool in self._group_pools.values()):
                return
            self._group_checkpoints = GroupPrefixCheckpoints()
        owner = request_id if request_id in self._group_request_partitions else None
        self._maintain_group_checkpoints()
        count = len(self._group_checkpoints.checkpoints)
        self._group_checkpoints.publish(owner, self._group_pools, hashes, tokens, partition,
                                        boundary, valid_from)
        if len(self._group_checkpoints.checkpoints) != count:
            self._group_revisions[partition] += 1
        if self.tiering is not None:
            self.tiering.publish_checkpoint(hashes, tokens, partition, boundary)

    def _cache_group_block(
        self,
        pool: _GroupBlockPool,
        partition: int,
        block: KVCacheBlock,
        block_hash: bytes,
    ) -> None:
        """Publish one immutable full page without replacing a live duplicate."""
        key = (partition, block_hash)
        existing = pool.hash_to_block.get(key)
        if existing is block:
            return
        self._invalidate_group_block(pool, partition, block)
        if existing is not None:
            return
        block.block_hash = block_hash
        pool.hash_to_block[key] = block
        pool.partition_hash_to_block[partition][block_hash] = block
        self._group_revisions[partition] += 1
        if self.tiering is not None:
            self.tiering.capture(pool.spec.name, partition, block)

    def pin_cached_group_blocks(self, members, partition, *, token_count=None):
        """Retain exact immutable cache pages, including currently evictable pages."""
        groups = []
        for name, blocks in members.items():
            pool = self._group_pools[name]
            if token_count is not None and pool.spec.sliding_window is not None:
                end = self._logical_group_blocks(pool, token_count)
                blocks = reversed(tuple(self._group_tail(blocks, end)))
            blocks = tuple({block.block_id: block for block in blocks if block is not None}.values())
            part_map = pool.partition_hash_to_block[partition]
            if any(part_map.get(block.block_hash) is not block for block in blocks):
                raise RuntimeError("cached snapshot content changed before pin")
            groups.append((pool, partition, blocks, None))
        for pool, partition, blocks, _ in groups:
            for block in blocks:
                if block.ref_cnt == 0:
                    pool.free_queues[partition].remove(block)
                block.ref_cnt += 1
        return GroupBlockSnapshot(self, tuple(groups))

    def reserve_group_restore_pages(self, keys, partition, *, headroom=1):
        """Reserve externally restored pages through the normal grouped allocator."""
        counts = {}
        for name, _ in keys:
            counts[name] = counts.get(name, 0) + 1
        if any(self._group_pools[name].num_free_blocks_in(partition) < amount + headroom
               for name, amount in counts.items()):
            raise KVCacheCapacityError("not enough cache pages for restore and suffix headroom")
        members, pages = {}, {}
        try:
            for name, value in keys:
                pool = self._group_pools[name]
                block = self._take_group_block(pool, partition)
                members.setdefault(name, []).append(block)
                pages[name, value] = block
        except BaseException:
            self.release_group_block_snapshot(GroupBlockSnapshot(
                self, tuple((self._group_pools[name], partition, tuple(blocks), None)
                            for name, blocks in members.items())))
            raise
        finally:
            self._maintain_group_checkpoints()
        pin = GroupBlockSnapshot(self, tuple((self._group_pools[name], partition, tuple(blocks), None)
                                             for name, blocks in members.items()))
        return pages, pin

    @property
    def group_partition_count(self) -> int:
        """Return the number of independent grouped-cache namespaces."""
        if not self._group_pools:
            return 1
        return next(iter(self._group_pools.values())).spec.num_partitions

    def group_request_partition(self, request_id: str) -> int | None:
        """Return the stable cache partition assigned to a request."""
        return self._group_request_partitions.get(request_id)

    def group_admission_state(self, partition):
        return (self._group_revisions[partition],
                *(pool.num_free_blocks_in(partition) for pool in self._group_pools.values()))

    def _invalidate_group_block(
        self,
        pool: _GroupBlockPool,
        partition: int,
        block: KVCacheBlock,
    ) -> None:
        """Remove one block's old contents from its partition hash index."""
        if self._group_checkpoints is not None:
            self._group_checkpoints.discard_page(pool, block)
        if block.block_hash is None:
            return
        key = (partition, block.block_hash)
        if pool.hash_to_block.get(key) is block:
            del pool.hash_to_block[key]
            pool.partition_hash_to_block[partition].pop(block.block_hash, None)
            self._group_revisions[partition] += 1
        block.block_hash = None

    def _take_group_block(
        self,
        pool: _GroupBlockPool,
        partition: int,
    ) -> KVCacheBlock:
        """Take and initialize one evictable block from a group partition."""
        queue = pool.free_queues[partition]
        block = queue.head
        if block is None:
            raise RuntimeError(
                f"KV cache group {pool.spec.name!r} free queue became inconsistent"
            )
        if block.ref_cnt != 0:
            raise RuntimeError(
                f"Free grouped KV block {block.block_id} has ref_cnt={block.ref_cnt}"
            )
        queue.remove(block)
        self._invalidate_group_block(pool, partition, block)
        block.ref_cnt = 1
        return block

    @staticmethod
    def _logical_group_blocks(pool: _GroupBlockPool, token_count: int) -> int:
        if token_count <= 0:
            return 0
        cap = pool.token_capacity
        return (token_count + cap - 1) // cap

    def _additional_group_blocks(
        self,
        pool: _GroupBlockPool,
        request_id: str,
        token_count: int,
    ) -> int:
        """Count new pages, including detach-on-write rolling destinations."""
        target = self._logical_group_blocks(pool, token_count)
        owned = pool.request_blocks.get(request_id, ())
        previous = pool.request_logical_blocks.get(request_id, 0)
        return self._group_growth(pool, target, owned, previous)

    @staticmethod
    def _group_growth(pool, target, owned, previous, *, pinned=False, is_shared=None):
        if not pool.is_sliding:
            if target > pool.max_blocks_per_seq:
                return pool.blocks_per_partition + 1
            return max(0, target - len(owned))

        ring = pool.max_blocks_per_seq
        table_size = target if target < ring else ring
        owned_len = len(owned)
        missing = table_size - owned_len if table_size > owned_len else 0
        if owned_len:
            missing += owned[:table_size].count(None) if table_size < owned_len else owned.count(None)
        if not owned or not pool.prefix_cacheable:
            return missing
        # A complete ring traversal already covers every possible COW slot.
        shared_slots = 0
        for logical_block in range(previous, min(target, previous + ring)):
            slot = logical_block % ring
            if slot >= owned_len:
                continue
            block = owned[slot]
            if block is not None and (pinned or (block.ref_cnt > 1 if is_shared is None else is_shared(block))):
                shared_slots += 1
        return missing + shared_slots

    def group_prefix_history_demand(self, history, boundary, measure):
        """Report full-history page demand and restore cost at this boundary."""
        demand = {}
        load_bytes = offloaded = 0
        for name, prefix in history.items():
            length = boundary // self._group_pools[name].spec.spec.token_capacity
            required, size, count = prefix.demand(length, measure)
            demand[name] = length, required
            load_bytes += size
            offloaded += count
        return demand, load_bytes, bool(offloaded)

    def can_place_group_prefix(self, partition, blocks, boundary, token_count, fresh=None, *, headroom=None,
                               history_demand=None):
        """Check a prefix plus its first write in every pool without taking references."""
        limit = next(iter(self._group_pools.values())).spec.max_requests_per_partition
        if limit is not None and sum(p == partition for p in self._group_request_partitions.values()) >= limit:
            return False
        for name, pool in self._group_pools.items():
            owned = blocks.get(name, ())
            previous = boundary // pool.spec.spec.token_capacity
            target = self._logical_group_blocks(pool, token_count)
            free = pool.num_free_blocks_in(partition) - (headroom.get(name, 0) if headroom else 0)
            if history_demand is not None and name in history_demand:
                length, required = history_demand[name]
                if target > pool.spec.max_blocks_per_seq or max(0, target - length) + required > free:
                    return False
                continue
            if (pool.spec.sliding_window is None and target <= pool.spec.max_blocks_per_seq
                    and free >= max(target, len(owned))):
                continue
            needed = self._group_growth(pool, target, owned, previous, pinned=True)
            needed += sum(isinstance(block, KVCacheBlock) and not block.ref_cnt for block in owned)
            if fresh is not None:
                needed += fresh.get(name, 0)
            if needed > free:
                return False
        return True

    @staticmethod
    def _prefix_page_needs_block(block):
        return block.ref_cnt == 0

    def _history_reusable_counts(self, history_blocks, partition, needs_block):
        counts = {}
        if needs_block is None:
            for name, blocks in history_blocks.items():
                total = 0
                reusable = [0]
                append = reusable.append
                for block in blocks:
                    if block.ref_cnt > 0:
                        total += 1
                    append(total)
                counts[name] = reusable
            return counts
        for name, blocks in history_blocks.items():
            total = 0
            reusable = [0]
            append = reusable.append
            for block in blocks:
                if not needs_block(partition, block):
                    total += 1
                append(total)
            counts[name] = reusable
        return counts

    def _minimum_history_boundary(self, reusable_counts, partition, maximum, token_count):
        """Find the minimum prefix needed to fit fixed full-history page demand."""
        boundary = 0
        for name, pool in self._group_pools.items():
            if pool.spec.sliding_window is not None:
                continue
            target = self._logical_group_blocks(pool, token_count)
            if target > pool.spec.max_blocks_per_seq:
                return None
            needed = target - pool.num_free_blocks_in(partition)
            if needed <= 0:
                continue
            page = pool.spec.spec.token_capacity
            counts = reusable_counts.get(name, ())
            limit = min(maximum // page, len(counts) - 1)
            index = bisect_left(counts, needed, lo=1, hi=limit + 1)
            if index > limit or counts[index] < needed:
                return None
            boundary = max(boundary, index * page)
        return boundary

    def _fixed_target_history_fits(self, reusable_counts, partition, boundary, token_count):
        """Check fixed full-history demand using prefix reuse counts."""
        for name, counts in reusable_counts.items():
            pool = self._group_pools[name]
            target = self._logical_group_blocks(pool, token_count)
            end = min(boundary // pool.spec.spec.token_capacity, len(counts) - 1)
            if target - counts[end] > pool.num_free_blocks_in(partition):
                return False
        return True

    def _prefix_fits_allocation(
        self, tables, boundary, partition, token_count, needs_block, *, prefill,
    ):
        if needs_block is None:
            needs_block = lambda owner, block: self._prefix_page_needs_block(block)
        for name, owned in tables.items():
            pool = self._group_pools[name]
            previous = boundary // pool.spec.spec.token_capacity
            target = self._logical_group_blocks(pool, token_count)
            pinned = not prefill or pool.spec.preserve_prefill_history
            required = self._group_growth(
                pool, target, owned, previous, pinned=pinned,
                is_shared=lambda block: not needs_block(partition, block),
            )
            required += sum(needs_block(partition, block) for block in owned if block is not None)
            if required > pool.num_free_blocks_in(partition):
                return False
        return True

    def _candidate_group_partitions(
        self,
        request_id: str,
        token_count: int,
        partitions: Sequence[int] | None = None,
    ) -> list[int]:
        assigned = self._group_request_partitions.get(request_id)
        if assigned is not None:
            candidates = (assigned,) if partitions is None or assigned in partitions else ()
        else:
            candidates = range(self.group_partition_count) if partitions is None else partitions
        limit = next(iter(self._group_pools.values())).spec.max_requests_per_partition
        return [
            partition
            for partition in candidates
            if (assigned is not None or limit is None or
                sum(owner == partition for owner in self._group_request_partitions.values()) < limit)
            and all(
                self._additional_group_blocks(pool, request_id, token_count)
                <= pool.num_free_blocks_in(partition)
                for pool in self._group_pools.values()
            )
        ]

    @property
    def _balances_group_load(self) -> bool:
        # Prefill uses the same logical request/KV load heuristic as the
        # ordinary DPLB path.  Its PD-specific policy still controls prefix
        # affinity and busy-prefix waiting, while this ranking keeps cold
        # requests and equal-length prefix hits from sticking to group 0.
        return self.enable_dplb

    def iter_group_load(self) -> Iterable[tuple[str, int, int]]:
        """Yield each assigned request once, including restores without an owner."""
        for request_id, partition in self._group_request_partitions.items():
            yield request_id, partition, self._group_request_tokens.get(request_id, 0)
        if self.tiering is not None:
            for request_id, pending in self.tiering.pending.items():
                if request_id not in self._group_request_partitions:
                    yield request_id, pending.partition, pending.tokens

    def _rank_group_partitions(
        self, candidates: list[int], token_count: int,
    ) -> list[int]:
        """Rank admission by PD work or the local two-dimensional heuristic.

        Short sequences fill concurrency gaps, breaking ties toward larger KV
        loads. Long sequences fill KV gaps. Exact ties rotate to avoid rank bias.
        KV ownership never moves after admission. Logical lengths include the
        full prompt even while chunked prefill has allocated only its first chunk.
        """
        if self._balances_group_load and self.dplb_partition_load is not None:
            loads = self.dplb_partition_load(token_count)
            scores = {
                p: (*loads[p], (p - self._next_group_partition) % self.group_partition_count)
                for p in candidates
            }
            return sorted(candidates, key=scores.__getitem__)

        counts = [0] * self.group_partition_count
        tokens = [0] * self.group_partition_count
        for _, partition, length in self.iter_group_load():
            counts[partition] += 1
            tokens[partition] += length
        short = token_count * sum(counts) <= sum(tokens)

        def score(partition):
            rotation = (partition - self._next_group_partition) % self.group_partition_count
            load = (
                (counts[partition], -tokens[partition]) if short
                else (tokens[partition], counts[partition])
            )
            return (*load, rotation)

        return sorted(candidates, key=score)

    def select_group_partition(
        self, request_id: str, token_count: int, *, partitions: Sequence[int] | None = None,
        load_tokens: int | None = None,
    ) -> int | None:
        """Choose among capacity-qualified partitions, optionally restricted by the caller."""
        candidates = self._candidate_group_partitions(request_id, token_count, partitions)
        if not candidates:
            return None
        assigned = self._group_request_partitions.get(request_id)
        if assigned is not None:
            return assigned

        if self._balances_group_load:
            incoming = max(token_count, load_tokens or 0)
            ranked = self._rank_group_partitions(candidates, incoming)
            partition = ranked[0]
        else:
            first_pool = next(iter(self._group_pools.values()))
            owned_counts = dict.fromkeys(candidates, 0)
            for owner in first_pool.request_partitions.values():
                if owner in owned_counts:
                    owned_counts[owner] += 1
            from .placement import least_loaded_partition
            partition = least_loaded_partition(candidates, owned_counts, self._next_group_partition,
                                               self.group_partition_count)
        if partition not in candidates:
            raise RuntimeError("placement selected an ineligible cache partition")
        self._next_group_partition = (partition + 1) % self.group_partition_count
        return partition

    def can_ensure_group_blocks(
        self,
        request_id: str,
        token_count: int,
        *,
        partition: int | None = None,
    ) -> bool:
        """Return whether every group can atomically grow this request."""
        if token_count < 0:
            raise ValueError("token_count must not be negative")
        if partition is not None:
            assigned = self._group_request_partitions.get(request_id)
            if assigned is not None and assigned != partition:
                return False
            if not 0 <= partition < self.group_partition_count:
                return False
            return partition in self._candidate_group_partitions(
                request_id, token_count, partitions=(partition,),
            )
        return bool(self._candidate_group_partitions(request_id, token_count))

    def can_ensure_prefix_cacheable_blocks(
        self,
        request_id: str,
        token_count: int,
        *,
        partition: int,
        prefix_blocks: Mapping[str, Sequence[KVCacheBlock]] | None = None,
    ) -> bool:
        """Return whether prefix-cacheable (full-history) groups on `partition` can fit `token_count`."""
        if not self._group_pools or not 0 <= partition < self.group_partition_count:
            return False
        assigned = self._group_request_partitions.get(request_id)
        if assigned is not None and assigned != partition:
            return False
        has_prefix_group = False
        for name, pool in self._group_pools.items():
            if not pool.spec.prefix_cacheable:
                continue
            has_prefix_group = True
            logical = self._logical_group_blocks(pool, token_count)
            if pool.spec.sliding_window is None and logical > pool.spec.max_blocks_per_seq:
                return False
            # Only live shared pages (ref_cnt > 0) reduce allocation demand; evictable
            # zero-ref cached pages already count toward num_free_blocks_in(partition).
            # Sliding-window groups still require COW into a free block when advancing
            # past a shared ring page.
            live_shared = (
                sum(
                    1
                    for blk in prefix_blocks.get(name, ())
                    if isinstance(blk, KVCacheBlock) and blk.ref_cnt > 0
                )
                if prefix_blocks and pool.spec.sliding_window is None
                else 0
            )
            needed = max(0, self._additional_group_blocks(pool, request_id, token_count) - live_shared)
            if needed > pool.num_free_blocks_in(partition):
                return False
        return has_prefix_group

    def partition_has_active_requests(self, partition: int) -> bool:
        """Return whether `partition` currently holds live or handoff-retained requests."""
        return any(owner == partition for owner in self._group_request_partitions.values())

    def can_ensure_non_prefix_blocks(
        self,
        request_id: str,
        token_count: int,
        *,
        partition: int,
    ) -> bool:
        """Return whether non-prefix-cacheable (e.g. sliding-window) groups on `partition` can fit."""
        if not self._group_pools or not 0 <= partition < self.group_partition_count:
            return False
        assigned = self._group_request_partitions.get(request_id)
        if assigned is not None and assigned != partition:
            return False
        if assigned is None:
            request_limit = next(iter(self._group_pools.values())).spec.max_requests_per_partition
            if (
                request_limit is not None
                and sum(owner == partition for owner in self._group_request_partitions.values()) >= request_limit
            ):
                return False
        for pool in self._group_pools.values():
            if pool.spec.prefix_cacheable:
                continue
            needed = self._additional_group_blocks(pool, request_id, token_count)
            if needed > pool.num_free_blocks_in(partition):
                return False
        return True

    def ensure_group_blocks(
        self, request_id: str, token_count: int, *, partition: int | None = None,
        load_tokens: int | None = None, partitions: Sequence[int] | None = None,
        copy_result: bool = True,
    ) -> dict[str, list[int]]:
        """Atomically grow all cache groups for a request and return block IDs.

        Internal ``pool.request_local_ids`` lists are updated copy-on-write, so
        trusted callers that never mutate the returned lists may pass
        ``copy_result=False`` to avoid O(context_len) copies on every decode step.
        """
        if not self._group_pools:
            return {}
        if token_count < 0:
            raise ValueError("token_count must not be negative")
        assigned = self._group_request_partitions.get(request_id)
        if partition is not None and assigned is not None and partition != assigned:
            raise ValueError(
                f"Request {request_id!r} is assigned to cache partition {assigned}, got {partition}"
            )
        if (
            assigned is not None
            and (partitions is None or assigned in partitions)
        ):
            fast_ok = True
            bump_logical: list[tuple[_GroupBlockPool, int]] | None = None
            for _name, pool in self._group_pool_items:
                saved_local = pool.request_local_ids.get(request_id)
                cap = pool.token_capacity
                target = (token_count + cap - 1) // cap if token_count > 0 else 0
                max_blocks = pool.max_blocks_per_seq
                if pool.is_sliding:
                    required_table = target if target < max_blocks else max_blocks
                else:
                    if target > max_blocks:
                        fast_ok = False
                        break
                    required_table = target
                if saved_local is None or len(saved_local) < required_table:
                    fast_ok = False
                    break
                prev_logical = pool.request_logical_blocks.get(request_id, 0)
                if target > prev_logical:
                    if pool.is_sliding and not pool.prefix_cacheable:
                        # Non-cacheable private rolling scratch keeps its pages in
                        # place once the ring is materialized; only bump logical end.
                        if bump_logical is None:
                            bump_logical = [(pool, target)]
                        else:
                            bump_logical.append((pool, target))
                    else:
                        fast_ok = False
                        break
            if fast_ok:
                if bump_logical is not None:
                    for pool, target in bump_logical:
                        pool.request_logical_blocks[request_id] = target
                self._group_request_tokens[request_id] = max(token_count, load_tokens or 0)
                if self._group_checkpoints is not None:
                    self._maintain_group_checkpoints()
                if copy_result:
                    return {
                        name: pool.request_local_ids[request_id].copy()
                        for name, pool in self._group_pool_items
                    }
                return {
                    name: pool.request_local_ids[request_id]
                    for name, pool in self._group_pool_items
                }
        logical_counts = {
            name: self._logical_group_blocks(pool, token_count)
            for name, pool in self._group_pools.items()
        }
        oversized = [
            name
            for name, pool in self._group_pools.items()
            if pool.spec.sliding_window is None
            and logical_counts[name] > pool.spec.max_blocks_per_seq
        ]
        if oversized:
            raise KVCacheCapacityError(
                "Full-history KV cache table capacity exceeded (" + ", ".join(oversized) + ")"
            )
        selected = (
            partition
            if partition is not None
            else self.select_group_partition(request_id, token_count, partitions=partitions,
                                             load_tokens=load_tokens)
        )
        if selected is None or not self.can_ensure_group_blocks(
            request_id,
            token_count,
            partition=selected,
        ):
            shortages = []
            for name, pool in self._group_pools.items():
                needed = self._additional_group_blocks(pool, request_id, token_count)
                if selected is not None and 0 <= selected < self.group_partition_count:
                    free = pool.num_free_blocks_in(selected)
                else:
                    free = max(
                        (
                            pool.num_free_blocks_in(candidate)
                            for candidate in range(self.group_partition_count)
                        ),
                        default=0,
                    )
                if needed > free:
                    shortages.append(f"{name}: need {needed}, free {free}")
            if not shortages:
                shortages.append("no cache partition can satisfy all groups atomically")
            raise KVCacheCapacityError(
                "Insufficient grouped KV cache blocks (" + "; ".join(shortages) + ")"
            )

        self._group_request_partitions.setdefault(request_id, selected)
        result = {}
        for name, pool in self._group_pools.items():
            owned = pool.request_blocks.setdefault(request_id, [])
            pool.request_partitions.setdefault(request_id, selected)
            target = logical_counts[name]
            table_size = (
                min(target, pool.spec.max_blocks_per_seq)
                if pool.spec.sliding_window is not None
                else target
            )
            local_ids = pool.request_local_ids.get(request_id)
            local_ids_copied = False
            old_len = len(owned)
            if table_size > old_len:
                owned.extend([None] * (table_size - old_len))
                if local_ids is not None:
                    # Copy-on-write so previously exposed read-only tables stay immutable.
                    local_ids = local_ids + [-1] * (table_size - old_len)
                    local_ids_copied = True
            initialized = set()
            if local_ids is not None:
                # Existing entries [0, old_len) are guaranteed populated; only fill newly extended tail.
                for slot in range(old_len, table_size):
                    block = self._take_group_block(pool, selected)
                    owned[slot] = block
                    local_ids[slot] = pool.local_block_id(block)
                    initialized.add(slot)
            else:
                # Prefix lookup may leave irrelevant rolling slots empty. Materialize
                # them without copying any cached KV before exposing the table.
                for slot in range(table_size):
                    if owned[slot] is None:
                        owned[slot] = self._take_group_block(pool, selected)
                        initialized.add(slot)

            previous = pool.request_logical_blocks.get(request_id, 0)
            if pool.spec.sliding_window is not None and pool.spec.prefix_cacheable:
                # A cold external fill needs one final ring mapping, not a
                # replay of every historical wrap. Fresh/sparse slots already
                # have empty pages; rotate each existing destination at most once.
                # Non-cacheable private rolling scratch (e.g. V4.1 window) keeps
                # its dedicated pages in place across chunks and decode steps.
                for logical_block in range(max(previous, target - table_size,
                                               pool.spec.max_blocks_per_seq), target):
                    slot = logical_block % pool.spec.max_blocks_per_seq
                    if slot in initialized:
                        continue
                    block = owned[slot]
                    if block is None:
                        raise RuntimeError(
                            f"KV cache group {name!r} has an unallocated ring slot"
                        )
                    # Other owners keep an immutable source. A sole-owner
                    # page returns through the same eviction policy as pins;
                    # unassociated working pages may be reused immediately.
                    self._release_group_blocks(pool, selected, (block,))
                    new_block = self._take_group_block(pool, selected)
                    owned[slot] = new_block
                    if local_ids is not None:
                        if not local_ids_copied:
                            local_ids = local_ids.copy()
                            local_ids_copied = True
                        local_ids[slot] = pool.local_block_id(new_block)
            pool.request_logical_blocks[request_id] = max(previous, target)
            if local_ids is None:
                local_ids = []
                for block in owned:
                    if block is None:
                        raise RuntimeError(
                            f"KV cache group {name!r} has an unallocated table slot"
                        )
                    local_ids.append(pool.local_block_id(block))
                pool.request_local_ids[request_id] = local_ids
            elif local_ids_copied:
                pool.request_local_ids[request_id] = local_ids
            result[name] = local_ids.copy() if copy_result else local_ids

        self._group_request_tokens[request_id] = max(token_count, load_tokens or 0)
        self._maintain_group_checkpoints()
        return result

    def release_all_group_requests(self, request_id: str) -> None:
        """Release every grouped block owned by a request."""
        if self._group_checkpoints is not None:
            self._group_checkpoints.release(request_id)
        pin = self._request_pin_tokens.pop(request_id, None)
        defer_non_sliding = pin is not None and bool(pin.live_snapshots)
        deferred_groups: dict[str, tuple[_GroupBlockPool, int, list[KVCacheBlock]]] | None = (
            {} if defer_non_sliding else None
        )
        for pool in self._group_pools.values():
            partition = pool.request_partitions.get(request_id)
            blocks = pool.request_blocks.get(request_id, [])
            if partition is None and any(block is not None for block in blocks):
                raise RuntimeError(f"Grouped request {request_id!r} has blocks without a partition")

            pool.request_partitions.pop(request_id, None)
            end = pool.request_logical_blocks.pop(request_id, len(blocks))
            pool.request_blocks.pop(request_id, None)
            pool.request_local_ids.pop(request_id, None)
            if partition is None:
                continue
            if defer_non_sliding and pool.spec.sliding_window is None:
                assert pin is not None and deferred_groups is not None
                pinned_len = min(
                    max(
                        (counts.get(pool.spec.name, 0) for counts in pin.live_snapshots.values()),
                        default=0,
                    ),
                    len(blocks),
                )
                if pinned_len < len(blocks):
                    # Immediately return any tail blocks appended after all live snapshots.
                    self._release_group_blocks(pool, partition, reversed(blocks[pinned_len:]))
                if pinned_len > 0:
                    deferred_groups[pool.spec.name] = (pool, partition, blocks[:pinned_len])
            else:
                self._release_group_blocks(pool, partition, self._group_tail(
                    blocks, end if pool.spec.sliding_window is not None else None))
        if deferred_groups:
            assert pin is not None
            pin.deferred_groups = deferred_groups
        partition = self._group_request_partitions.pop(request_id, None)
        if partition is not None and next(iter(self._group_pools.values())).spec.max_requests_per_partition is not None:
            # The request slot opens even if a snapshot still holds every page.
            self._group_revisions[partition] += 1
        self._group_request_tokens.pop(request_id, None)
        self._maintain_group_checkpoints()

    def reset_free_group_blocks(self, partition: int, block_ids_by_group: dict[str, tuple[int, ...]]) -> None:
        """Clear released writable pages and move them to the back of their free queues."""
        batches = []
        for name, block_ids in block_ids_by_group.items():
            pool = self._group_pools[name]
            blocks = [pool.block_from_local_id(partition, block_id) for block_id in block_ids]
            free = [block for block in blocks if block.ref_cnt == 0]
            for block in free:
                self._invalidate_group_block(pool, partition, block)
            batches.append((pool.free_queues[partition], free))
        self._maintain_group_checkpoints()
        for queue, blocks in batches:
            for block in blocks:
                queue.remove(block)
            queue.append_n(blocks)

    @property
    def reservations(self) -> GroupedCacheReservations:
        """Create external-fill leases only when a caller requests them."""
        if self._reservations is None:
            self._reservations = GroupedCacheReservations(self)
        return self._reservations

    def reserve_group_cache(
        self, reservation_id: str, request_id: str, token_capacity: int, *,
        partition: int | None = None, prompt_token_count: int | None = None,
        prefix_block_hashes: dict[str, list[bytes]] | None = None,
        shareable_group_names: tuple[str, ...] = (),
        preferred_partition: int | None = None,
        partitions: Sequence[int] | None = None,
        placement_score=None, restoring_prefix=None,
    ) -> GroupCacheReservation:
        return self.reservations.reserve_group_cache(
            reservation_id, request_id, token_capacity, partition=partition,
            prompt_token_count=prompt_token_count, prefix_block_hashes=prefix_block_hashes,
            shareable_group_names=shareable_group_names,
            preferred_partition=preferred_partition, partitions=partitions, placement_score=placement_score,
            restoring_prefix=restoring_prefix,
        )

    def group_cache_reservation(self, reservation_id: str) -> GroupCacheReservation | None:
        if self._reservations is None:
            return None
        return self._reservations.group_cache_reservation(reservation_id)

    def commit_group_cache(self, reservation_id: str, *, valid_from=None) -> GroupCacheReservation:
        return self.reservations.commit_group_cache(reservation_id, valid_from=valid_from)

    def release_group_cache(
        self, reservation_id: str, *, confirmed_stopped=False, quarantine_expired=False,
    ) -> GroupCacheReservation:
        return self.reservations.release_group_cache(
            reservation_id, confirmed_stopped=confirmed_stopped, quarantine_expired=quarantine_expired,
        )

    def authorize_group_cache_write(self, reservation_id: str):
        return self.reservations.authorize_group_cache_write(reservation_id)

    def adopt_group_cache(self, reservation_id: str):
        return self.reservations.adopt_group_cache(reservation_id)

    def quarantine_group_cache(self, reservation_id: str):
        return self.reservations.quarantine_group_cache(reservation_id)

    def retire_group_cache_reservation(self, reservation_id: str):
        return self.reservations.retire_group_cache_reservation(reservation_id)

    def can_reset_prefix_cache(self) -> bool:
        """Return whether every KV pool is completely idle and safe to reset."""
        if self._reservations is not None and self._reservations._group_reservations:
            return False
        if self._request_pin_tokens:
            return False
        if self._group_pools:
            if self._group_request_partitions or self._group_request_tokens:
                return False
            for pool in self._group_pools.values():
                if pool.request_blocks:
                    return False
                if sum(queue.count for queue in pool.free_queues) != len(pool.blocks):
                    return False
                if any(block.ref_cnt != 0 for block in pool.blocks):
                    return False
            return True
        if self.request_blocks:
            return False
        if self.free_queue.count != len(self.blocks):
            return False
        return all(block.ref_cnt == 0 for block in self.blocks)

    def reset_prefix_cache(self) -> int | None:
        """Invalidate all cached prefix block hashes when no requests are active.

        Returns the number of cleared hash entries, or ``None`` if any block or
        reservation is currently in use.
        """
        if self.tiering is not None:
            raise RuntimeError("reset_prefix_cache is not supported while KV cache tiering is enabled")
        if not self.can_reset_prefix_cache():
            return None
        cleared = 0
        if self._group_pools:
            for pool in self._group_pools.values():
                cleared += len(pool.hash_to_block)
                for block in pool.hash_to_block.values():
                    block.block_hash = None
                pool.hash_to_block.clear()
                for part_map in pool.partition_hash_to_block:
                    part_map.clear()
            self._group_revisions = [rev + 1 for rev in self._group_revisions]
            if self._group_checkpoints is not None:
                self._group_checkpoints = GroupPrefixCheckpoints()
        else:
            cleared += len(self.hash_to_block)
            for block in self.hash_to_block.values():
                block.block_hash = None
            self.hash_to_block.clear()
        return cleared

    def group_num_blocks(self, group_name: str) -> int:
        """Return the rank-local physical block capacity of one cache group."""
        return self._group_pool(group_name).blocks_per_partition

    def group_num_free_blocks(self, group_name: str, partition: int) -> int:
        """Return allocatable blocks in one scheduler-visible cache namespace."""
        pool = self._group_pool(group_name)
        if not 0 <= partition < len(pool.free_queues):
            raise ValueError(f"Invalid cache partition {partition}")
        return pool.num_free_blocks_in(partition)

    def _group_pool(self, group_name: str) -> _GroupBlockPool:
        try:
            return self._group_pools[group_name]
        except KeyError as exc:
            raise KeyError(f"KV cache group {group_name!r} is not registered") from exc

    def _pool(self, model_id: str) -> _CachePool:
        """Return the registered cache pool for a model."""
        if model_id not in self._pools:
            raise KeyError(f"Model {model_id} is not registered with the KV cache manager.")
        return self._pools[model_id]
