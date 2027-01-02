# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 graph compilation and request transactions."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import queue
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from pathlib import Path
from threading import Condition, Event, RLock, Thread
from typing import Callable

import torch

from pypto_serving.tools.profile import profile_span

from pypto_serving.config.types import DecodeResult, ExecutorFatalError, KVCacheGroupSpec, PrefillResult, SamplingParams

from .task_args import (
    ForwardStep,
    RequestLedger,
    RequestProgress,
    RequestSlice,
    build_cache_groups,
    prefill_replay_start,
    validate_cache_groups,
)
from .dspark_resources import (
    DSPARK_ENGRAM_HISTORY,
)
from .dspark_runtime import draft_profile, draft_width, resolve_draft_width
from .weight_loader import (
    DecodeWeightBank,
    DecodeWeightLayout,
    RankPlacement,
    V41ExecutionPlan,
    V41WeightLoader,
    iter_decode_weight_slices,
    load_prepacked_bank,
    peak_rss_bytes,
    plan_layers,
)
from .cache_pools import (
    _CACHE_GEOMETRY,
    estimate_kv_memory_budget_bytes,
    make_cache_page_reset_buffers,
    make_state_reset_buffer,
    plan_decode_cache_pools,
    validate_lib_cache_abi,
)
from .metadata import (
    HostEngramResources,
    PrefillMetadataResources,
    make_input_host_resources,
)
from .resident_resources import (
    V41ResidentResources,
    _log_host_memory,
    load_final_output_host_resources,
)
from .topology import (
    LayerState,
    MAX_PREFILL_TOKENS_PER_DP,
    MAX_SUPPORTED_REQUESTS_PER_DP,
    MissingCompositeInterface,
    SegmentTopology,
    _LOG,
    _MAX_REQUESTS_PER_DP,
    _SAMPLING_INPUTS,
    _resolve_lm_head_tp,
)


@dataclass(frozen=True)
class BuildOptions:
    """Worker-selected compilation settings passed unchanged to the adapter."""
    platform: str = "a5"
    pypto_build_dir: str | None = None
    exportable_cache_fields: frozenset[str] = frozenset()
    chip_service_factories: dict | None = None


@dataclass(frozen=True)
class CompositeBindings:
    """Resource and full-graph operations for the pinned Lib revision."""
    revision: str
    initialize: Callable
    output: Callable
    allocate: Callable
    reset_request: Callable
    close: Callable
    wait: Callable = lambda resources: None
    cache_groups: tuple = ()
    segment_topology: SegmentTopology | None = None
    input_layout: str = "tp_replicated"
    output_layout: str = "tp_replicated"
    decode_backbone: Callable | None = None
    prefill_backbone: Callable | None = None

    def require(self, placement: RankPlacement) -> None:
        if not self.revision:
            raise ValueError("composite bindings must identify the validated lib revision")
        for name in ("initialize", "output", "allocate", "reset_request", "close",
                     "prefill_backbone", "decode_backbone"):
            if not callable(getattr(self, name)):
                raise MissingCompositeInterface(f"missing composite resource/output operation: {name}")
        if self.input_layout not in ("tp_replicated", "tp_local_token") or self.output_layout != self.input_layout:
            raise MissingCompositeInterface("layer entries must preserve their declared residual/pre_mix layout")
        if (placement.tp_size != 1 or placement.dp_size not in (4, 8)
                or placement.ep_size != placement.dp_size):
            raise ValueError("V4.1 serving requires TP1 with matching DP/EP size 4 or 8")


def load_composite_bindings(
    model_dir=None,
    max_seq_len=None,
    tokenizer=None,
    *,
    dp_size=None,
    lm_head_tp=None,
    dspark_lowering_provider=None,
    request_slots=1,
    decode_batch=None,
) -> CompositeBindings:
    """Resolve the model-specific contract without opening a device."""
    if model_dir is None or max_seq_len is None:
        raise ValueError("V4.1 composite bindings require a model directory and context length")
    return make_production_bindings(
        model_dir,
        max_seq_len,
        tokenizer=tokenizer,
        dp_size=dp_size,
        lm_head_tp=lm_head_tp,
        dspark_lowering_provider=dspark_lowering_provider,
        request_slots=request_slots,
        decode_batch=decode_batch,
    )


def lookup_token_embeddings(
    loaders: Sequence[V41WeightLoader],
    token_ids: torch.Tensor,
    *,
    max_prepare_bytes: int = 256 << 20,
    max_rows_per_read: int = 64,
) -> torch.Tensor:
    """Return owned CPU BF16 rows with shape ``(*token_ids.shape, hidden_size)``.

    Supply one complete set of TP vocabulary shards from the same checkpoint,
    in any order. DP groups share this checkpoint table; token order and all
    leading dimensions are preserved, without duplicating rows for TP ranks.
    IDs must be CPU int32/int64 with at least one dimension. Empty inputs are
    allowed, but padding sentinels such as -1 are not vocabulary indices.

    Repeated IDs are read once. Adjacent unique rows in the same TP shard are
    read together, with at most max_rows_per_read rows per load_rows call.
    max_prepare_bytes bounds conservative preparation tensor storage, including
    the result, unique rows, indexing scratch and a read buffer; the loader's
    separate max_load_bytes still bounds its own read/conversion operation.
    Neither budget represents total process memory or previously returned data.
    """
    for value, name in ((max_prepare_bytes, "max_prepare_bytes"),
                        (max_rows_per_read, "max_rows_per_read")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    shards = tuple(loaders)
    if not shards or any(not isinstance(loader, V41WeightLoader) for loader in shards):
        raise ValueError("embedding lookup requires V41WeightLoader TP shards")
    first = shards[0]
    if len(shards) != first.tp_size or {loader.tp_rank for loader in shards} != set(range(first.tp_size)):
        raise ValueError("embedding lookup requires exactly one loader per TP shard")
    if any(loader.model_dir != first.model_dir or loader.config != first.config
           or loader.tp_size != first.tp_size or loader.ep_size != first.ep_size for loader in shards):
        raise ValueError("embedding TP shards must use the same checkpoint and parallel sizes")
    if not isinstance(token_ids, torch.Tensor) or token_ids.layout != torch.strided:
        raise ValueError("token_ids must be a strided CPU tensor")
    if token_ids.device.type != "cpu" or token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("token_ids must be a CPU int32/int64 tensor")
    if token_ids.ndim == 0:
        raise ValueError("token_ids must have at least one dimension")

    hidden = first.config.hidden_size
    count = token_ids.numel()
    if count == 0:
        return torch.empty((*token_ids.shape, hidden), dtype=torch.bfloat16)
    # Bound allocations before flattening or sorting. Worst case every ID is
    # unique; count*128 allows conservative int64 indexing/sorting scratch.
    row_bytes = hidden * 2
    estimate = (2 * count + min(count, max_rows_per_read)) * row_bytes + count * 128
    if estimate > max_prepare_bytes:
        raise ValueError(
            f"embedding preparation requires estimated {estimate} bytes; budget={max_prepare_bytes}"
        )
    if bool(((token_ids < 0) | (token_ids >= first.config.vocab_size)).any()):
        raise ValueError("token_ids must be inside the checkpoint vocabulary")

    flat = token_ids.reshape(-1).to(torch.int64)
    unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    unique_rows = torch.empty((unique.numel(), hidden), dtype=torch.bfloat16)
    by_rank = {loader.tp_rank: loader for loader in shards}
    shard_size = first.config.vocab_size // first.tp_size
    start = 0
    with ExitStack() as stack:
        sessions = {
            rank: stack.enter_context(loader.store.slice_session())
            for rank, loader in by_rank.items()
        }
        while start < unique.numel():
            token = int(unique[start])
            rank, local_row = divmod(token, shard_size)
            stop = start + 1
            limit = min(unique.numel(), start + max_rows_per_read, start + shard_size - local_row)
            while stop < limit and int(unique[stop]) == token + stop - start:
                stop += 1
            bundle = by_rank[rank].load_rows(
                "embed.weight", local_row, local_row + stop - start, session=sessions[rank],
            )
            unique_rows[start:stop].copy_(bundle.weight)
            del bundle
            start = stop
    return unique_rows.index_select(0, inverse).reshape(*token_ids.shape, hidden)


def _validate_dp_capacity(
    partitions, token_counts, *, phase, dp_size, max_tokens_per_dp=MAX_PREFILL_TOKENS_PER_DP,
    max_requests_per_dp=_MAX_REQUESTS_PER_DP,
):
    requests = [0] * dp_size
    tokens = [0] * dp_size
    for partition, count in zip(partitions, token_counts):
        if type(partition) is not int or not 0 <= partition < dp_size:
            raise ValueError(f"requests require an explicit DP cache partition in [0, {dp_size})")
        requests[partition] += 1
        tokens[partition] += count
    if any(count > max_requests_per_dp for count in requests):
        raise ValueError(f"V4.1 lib supports at most {max_requests_per_dp} requests per DP partition")
    if phase == "prefill" and any(count > max_tokens_per_dp for count in tokens):
        raise ValueError(
            f"V4.1 lib supports at most {max_tokens_per_dp} prefill tokens per DP partition"
        )


def validate_page_tables(
    rows, partitions, ends, groups, *, defer_ownership=False, previous_pages=None,
    trust_int_pages: bool = False,
):
    """Copy private full-history page tables and reject active request aliases.

    Physical IDs are local to each DP partition. Without an explicit num_blocks
    the device allocator must check its actual capacity before launching work.
    Rolling groups require a position-to-ring-slot ABI and are not guessed here.
    """
    if not groups or any(not isinstance(group, KVCacheGroupSpec) for group in groups):
        raise MissingCompositeInterface("V4.1 requires explicit grouped cache specifications")
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("cache group names must be unique")
    dp_size = groups[0].num_partitions
    if any(group.num_partitions != dp_size for group in groups):
        raise ValueError("V4.1 cache groups require the same DP partition count")
    if len(rows) != len(partitions) or len(rows) != len(ends):
        raise ValueError("page tables, partitions and request extents must have matching rows")
    required = {group.name for group in groups}
    group_count = len(groups)
    group_meta = tuple(
        (
            group.name,
            group.spec.token_capacity,
            group.sliding_window is not None,
            group.max_blocks_per_seq,
            group.num_blocks,
        )
        for group in groups
    )
    owners = None if defer_ownership else set()
    result = []
    for row_idx, (pages, partition, end) in enumerate(zip(rows, partitions, ends)):
        if type(partition) is not int or not 0 <= partition < dp_size:
            raise ValueError(f"requests require an explicit DP cache partition in [0, {dp_size})")
        if type(end) is not int or end <= 0:
            raise ValueError("cache request extent must be a positive integer")
        prev_row = previous_pages[row_idx] if previous_pages is not None else None
        if (
            prev_row is not None
            and pages is prev_row
            and owners is None
            and isinstance(prev_row, MappingProxyType)
        ):
            for gname, token_cap, is_sliding, max_blocks, _ in group_meta:
                ids_len = len(prev_row[gname])
                required_pages = (end + token_cap - 1) // token_cap
                if is_sliding and required_pages > max_blocks:
                    required_pages = max_blocks
                if not required_pages <= ids_len <= max_blocks:
                    raise ValueError("cache page table does not cover the request extent within its capacity")
            result.append(prev_row)
            continue
        if not isinstance(pages, Mapping) or len(pages) != group_count or pages.keys() != required:
            raise ValueError("request page tables must match the declared cache groups")
        all_unchanged = prev_row is not None and len(prev_row) == group_count
        copied = None if all_unchanged else {}
        for gname, token_cap, is_sliding, max_blocks, num_blocks in group_meta:
            ids = pages[gname]
            prev_ids = prev_row.get(gname) if prev_row is not None else None
            if prev_ids is not None and ids is prev_ids:
                ids_len = len(ids)
                required_pages = (end + token_cap - 1) // token_cap
                if is_sliding and required_pages > max_blocks:
                    required_pages = max_blocks
                if not required_pages <= ids_len <= max_blocks:
                    raise ValueError("cache page table does not cover the request extent within its capacity")
                ids_tuple = prev_ids
            else:
                if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
                    raise ValueError("a cache page table must be a sequence of physical IDs")
                ids_len = len(ids)
                required_pages = (end + token_cap - 1) // token_cap
                if is_sliding and required_pages > max_blocks:
                    required_pages = max_blocks
                if not required_pages <= ids_len <= max_blocks:
                    raise ValueError("cache page table does not cover the request extent within its capacity")
                prev_len = len(prev_ids) if prev_ids is not None else 0
                # Fast continuation path: if ids starts with an already-validated
                # tuple prefix prev_ids, only validate newly appended tail pages.
                ids_tuple = ids if type(ids) is tuple else tuple(ids)
                if (
                    prev_len > 0
                    and ids_len >= prev_len
                    and (ids_tuple == prev_ids if ids_len == prev_len else ids_tuple[:prev_len] == prev_ids)
                    and (trust_int_pages or all(type(page) is int for page in ids_tuple[:prev_len]))
                ):
                    if ids_len == prev_len:
                        ids_tuple = prev_ids
                    else:
                        if copied is None:
                            copied = {
                                name: prev_row[name]
                                for name, _, _, _, _ in group_meta
                                if name in prev_row
                            }
                            all_unchanged = False
                        tail_len = ids_len - prev_len
                        if tail_len <= 4:
                            for idx in range(prev_len, ids_len):
                                page = ids_tuple[idx]
                                if type(page) is not int or page < 0:
                                    raise ValueError("physical page IDs must be nonnegative integers")
                                if num_blocks is not None and page >= num_blocks:
                                    raise ValueError("physical page ID exceeds the configured cache pool")
                                if page in prev_ids:
                                    raise ValueError(
                                        "a full-history request must not alias its own cache pages"
                                    )
                                for prior in range(prev_len, idx):
                                    if ids_tuple[prior] == page:
                                        raise ValueError(
                                            "a full-history request must not alias its own cache pages"
                                        )
                        else:
                            prev_set = set(prev_ids)
                            for idx in range(prev_len, ids_len):
                                page = ids_tuple[idx]
                                if type(page) is not int or page < 0:
                                    raise ValueError("physical page IDs must be nonnegative integers")
                                if num_blocks is not None and page >= num_blocks:
                                    raise ValueError("physical page ID exceeds the configured cache pool")
                                if page in prev_set:
                                    raise ValueError(
                                        "a full-history request must not alias its own cache pages"
                                    )
                                prev_set.add(page)
                else:
                    if copied is None:
                        copied = {name: prev_row[name] for name, _, _, _, _ in group_meta if name in prev_row}
                        all_unchanged = False
                    for page in ids_tuple:
                        if type(page) is not int or page < 0:
                            raise ValueError("physical page IDs must be nonnegative integers")
                        if num_blocks is not None and page >= num_blocks:
                            raise ValueError("physical page ID exceeds the configured cache pool")
                    if ids_len > 1 and len(set(ids_tuple)) != ids_len:
                        raise ValueError("a full-history request must not alias its own cache pages")
            if owners is not None:
                addresses = {(partition, gname, page) for page in ids_tuple}
                if owners.intersection(addresses):
                    raise ValueError("active requests must not share writable cache pages")
                owners.update(addresses)
            if copied is not None:
                copied[gname] = ids_tuple
        if all_unchanged and isinstance(prev_row, MappingProxyType):
            result.append(prev_row)
        elif copied is None:
            result.append(MappingProxyType(dict(prev_row)))
        else:
            result.append(MappingProxyType(copied))
    return tuple(result)


def prefill_requests(batch, config, runtime, groups):
    """Build RequestLedger.begin_prefill items from the shared packed batch.

    seq_lens is the end of the current chunk; prompt_lens is the original total
    prompt length. Confusing them would mark the first chunk as terminal and
    prevent subsequent chunks from continuing their persistent state.
    """
    count = len(batch.request_ids)
    if not count or count > runtime.max_batch_size:
        raise ValueError("prefill request count exceeds the configured batch capacity")
    if any(not isinstance(key, str) or not key for key in batch.request_ids):
        raise ValueError("request IDs must be nonempty strings")
    if len(set(batch.request_ids)) != count:
        raise ValueError("prefill requests must have distinct IDs")
    for name in ("chunk_lens", "chunk_offsets", "chunk_starts", "seq_lens", "prompt_lens",
                 "block_ids_by_group", "read_block_ids_by_group", "cache_partitions"):
        if len(getattr(batch, name)) != count:
            raise ValueError(f"prefill {name} must contain one entry per request")
    tokens = batch.token_ids
    if not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu" or tokens.ndim != 1:
        raise ValueError("prefill token IDs must be a flat CPU tensor")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("prefill token IDs must use int32 or int64")
    if tokens.numel() > runtime.max_num_batched_tokens:
        raise ValueError("prefill tokens exceed the configured dispatch capacity")
    token_ids = tokens.tolist()
    if any(not 0 <= token < config.vocab_size for token in token_ids):
        raise ValueError("prefill token ID is outside the vocabulary")

    cursor, chunks = 0, []
    for size, offset, start, end, prompt in zip(
        batch.chunk_lens, batch.chunk_offsets, batch.chunk_starts, batch.seq_lens, batch.prompt_lens,
    ):
        if any(type(value) is not int for value in (size, offset, start, end, prompt)):
            raise ValueError("prefill offsets and lengths must be integers")
        if size <= 0 or offset != cursor or offset + size > len(token_ids):
            raise ValueError("prefill chunks must cover consecutive packed token spans")
        if not 0 <= start < end == start + size <= prompt <= min(
            runtime.max_seq_len, config.max_position_embeddings,
        ):
            raise ValueError("prefill chunk extent or total prompt length is invalid")
        if runtime.max_prefill_tokens_per_request is not None and size > runtime.max_prefill_tokens_per_request:
            raise ValueError("prefill chunk exceeds the per-request capacity")
        chunks.append(tuple(token_ids[offset:offset + size]))
        cursor += size
    if cursor != len(token_ids):
        raise ValueError("prefill chunk spans leave unclaimed packed tokens")
    _validate_dp_capacity(
        batch.cache_partitions, batch.chunk_lens, phase="prefill",
        dp_size=groups[0].num_partitions,
        max_tokens_per_dp=runtime.max_num_batched_tokens_per_partition or MAX_PREFILL_TOKENS_PER_DP,
        max_requests_per_dp=max(
            _MAX_REQUESTS_PER_DP,
            groups[0].max_requests_per_partition or _MAX_REQUESTS_PER_DP,
        ),
    )
    pages = validate_page_tables(
        batch.block_ids_by_group, batch.cache_partitions, batch.seq_lens, groups, defer_ownership=True,
    )
    return [
        (key, partition, start, chunk, prompt, table, read_pages)
        for key, partition, start, chunk, prompt, table, read_pages in zip(
            batch.request_ids, batch.cache_partitions, batch.chunk_starts, chunks, batch.prompt_lens, pages,
            batch.read_block_ids_by_group,
        )
    ]


def decode_requests(batch, config, runtime, groups, *, validate_pages: bool = True):
    """Decode consumes exactly one supplied token per request; no padding rows."""
    count = len(batch.request_ids)
    if not count or count > min(runtime.max_batch_size, runtime.max_num_batched_tokens):
        raise ValueError("decode request count exceeds the configured batch capacity")
    if len(set(batch.request_ids)) != count or any(not isinstance(k, str) or not k for k in batch.request_ids):
        raise ValueError("decode requires distinct nonempty request IDs")
    tokens, lengths = batch.token_ids, batch.seq_lens
    for value in (tokens, lengths):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype not in (
            torch.int32, torch.int64,
        ):
            raise ValueError("decode tokens and lengths must be CPU integer tensors")
    if tuple(tokens.shape) not in ((count,), (count, 1)) or tuple(lengths.shape) != (count,):
        raise ValueError("decode requires one token and one sequence length per request")
    ids, ends = tokens.reshape(-1).tolist(), lengths.tolist()
    if any(not 0 <= token < config.vocab_size for token in ids):
        raise ValueError("decode token ID is outside the vocabulary")
    if any(not 1 <= end <= min(runtime.max_seq_len, config.max_position_embeddings) for end in ends):
        raise ValueError("decode sequence length exceeds model capacity")
    if len(batch.cache_partitions) != count or len(batch.block_ids_by_group) != count:
        raise ValueError("decode requires one partition and grouped page table per request")
    _validate_dp_capacity(
        batch.cache_partitions, (1 for _ in range(count)), phase="decode",
        dp_size=groups[0].num_partitions,
        max_requests_per_dp=max(
            _MAX_REQUESTS_PER_DP,
            groups[0].max_requests_per_partition or _MAX_REQUESTS_PER_DP,
        ),
    )
    pages = (
        validate_page_tables(batch.block_ids_by_group, batch.cache_partitions, ends, groups,
                             defer_ownership=True)
        if validate_pages
        else batch.block_ids_by_group
    )
    return [(key, partition, end - 1, token, table)
            for key, partition, end, token, table in zip(
                batch.request_ids, batch.cache_partitions, ends, ids, pages)]


def load_segment_modules(lib_root, topology):
    """Use V4's explicit lib path and import-time topology, in a model worker.

    Never reload an already imported model with another topology/revision.
    Lib currently captures dimensions from argv when modules are imported.
    """
    root = Path(lib_root).resolve()
    package = "models.deepseek_v4_1_flash"
    expected = root / "models/deepseek_v4_1_flash/config.py"
    existing = None
    for name in ("config", package + ".config"):
        module = sys.modules.get(name)
        if module is not None:
            if Path(module.__file__).resolve() != expected or existing not in (None, module):
                raise RuntimeError("V41 lib from another checkout is already imported; use a fresh worker")
            existing = module
    old_argv = sys.argv[:]
    try:
        # The lib's model modules import sibling files by their top-level names.
        for path in (root, root / "models/deepseek_v4_1_flash"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        sys.argv = [
            old_argv[0], "--cp", "1", "--lm-head-tp", str(topology.lm_head_tp),
            "--ep", str(topology.world), "--decode-batch", str(topology.decode_batch),
        ]
        config = existing or importlib.import_module("config")
        if Path(config.__file__).resolve() != expected:
            raise RuntimeError("import resolved to a different lib checkout")
        width = draft_width()
        if (config.DECODE_BATCH, config.DECODE_SEQ, config.DSPARK_SPEC_TOKENS) != (
            topology.decode_batch, width + 1, width
        ):
            raise MissingCompositeInterface(
                f"V4.1 lib batch ({config.DECODE_BATCH}) or DSpark K ({config.DSPARK_SPEC_TOKENS}) "
                f"disagrees with serving decode_batch={topology.decode_batch}, K={width}"
            )
        expected_decode_tokens = topology.decode_batch * (width + 1)
        if config.DECODE_MAX_TOKENS != expected_decode_tokens:
            raise MissingCompositeInterface(
                f"V4.1 decode tokens {expected_decode_tokens} disagrees with lib "
                f"DECODE_MAX_TOKENS={config.DECODE_MAX_TOKENS}"
            )
        expected_input_tokens = getattr(
            config, "DECODE_INPUT_MAX_TOKENS", (config.DECODE_MAX_TOKENS + 15) // 16 * 16,
        )
        if topology.capacity != expected_input_tokens:
            raise MissingCompositeInterface(
                f"V4.1 decode capacity {topology.capacity} disagrees with lib "
                f"DECODE_INPUT_MAX_TOKENS={expected_input_tokens}"
            )
        # Lib siblings import `config`; package imports must use that same
        # object. Prefill and Decode freeze their own, different MoE extents.
        sys.modules["config"] = sys.modules[package + ".config"] = config
        if (config.CP_SIZE, config.LM_HEAD_TP_SIZE, config.EP_SIZE, config.DP_SIZE) != (
            1, topology.lm_head_tp, topology.world, topology.dp
        ):
            raise ValueError("lib CP/LM-head/EP/DP topology disagrees with the serving topology")
        if (root / "models/deepseek_v4_1_flash/engram.py").is_file():
            sys.argv.extend(("--engram-table-rows", str(max(config.FLASH.engram_num_embeddings))))
            importlib.import_module("engram")
        if not (root / "models/deepseek_v4_1_flash/moe.py").is_file():
            return None, None
        attention = importlib.import_module(package + ".prefill_swa")
        moe = importlib.import_module(package + ".moe")
        if moe.SKIP_SHARED_TEST or moe.SKIP_TRANSPORT_TEST:
            raise ValueError("cannot run serving with lib test-only MoE bypasses")
        return attention, moe
    finally:
        sys.argv = old_argv


@contextmanager
def _engram_projection_codegen():
    """Apply the lib's Engram projection PTOAS codegen context when available."""
    try:
        engram_mod = importlib.import_module("models.deepseek_v4_1_flash.engram")
    except ImportError:
        engram_mod = None
    codegen = getattr(engram_mod, "engram_projection_codegen", None) if engram_mod is not None else None
    if codegen is None:
        yield
    else:
        with codegen():
            yield


def compile_decode_fwd(compiler, entry, topology):
    """Compile the complete 40-layer backbone from its validated lib entry."""
    import pypto.language as pl

    annotation = inspect.signature(entry._func).parameters["attention_num_tokens"].annotation
    shape = tuple(getattr(annotation, "shape", ()))
    with _engram_projection_codegen():
        if shape == (topology.world,):
            program = compiler.compile("v41_decode_fwd", entry)
            counts_are_tensor = True
        elif not shape:
            program = compiler.compile("v41_decode_fwd", entry, attention_num_tokens=pl.RUNTIME)
            counts_are_tensor = False
        else:
            raise ValueError(f"unsupported decode attention_num_tokens shape: {shape}")
    return program, counts_are_tensor


def compile_decode_fwd_dspark(compiler, lib_root, topology):
    """Compile the consolidated DSpark decode entry."""
    if topology.tp != 1:
        raise MissingCompositeInterface("V4.1 DSpark currently requires TP1")
    load_segment_modules(lib_root, topology)
    module = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd_dspark")
    entry = module.l3_decode_fwd_dspark
    with _engram_projection_codegen():
        program = compiler.compile("v41_decode_fwd_dspark", entry)
    return {"decode": program}, {"decode": tuple(entry.param_names)}


@dataclass(frozen=True)
class V41PendingDecode:
    """In-flight async V4.1 DSpark decode handle handed to the reclaim lane."""

    prepared: V41PreparedDecode
    step: ForwardStep
    handle: object
    model_id: str | None = None


@dataclass(frozen=True)
class V41PreparedPrefill:
    """Prepared V4.1 full-graph prefill plan owning one ping-pong Host metadata slot."""

    buffer_slot: int
    requests: tuple[tuple, ...]
    prefix_hits: Mapping[str, int]
    predicted_slots: Mapping[str, tuple[int, int]]
    embeddings: torch.Tensor | None
    device_embedding: bool
    engram_commits: tuple | None = None


@dataclass(frozen=True)
class V41PendingPrefill:
    """In-flight async V4.1 prefill handle handed to the reclaim lane."""

    prepared: V41PreparedPrefill
    step: ForwardStep
    handle: object
    model_id: str | None = None
    wait_for_scratch: Callable[[], None] | None = None
    dispatch_seq: int = 0


@dataclass(frozen=True)
class V41PreparedDecode:
    """Prepared V4.1 DSpark decode plan owning one ping-pong Host buffer slot."""

    buffer_slot: int
    request_ids: tuple[str, ...]
    requests: tuple[tuple[str, int, int, int, Mapping[str, tuple[int, ...]]], ...]
    planned_drafts: Mapping[str, tuple[int, ...]]
    request_ranks: tuple[int, ...]
    request_rows: tuple[int, ...]
    bound_args: tuple[object, ...]
    optimistic: bool = True
    predecessor_upper_bounds: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({}),
    )


class V41ModelRunner:
    """Own one collective session; missing entries fail before resource creation.

    This follows the shared runner lifecycle but deliberately does not inherit
    its generic K/V allocator: V4.1 pools include index and compressor state.
    """
    def __init__(self, plan: V41ExecutionPlan, bindings: CompositeBindings, *, device_ids, runtime,
                 build_options: BuildOptions = BuildOptions()):
        if runtime.chip_runtime != "host_build_graph":
            raise ValueError("V4.1 requires chip_runtime='host_build_graph'")
        self.plan, self.bindings = plan, bindings
        self.device_ids = tuple(device_ids)
        if len(self.device_ids) != plan.placement.ep_size or len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError("one distinct physical device is required for each logical EP rank")
        if any(type(i) is not int or i < 0 for i in self.device_ids):
            raise ValueError("device IDs must be nonnegative integers")
        bindings.require(plan.placement)
        if len(plan.layers) == 40:
            self.cache_groups = validate_cache_groups(
                plan.layers, bindings.cache_groups, runtime.max_seq_len,
                dp_size=plan.placement.dp_size)
        else:
            self.cache_groups = None
        self.runtime = runtime
        self._draft_tokens = resolve_draft_width(runtime.num_speculative_tokens)
        self.build_options = build_options
        self.resources = None
        self.num_pages = None
        self.closed = False
        self.failed = False
        self.ledger = None
        self._lock = RLock()
        self._decode_cond = Condition(self._lock)
        self._in_flight_decodes = 0
        self._in_flight_decode_slots: set[int] = set()
        self._prefill_cond = Condition(self._lock)
        self._in_flight_prefills = 0
        self._in_flight_prefill_slots: set[int] = set()
        self._prefill_dispatch_seq = 0
        self._prefill_failed_from_seq: int | None = None
        self._committed_upper_bounds: dict[str, int] = {}
        self._deferred_resets: list[tuple[object, object]] = []
        self._pd_decode_role = False
        self._plans = None

    def preflight(self):
        if self.failed or getattr(self.resources, "failed", False):
            raise ExecutorFatalError("V4.1 runner failed; close the session before retrying")
        if self.closed:
            raise RuntimeError("runner is closed")
        if self.resources is not None:
            return self.num_pages
        try:
            resources, pages = self.bindings.allocate(
                self.plan, self.device_ids, self.runtime, self.build_options)
            self.resources = resources
            if resources is None or type(pages) is not int or pages <= 0:
                raise ValueError("composite allocator must return resources and a positive page capacity")
            host = getattr(resources, "dspark_host_resources", None)
            if host is not None and host.layout.draft_tokens != self._draft_tokens:
                raise ValueError("V4.1 DSpark host layout disagrees with the runner draft width")
            self.num_pages = pages
        except Exception:
            self.failed = True
            self.close()
            raise
        return self.num_pages

    def _wait_for_in_flight_decodes(self) -> None:
        with self._decode_cond:
            while self._in_flight_decodes > 0:
                self._decode_cond.wait()

    @property
    def supports_device_decode_embedding(self) -> bool:
        return self.runtime.num_speculative_tokens == self._draft_tokens

    @property
    def supports_async_decode_prepare(self) -> bool:
        return (
            self.runtime.num_speculative_tokens == self._draft_tokens
            and self.resources is not None
            and bool(getattr(self.resources, "supports_async_dspark_prepare", False))
        )

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return (
            self.runtime.num_speculative_tokens == self._draft_tokens
            and self.resources is not None
            and bool(getattr(self.resources, "supports_async_dspark_reclaim", False))
        )

    def prepared_decode_requires_token(self, prepared) -> bool:
        return not isinstance(prepared, V41PreparedDecode)

    @property
    def supports_device_embedding(self) -> bool:
        return (
            not self.closed
            and not self.failed
            and self.resources is not None
            and bool(getattr(self.resources, "supports_device_prefill_embedding", False))
        )

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return (
            not self.closed
            and not self.failed
            and self.resources is not None
            and getattr(self.resources, "_prefill_fwd", None) is not None
            and len(getattr(self.resources, "prefill_hosts", ())) >= 2
        )

    @property
    def supports_async_terminal_prefill(self) -> bool:
        if not self.supports_async_prefill_reclaim:
            return False
        if os.environ.get("PYPTO_V41_ASYNC_TERMINAL_PREFILL", "1").strip().lower() in (
            "0", "false", "off", "no",
        ):
            return False
        if getattr(getattr(self.resources, "final", None), "device_logits", None) is None:
            return False
        prefill_fwd = getattr(self.resources, "_prefill_fwd", None)
        fwd_args = getattr(prefill_fwd, "arguments", ())
        if not all(name in fwd_args for name in _SAMPLING_INPUTS):
            return False
        slot_host = self.resources.prefill_host_slot(0)
        fields = getattr(slot_host, "fields", {})
        return (
            "full_sampled_ids" in fields
            and all(("full_" + name) in fields for name in _SAMPLING_INPUTS)
        )

    @property
    def supports_deferred_prefill_finalize(self) -> bool:
        if self.runtime.num_speculative_tokens == 0:
            return True
        return self.resources is not None and (
            getattr(self.resources, "dspark_buffers", None) is not None
            or getattr(self.resources, "dspark_host_resources", None) is not None
        )

    def _wait_for_in_flight_prefills(self) -> None:
        cond = getattr(self, "_prefill_cond", None)
        if cond is None:
            return
        with cond:
            while getattr(self, "_in_flight_prefills", 0) > 0:
                cond.wait()

    def close(self):
        self._wait_for_in_flight_prefills()
        self._wait_for_in_flight_decodes()
        if self.closed:
            return
        deferred = getattr(self, "_deferred_resets", None)
        if deferred is not None:
            deferred.clear()
        if self.resources is not None:
            self.bindings.close(self.resources)
            self.resources = None
        self.closed = True

    def _request_ledger(self):
        self.preflight()
        if self.ledger is None:
            self.ledger = RequestLedger(
                max_requests=self.bindings.cache_groups[0].max_requests_per_partition,
                max_seq_len=self.runtime.max_seq_len,
                partitions=self.plan.placement.dp_size,
                sliding_groups=tuple(g.name for g in self.bindings.cache_groups
                                     if g.sliding_window is not None))
        if self.runtime.num_speculative_tokens:
            self.resources.ledger = self.ledger
        return self.ledger

    def _reset_request(self, key, owner):
        with profile_span('v41.V41ModelRunner._reset_request', cat='v41.host', level='verbose'):
            preview_tails = getattr(self, "_engram_preview_tails", None)
            if preview_tails is not None:
                preview_tails.pop(key, None)
            self.bindings.reset_request(self.resources, key, owner)
            self.resources.release_request(key)

    def _reset_request_device_only(self, key, owner):
        with profile_span('v41.V41ModelRunner._reset_request', cat='v41.host', level='verbose'):
            self.bindings.reset_request(self.resources, key, owner)

    def _supports_host_only_prefill_reset(self) -> bool:
        if os.environ.get("PYPTO_V41_PIPELINED_NEW_PREFILL", "1").strip().lower() in (
            "0", "false", "off", "no",
        ):
            return False
        return (
            self.resources is not None
            and callable(getattr(self.resources, "reset_request_host_only", None))
        )

    def _reset_request_host_only_for_prefill(self, key, owner):
        """Reset host-only state for an even-start Prefill slot without device copies.

        In V4.1 C2A compression (``_c2a_compress``), ``state_cache_pool`` is only read
        when a chunk begins at an odd token position, and Phase 1 unconditionally
        overwrites the trailing ``STATE_CAPACITY`` rows. New prefill requests always
        start at an even 128-token boundary (0 or ``prefill_replay_start(shared)``),
        so skipping the synchronous ``Worker.copy_to`` zero-fill is bit-exact and
        keeps 2-deep Prefill pipelining unbroken. DSpark slot state is marked dirty
        on host and flushed before Decode if this node ever decodes the slot.
        """
        with profile_span("v41.V41ModelRunner._reset_request_host_only", cat="v41.host", level="verbose"):
            preview_tails = getattr(self, "_engram_preview_tails", None)
            if preview_tails is not None:
                preview_tails.pop(key, None)
            try:
                self.resources.reset_request_host_only(key, owner, mark_dirty=True)
            except TypeError:
                self.resources.reset_request_host_only(key, owner)

    def _supports_host_only_pd_decode_reset(self) -> bool:
        if not getattr(self, "_pd_decode_role", False):
            return False
        return (
            self.resources is not None
            and callable(getattr(self.resources, "reset_request_host_only", None))
        )

    def _reset_request_host_only_for_pd_decode(self, key, owner):
        """Release a finished PD Decode slot without synchronous device copies.

        On a dedicated PD Decode node, any subsequently reserved slot receives
        a full compressor state and draft window via fabric transfer before
        ``commit_state``, and ``finalize_prefill(defer_device_copy=True)``
        stages and flushes the DSpark header before the slot's first decode.
        """
        with profile_span("v41.V41ModelRunner._reset_request_host_only", cat="v41.host", level="verbose"):
            preview_tails = getattr(self, "_engram_preview_tails", None)
            if preview_tails is not None:
                preview_tails.pop(key, None)
            try:
                self.resources.reset_request_host_only(key, owner, mark_dirty=False)
            except TypeError:
                self.resources.reset_request_host_only(key, owner)

    def _flush_deferred_resets_locked(self) -> bool:
        """Complete quarantined slot resets once the decode pipeline is idle.

        Returns True if ``bindings.wait(self.resources)`` was executed.
        """
        deferred = getattr(self, "_deferred_resets", None)
        if not deferred:
            return False
        if self.failed or self.closed or self.resources is None or getattr(self.resources, "failed", False):
            return False
        ledger = self.ledger
        if ledger is None:
            deferred.clear()
            return False
        while self._in_flight_decodes > 0:
            self._decode_cond.wait()
        if (
            not deferred
            or self.failed
            or self.closed
            or self.resources is None
            or getattr(self.resources, "failed", False)
            or self.ledger is None
        ):
            return False
        ledger = self.ledger
        try:
            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                self.bindings.wait(self.resources)
        except Exception as exc:
            self.failed = True
            if self.resources is not None:
                self.resources.failed = True
            ledger.poisoned = True
            if not isinstance(exc, ExecutorFatalError):
                raise ExecutorFatalError(f"V4.1 deferred reset wait failed: {exc}") from exc
            raise
        while deferred:
            key, owner = deferred[0]
            try:
                ledger.finish_deferred_reset(key, owner, self._reset_request_device_only)
            except Exception as exc:
                self.failed = True
                if self.resources is not None:
                    self.resources.failed = True
                if not isinstance(exc, ExecutorFatalError):
                    raise ExecutorFatalError(f"V4.1 deferred slot reset failed: {exc}") from exc
                raise
            deferred.pop(0)
        return True

    def run_prefill(self, model, batch):
        with profile_span('v41.V41ModelRunner.run_prefill', cat='v41.host', level='verbose'):
            self._wait_for_in_flight_prefills()
            self._wait_for_in_flight_decodes()
            with self._lock:
                self._flush_deferred_resets_locked()
                ledger = self._request_ledger()
                requests = prefill_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
                hits = batch.prefix_cache_hit_tokens
                if hits and len(hits) != len(batch.request_ids):
                    raise ValueError("prefix boundaries must contain one entry per prefill request")
                new_requests = tuple(key for key in batch.request_ids if key not in ledger.owners)
                step = ledger.begin_prefill(
                    requests, prefix_cache_hits=dict(zip(batch.request_ids, hits)),
                    sampling_params=batch.sampling_params,
                )
                return self._run_transaction(step, batch.input_embeddings, initialize_requests=new_requests)

    def prepare_prefill(self, model, batch, *, buffer_slot: int = 0) -> V41PreparedPrefill | None:
        """Stage full-graph prefill metadata into a ping-pong Host slot off the device lane."""
        with profile_span("v41.V41ModelRunner.prepare_prefill", cat="v41.host", level="verbose"):
            if self.resources is None or getattr(self.resources, "_prefill_fwd", None) is None:
                raise MissingCompositeInterface("V4.1 full prefill resources are not initialized")
            requests = prefill_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
            hits = batch.prefix_cache_hit_tokens
            if hits and len(hits) != len(batch.request_ids):
                raise ValueError("prefix boundaries must contain one entry per prefill request")
            prefix_hits = dict(zip(batch.request_ids, hits))
            with self._lock:
                if buffer_slot in self._in_flight_prefill_slots:
                    raise RuntimeError(f"V4.1 prefill buffer_slot {buffer_slot} is still in flight")
                ledger = self._request_ledger()
                available = [list(slots) for slots in ledger.free]
                predicted_slots: dict[str, tuple[int, int]] = {}
                slices = []
                for item in requests:
                    if len(item) == 6:
                        key, partition, start, tokens, prompt_length, pages = item
                        read_pages = {}
                    else:
                        key, partition, start, tokens, prompt_length, pages, read_pages = item
                    owner = ledger.owners.get(key)
                    shared = prefix_hits.get(key, 0 if owner is None else owner.shared_prefix_tokens)
                    if owner is not None:
                        slot = owner.slot
                    else:
                        # Defer preparation to the device lane when all slots are currently
                        # occupied; the command may carry pending finished_request_ids that
                        # free a slot before prefill dispatch.
                        if not available[partition]:
                            return None
                        slot = available[partition].pop()
                    predicted_slots[key] = (slot, shared)
                    immutable_pages = MappingProxyType({name: tuple(ids) for name, ids in pages.items()})
                    slices.append(RequestSlice(
                        key, partition, slot, start, tuple(tokens),
                        prompt_length, immutable_pages, shared, read_pages,
                    ))
                preview_step = ForwardStep("prefill", tuple(slices), ledger.epoch)
                engram_host = getattr(self.resources, "engram_host", None)
                engram_tails: dict[object, torch.Tensor] | None = None
                if (
                    engram_host is not None
                    and hasattr(engram_host, "stage_ids_preview")
                    and hasattr(engram_host, "host")
                ):
                    engram = engram_host.host
                    width = engram.layout.max_ngram_size - 1
                    preview_tails = getattr(self, "_engram_preview_tails", None)
                    if preview_tails is None:
                        preview_tails = {}
                        self._engram_preview_tails = preview_tails
                    empty_tail = torch.empty(0, dtype=torch.int64)
                    candidate_tails: dict[object, torch.Tensor] = {}
                    can_stage = True
                    for req_slice in preview_step.requests:
                        key = req_slice.request_id
                        if req_slice.start == 0:
                            candidate_tails[key] = empty_tail
                            continue
                        if (
                            req_slice.shared_prefix_tokens
                            and req_slice.start == max(0, req_slice.shared_prefix_tokens - 128)
                        ):
                            if key not in engram.history:
                                candidate_tails[key] = empty_tail
                                continue
                            hist = engram.history.get(key)
                            offset = engram.history_offsets.get(key, 0)
                            if hist is not None and offset == req_slice.start and hist.numel() == 0:
                                candidate_tails[key] = empty_tail
                                continue
                            # Same-step preemption/restart with a prefix-cache hit may still have
                            # stale history until device-lane release_finished_requests runs.
                            can_stage = False
                            break
                        hist = engram.history.get(key)
                        if hist is not None:
                            offset = engram.history_offsets.get(key, 0)
                            local_start = req_slice.start - offset
                            if 0 <= local_start <= hist.numel():
                                candidate_tails[key] = hist[max(0, local_start - width) : local_start].clone()
                                continue
                        pending = preview_tails.get(key)
                        if pending is not None and pending[0] == req_slice.start:
                            candidate_tails[key] = pending[1]
                            continue
                        can_stage = False
                        break
                    if can_stage:
                        engram_tails = candidate_tails
            use_device_emb = self.supports_device_embedding
            if use_device_emb:
                if batch.input_embeddings is not None:
                    return None
                stage_embeddings = None
            else:
                stage_embeddings = batch.input_embeddings
                if stage_embeddings is None:
                    stage_embeddings = self.lookup_embeddings(
                        torch.tensor(preview_step.token_ids, dtype=torch.int64)
                    )
            slot_host = self.resources.prefill_host_slot(buffer_slot)
            slot_host.stage_full(preview_step, stage_embeddings, None)
            engram_commits = None
            if engram_tails is not None and engram_host is not None:
                engram_commits = engram_host.stage_ids_preview(
                    slot_host.fields["engram_ids"],
                    preview_step,
                    slot_host.topology,
                    engram_tails,
                )
                width = engram_host.host.layout.max_ngram_size - 1
                with self._lock:
                    preview_tails = getattr(self, "_engram_preview_tails", None)
                    if preview_tails is None:
                        preview_tails = {}
                        self._engram_preview_tails = preview_tails
                    for req_id, req_start, req_toks, comp_chunk, _ in engram_commits:
                        prev_tail = engram_tails[req_id]
                        if comp_chunk.numel() >= width:
                            next_tail = comp_chunk[-width:].clone()
                        elif prev_tail.numel() > 0:
                            next_tail = torch.cat((prev_tail, comp_chunk))[-width:].clone()
                        else:
                            next_tail = comp_chunk.clone()
                        preview_tails[req_id] = (req_start + len(req_toks), next_tail)
            return V41PreparedPrefill(
                buffer_slot=buffer_slot,
                requests=tuple(requests),
                prefix_hits=MappingProxyType(prefix_hits),
                predicted_slots=MappingProxyType(predicted_slots),
                embeddings=stage_embeddings,
                device_embedding=use_device_emb,
                engram_commits=engram_commits,
            )

    def _prefill_slots_match(self, step: ForwardStep, prepared: V41PreparedPrefill) -> bool:
        for req in step.requests:
            expected = prepared.predicted_slots.get(req.request_id)
            if expected != (req.state_slot, req.shared_prefix_tokens):
                return False
        return True

    def _prefill_pipeline_depth(self) -> int:
        raw = os.environ.get("PYPTO_V41_PREFILL_PIPELINE_DEPTH", "2")
        try:
            configured = int(raw)
        except ValueError:
            configured = 1
        hosts = getattr(self.resources, "prefill_hosts", None)
        max_slots = len(hosts) if hosts else 1
        return max(1, min(configured, max_slots))

    def _can_use_pipelined_prefill_slot(self, prepared: V41PreparedPrefill) -> bool:
        if getattr(getattr(self.resources, "final", None), "device_logits", None) is None:
            return False
        slot_host = self.resources.prefill_host_slot(prepared.buffer_slot)
        return "full_sampled_ids" in getattr(slot_host, "fields", {})

    def _can_pipeline_prefill_step(
        self, prepared: V41PreparedPrefill, new_requests: Sequence[str],
        owners: Mapping[str, RequestProgress] | None = None,
        *,
        free_slots: Sequence[Sequence[int]] | None = None,
        in_flight_ids: frozenset[str] = frozenset(),
    ) -> bool:
        if self._prefill_pipeline_depth() < 2:
            return False
        if not self._can_use_pipelined_prefill_slot(prepared):
            return False
        new_set = set(new_requests)
        if new_set and not self._supports_host_only_prefill_reset():
            return False
        needs_draft_clear = getattr(self.resources, "_draft_slot_reset", None) is not None
        need_per_partition: dict[int, int] = {}
        for item in prepared.requests:
            key, partition, start = item[0], item[1], item[2]
            owner = None if owners is None else owners.get(key)
            default_shared = 0 if owner is None else owner.shared_prefix_tokens
            shared = prepared.prefix_hits.get(key, default_shared)
            if key in new_set:
                if start % 2 != 0 or key in in_flight_ids:
                    return False
                if needs_draft_clear and len(item) >= 5 and int(item[4]) < 128:
                    return False
                need_per_partition[partition] = need_per_partition.get(partition, 0) + 1
            elif start == prefill_replay_start(shared):
                return False
        if free_slots is not None:
            for partition, needed in need_per_partition.items():
                if not 0 <= partition < len(free_slots) or len(free_slots[partition]) < needed:
                    return False
        return True

    def _mark_prefill_failure_locked(self, failure_seq: int | None) -> None:
        self.failed = True
        if self.resources is not None:
            self.resources.failed = True
        if failure_seq is None:
            self._prefill_failed_from_seq = 0
            return
        prev = getattr(self, "_prefill_failed_from_seq", None)
        if prev is None or failure_seq < prev:
            self._prefill_failed_from_seq = failure_seq

    def _prefill_failed_before_reclaim_locked(self, dispatch_seq: int) -> bool:
        if self.resources is None:
            return True
        if not (self.failed or self.resources.failed):
            return False
        failed_from = getattr(self, "_prefill_failed_from_seq", None)
        if failed_from is None or dispatch_seq <= 0:
            return True
        return failed_from <= dispatch_seq

    def dispatch_prepared_prefill(
        self, model, batch, prepared: V41PreparedPrefill,
    ) -> V41PendingPrefill:
        """Submit a prepared non-terminal V4.1 prefill step asynchronously."""
        with profile_span("v41.V41ModelRunner.dispatch_prepared_prefill", cat="v41.host", level="verbose"):
            if not isinstance(prepared, V41PreparedPrefill):
                raise TypeError("dispatch_prepared_prefill requires a V41PreparedPrefill plan")
            if self.resources is None or getattr(self.resources, "_prefill_fwd", None) is None:
                raise MissingCompositeInterface("V4.1 full prefill resources are not initialized")
            self._wait_for_in_flight_decodes()
            with self._prefill_cond:
                ledger = self._request_ledger()
                new_requests = tuple(
                    item[0] for item in prepared.requests if item[0] not in ledger.owners
                )
                can_pipeline = self._can_pipeline_prefill_step(
                    prepared, new_requests, owners=ledger.owners,
                    free_slots=ledger.free,
                    in_flight_ids=frozenset(ledger._in_flight_request_ids()),
                )
                max_in_flight = self._prefill_pipeline_depth() if can_pipeline else 1
                if not can_pipeline or getattr(self.resources, "_step", None) is not None:
                    self._prefill_cond.wait_for(lambda: self._in_flight_prefills == 0)
                else:
                    self._prefill_cond.wait_for(
                        lambda: (
                            self._in_flight_prefills < max_in_flight
                            and prepared.buffer_slot not in self._in_flight_prefill_slots
                            and getattr(self.resources, "_step", None) is None
                        )
                    )
                if self.failed or self.closed:
                    raise RuntimeError("cannot dispatch prefill on a closed or failed runner")
                if prepared.buffer_slot in self._in_flight_prefill_slots:
                    raise RuntimeError(
                        f"V4.1 prefill buffer_slot {prepared.buffer_slot} is already in flight"
                    )
                if not self._in_flight_prefills:
                    self._flush_deferred_resets_locked()
                ledger = self._request_ledger()
                new_requests = tuple(
                    item[0] for item in prepared.requests if item[0] not in ledger.owners
                )
                allow_new_in_flight = False
                if new_requests and self._in_flight_prefills:
                    if self._can_pipeline_prefill_step(
                        prepared, new_requests, owners=ledger.owners,
                        free_slots=ledger.free,
                        in_flight_ids=frozenset(ledger._in_flight_request_ids()),
                    ):
                        allow_new_in_flight = True
                    else:
                        self._prefill_cond.wait_for(lambda: self._in_flight_prefills == 0)
                        if self.failed or self.closed:
                            raise RuntimeError("cannot dispatch prefill on a closed or failed runner")
                        can_pipeline = False
                        max_in_flight = 1
                        self._flush_deferred_resets_locked()
                        ledger = self._request_ledger()
                        new_requests = tuple(
                            item[0] for item in prepared.requests if item[0] not in ledger.owners
                        )
                begin_prefill_kwargs = {
                    "prefix_cache_hits": dict(prepared.prefix_hits),
                    "sampling_params": dict(getattr(batch, "sampling_params", None) or {}),
                    "max_in_flight": max_in_flight,
                }
                if allow_new_in_flight:
                    begin_prefill_kwargs["allow_new_in_flight"] = True
                step = ledger.begin_prefill(
                    prepared.requests,
                    **begin_prefill_kwargs,
                )
                use_slot_buffers = self._can_use_pipelined_prefill_slot(prepared)
                allow_overlap_following = use_slot_buffers and self._prefill_pipeline_depth() >= 2
                use_host_only_reset = (
                    allow_new_in_flight
                    or (
                        bool(new_requests)
                        and self._supports_host_only_prefill_reset()
                        and all(
                            item[2] % 2 == 0
                            for item in prepared.requests
                            if item[0] in new_requests
                        )
                    )
                )
                reset_failed = False
                try:
                    for key in new_requests:
                        try:
                            if use_host_only_reset:
                                self._reset_request_host_only_for_prefill(key, ledger.owners[key])
                            else:
                                self._reset_request(key, ledger.owners[key])
                        except BaseException:
                            reset_failed = True
                            raise
                    pre_staged = self._prefill_slots_match(step, prepared)
                    begin_kwargs = {
                        "prefill_slot": prepared.buffer_slot,
                        "pre_staged": pre_staged,
                    }
                    if use_slot_buffers or bool(step.sampling_params):
                        begin_kwargs["allow_pipelined_prefill"] = True
                    if bool(new_requests) and all(
                        req.prompt_length >= 128 for req in step.requests if req.starts_prefill
                    ):
                        begin_kwargs["skip_draft_slot_clear"] = True
                    if pre_staged and prepared.engram_commits is not None:
                        begin_kwargs["engram_commits"] = prepared.engram_commits
                    self.resources.begin_step(
                        prepared.embeddings, step, **begin_kwargs,
                    )
                except BaseException as exc:
                    self._clear_prefill_active_step(prepared.buffer_slot)
                    if reset_failed or isinstance(exc, ExecutorFatalError):
                        getattr(self, "_engram_preview_tails", {}).clear()
                        failure_seq = getattr(self, "_prefill_dispatch_seq", 0) + 1
                        self._prefill_dispatch_seq = failure_seq
                        self._mark_prefill_failure_locked(failure_seq)
                        try:
                            ledger.abort(
                                step,
                                self._reset_request,
                                defer_reset=True,
                            )
                        except Exception:
                            ledger.poisoned = True
                        if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                            raise ExecutorFatalError(f"V4.1 prefill dispatch failed: {exc}") from exc
                        raise
                    preview_tails = getattr(self, "_engram_preview_tails", None)
                    if preview_tails is not None:
                        for req in step.requests:
                            preview_tails.pop(req.request_id, None)
                    try:
                        ledger.cancel_unsubmitted(step, new_requests=new_requests)
                    except Exception:
                        getattr(self, "_engram_preview_tails", {}).clear()
                        failure_seq = getattr(self, "_prefill_dispatch_seq", 0) + 1
                        self._prefill_dispatch_seq = failure_seq
                        self._mark_prefill_failure_locked(failure_seq)
                        ledger.poisoned = True
                        raise ExecutorFatalError(
                            f"V4.1 prefill pre-submit rollback failed: {exc}"
                        ) from exc
                    raise
                dispatch_seq = getattr(self, "_prefill_dispatch_seq", 0) + 1
                self._prefill_dispatch_seq = dispatch_seq
                self._in_flight_prefill_slots.add(prepared.buffer_slot)
                self._in_flight_prefills += 1
            try:
                handle = self.resources.submit_prefill_fwd(step, buffer_slot=prepared.buffer_slot)
            except BaseException as exc:
                with self._prefill_cond:
                    try:
                        self._in_flight_prefill_slots.discard(prepared.buffer_slot)
                        self._in_flight_prefills -= 1
                        self._clear_prefill_active_step(prepared.buffer_slot)
                        getattr(self, "_engram_preview_tails", {}).clear()
                        self._mark_prefill_failure_locked(dispatch_seq)
                        try:
                            ledger.abort(
                                step,
                                self._reset_request,
                                defer_reset=bool(self._in_flight_prefills),
                            )
                        except Exception:
                            ledger.poisoned = True
                    finally:
                        self._prefill_cond.notify_all()
                if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                    raise ExecutorFatalError(f"V4.1 prefill dispatch failed: {exc}") from exc
                raise
            return V41PendingPrefill(
                prepared=prepared,
                step=step,
                handle=handle,
                model_id=getattr(getattr(model, "config", None), "model_id", None),
                wait_for_scratch=None if allow_overlap_following else self._wait_for_in_flight_prefills,
                dispatch_seq=dispatch_seq,
            )

    def _clear_prefill_active_step(self, buffer_slot: int) -> None:
        if self.resources is None:
            return
        clear_fn = self.resources.clear_active_step
        try:
            clear_fn(prefill_slot=buffer_slot)
        except TypeError:
            clear_fn()

    def reclaim_prepared_prefill(self, pending: V41PendingPrefill) -> PrefillResult:
        """Wait for an in-flight V4.1 prefill handle and commit its ledger progress."""
        with profile_span("v41.V41ModelRunner.reclaim_prepared_prefill", cat="v41.host", level="verbose"):
            if not isinstance(pending, V41PendingPrefill):
                raise TypeError("reclaim_prepared_prefill requires a V41PendingPrefill handle")
            prepared = pending.prepared
            result_error: BaseException | None = None
            try:
                with profile_span("v41.handle.result", cat="v41.host", level="verbose"):
                    pending.handle.result()
            except BaseException as exc:
                result_error = exc
            with self._prefill_cond:
                try:
                    if result_error is not None:
                        raise result_error
                    if self._prefill_failed_before_reclaim_locked(pending.dispatch_seq):
                        raise RuntimeError("V4.1 runner failed before prefill reclaim")
                    if pending.step.sampling_params:
                        result = self.resources.finish_pipelined_prefill(
                            pending.step, buffer_slot=prepared.buffer_slot,
                        )
                    else:
                        result = PrefillResult(
                            last_hidden=None, logits=torch.empty((0, 0), dtype=torch.float32),
                        )
                    self._clear_prefill_active_step(prepared.buffer_slot)
                    self.ledger.commit(pending.step)
                    if (
                        self.runtime.num_speculative_tokens > 0
                        and not getattr(self, "_pd_prefill_role", False)
                        and any(pending.step.terminal_prefill)
                    ):
                        pending_fin = getattr(self, "_pending_prefill_finalizations", None)
                        if pending_fin is None:
                            pending_fin = set()
                            self._pending_prefill_finalizations = pending_fin
                        for req, is_terminal in zip(
                            pending.step.requests, pending.step.terminal_prefill,
                        ):
                            if is_terminal:
                                pending_fin.add(req.request_id)
                    return result
                except BaseException as exc:
                    self._clear_prefill_active_step(prepared.buffer_slot)
                    getattr(self, "_engram_preview_tails", {}).clear()
                    self._mark_prefill_failure_locked(
                        pending.dispatch_seq if pending.dispatch_seq > 0 else None,
                    )
                    if self.ledger is not None:
                        try:
                            self.ledger.abort(
                                pending.step,
                                self._reset_request,
                                defer_reset=(self._in_flight_prefills > 1),
                            )
                        except Exception:
                            self.ledger.poisoned = True
                    if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                        raise ExecutorFatalError(f"V4.1 prefill reclaim failed: {exc}") from exc
                    raise
                finally:
                    self._in_flight_prefill_slots.discard(prepared.buffer_slot)
                    self._in_flight_prefills -= 1
                    self._prefill_cond.notify_all()

    def run_prefill_in_slot(
        self, model, batch, *, buffer_slot: int = 0, prepared: V41PreparedPrefill | None = None,
    ) -> PrefillResult:
        """Run a terminal (or fallback) prefill step reusing an already-staged slot."""
        if prepared is None:
            return self.run_prefill(model, batch)
        with profile_span("v41.V41ModelRunner.run_prefill_in_slot", cat="v41.host", level="verbose"):
            self._wait_for_in_flight_decodes()
            cond = getattr(self, "_prefill_cond", None)
            lock_ctx = cond if cond is not None else self._lock
            with lock_ctx:
                if cond is not None:
                    cond.wait_for(lambda: getattr(self, "_in_flight_prefills", 0) == 0)
                self._flush_deferred_resets_locked()
                ledger = self._request_ledger()
                new_requests = tuple(
                    item[0] for item in prepared.requests if item[0] not in ledger.owners
                )
                step = ledger.begin_prefill(
                    prepared.requests,
                    prefix_cache_hits=dict(prepared.prefix_hits),
                    sampling_params=batch.sampling_params,
                )
                try:
                    for key in new_requests:
                        self._reset_request(key, ledger.owners[key])
                    pre_staged = self._prefill_slots_match(step, prepared)
                    begin_kwargs = {
                        "prefill_slot": prepared.buffer_slot,
                        "pre_staged": pre_staged,
                    }
                    if pre_staged and prepared.engram_commits is not None:
                        begin_kwargs["engram_commits"] = prepared.engram_commits
                    self.resources.begin_step(
                        prepared.embeddings, step, **begin_kwargs,
                    )
                except Exception as exc:
                    if isinstance(exc, ExecutorFatalError):
                        self.failed = ledger.poisoned = True
                        raise
                    try:
                        with profile_span("v41.wait", cat="v41.host", level="verbose"):
                            self.bindings.wait(self.resources)
                    except Exception:
                        self.failed = True
                        ledger.poisoned = True
                        raise
                    ledger.abort(step, self._reset_request)
                    raise
                if hasattr(self, "_in_flight_prefill_slots"):
                    self._in_flight_prefill_slots.add(prepared.buffer_slot)
                if hasattr(self, "_in_flight_prefills"):
                    self._in_flight_prefills += 1
            run_error: BaseException | None = None
            result: PrefillResult | None = None
            try:
                state = self.resources.run_prefill_fwd(step)
                result = self._finish_step(state, step)
                with profile_span("v41.wait", cat="v41.host", level="verbose"):
                    self.bindings.wait(self.resources)
            except BaseException as exc:
                run_error = exc
            with lock_ctx:
                try:
                    if run_error is not None:
                        if isinstance(run_error, ExecutorFatalError) or not isinstance(run_error, Exception):
                            self.failed = ledger.poisoned = True
                            raise run_error
                        try:
                            with profile_span("v41.wait", cat="v41.host", level="verbose"):
                                self.bindings.wait(self.resources)
                        except Exception:
                            self.failed = True
                            ledger.poisoned = True
                            raise
                        ledger.abort(step, self._reset_request)
                        raise run_error
                    ledger.commit(step)
                    assert result is not None
                    return result
                finally:
                    if hasattr(self, "_in_flight_prefill_slots"):
                        self._in_flight_prefill_slots.discard(prepared.buffer_slot)
                    if hasattr(self, "_in_flight_prefills"):
                        self._in_flight_prefills -= 1
                    if cond is not None:
                        cond.notify_all()

    def _run_transaction(self, step, embeddings, *, initialize_requests=()):
        try:
            for key in initialize_requests:
                self._reset_request(key, self.ledger.owners[key])
            result = self._execute_step(step, embeddings)
            self.ledger.commit(step)
            return result
        except Exception as exc:
            if isinstance(exc, ExecutorFatalError):
                self.failed = self.ledger.poisoned = True
                raise
            self.ledger.abort(step, self._reset_request)
            raise

    def _rank_plans(self):
        if self._plans is None:
            self._plans = tuple(self.plan.for_rank(rank) for rank in range(self.plan.placement.ep_size))
        return self._plans

    def lookup_embeddings(self, token_ids):
        # A complete TP vocabulary exists in each DP group; read it once on host.
        with profile_span('v41.V41ModelRunner.lookup_embeddings', cat='v41.host', level='verbose'):
            plans = self._rank_plans()[:self.plan.placement.tp_size]
            return lookup_token_embeddings([plan.weights for plan in plans], token_ids)

    def _check_state(self, state, *, require_pre_mix=True):
        if not isinstance(state, LayerState) or state.residual is None or (require_pre_mix and state.pre_mix is None):
            raise ValueError(
                "composite must return both residual and delayed pre_mix"
                if require_pre_mix else "prefill composite must return residual hidden_states"
            )
        if state.layout != self.bindings.output_layout:
            raise ValueError("composite output token layout differs from the next layer input")
        return state

    def _run_layers(self, step, embeddings):
        with profile_span('v41.V41ModelRunner._run_layers', cat='v41.host', level='verbose'):
            config = self.plan.weights.config
            use_device_emb = (
                step.phase == "prefill"
                and embeddings is None
                and self.supports_device_embedding
            )
            if not use_device_emb:
                if embeddings is None:
                    embeddings = self.lookup_embeddings(torch.tensor(step.token_ids, dtype=torch.int64))
                if (not isinstance(embeddings, torch.Tensor) or embeddings.device.type != "cpu"
                        or embeddings.dtype != torch.bfloat16
                        or tuple(embeddings.shape) != (len(step.token_ids), config.hidden_size)):
                    raise ValueError("input embeddings must be packed CPU BF16 [active_tokens, hidden_size]")
            inputs = self.bindings.initialize(embeddings, step, self.resources)
            if step.phase == "prefill":
                state = self.bindings.prefill_backbone(step, self.resources)
            else:
                state = self.bindings.decode_backbone(inputs, step, self.resources)
            return self._check_state(state, require_pre_mix=(step.phase != "prefill"))

    def _execute_step(self, step, embeddings):
        state = self._run_layers(step, embeddings)
        return self._finish_step(state, step)

    def _finish_step(self, state, step):
        with profile_span('v41.V41ModelRunner._finish_step', cat='v41.host', level='verbose'):
            output = self.bindings.output(state, step, self.resources)
            if isinstance(output, DecodeResult):
                return output
            if (isinstance(output, PrefillResult) and output.logits is None
                    and output.sampled_token_ids is not None):
                return output
            logits = output.logits if isinstance(output, PrefillResult) else output
            shape = (len(step.requests), self.plan.weights.config.vocab_size)
            if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                    or tuple(logits.shape) != shape or logits.dtype not in (
                        torch.float32, torch.bfloat16, torch.float16)):
                raise ValueError("output composite must return CPU logits [requests, vocabulary] in request order")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("output composite returned non-finite logits")
            # Shared workers may sample after the next dispatch reuses device output
            # scratch. Keep returned host logits independent of adapter-owned buffers.
            with profile_span("v41.logits.clone", cat="v41.host", level="verbose"):
                owned_logits = logits.detach().clone()
            if step.phase == "prefill":
                if isinstance(output, PrefillResult):
                    return replace(output, logits=owned_logits)
                return PrefillResult(last_hidden=None, logits=owned_logits)
            return DecodeResult(hidden_states=None, logits=owned_logits)

    def run_decode(self, model, batch):
        with profile_span('v41.V41ModelRunner.run_decode', cat='v41.host', level='verbose'):
            self._wait_for_in_flight_prefills()
            self._wait_for_in_flight_decodes()
            with self._lock:
                self._flush_deferred_resets_locked()
                ledger = self._request_ledger()
                requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
                sampling = {}
                if (self.runtime.num_speculative_tokens == 0 and batch.allow_device_greedy_sampling
                        and not batch.stop_token_masks and not batch.constraint_states):
                    params = batch.sampling_params or (SamplingParams(temperature=0.0, top_p=1.0),) * len(requests)
                    sampling = dict(zip(batch.request_ids, params, strict=True))
                step = ledger.begin_decode(requests, sampling_params=sampling)
                return self._run_transaction(step, batch.hidden_states)

    def can_defer_finished_release(self, finished_request_ids, batch) -> bool:
        """Return whether finished requests share no conflicting KV pages with ``batch``."""
        with self._lock:
            ledger = self.ledger
            if ledger is None:
                return True
            finished_set = set(finished_request_ids)
            live_finished = [rid for rid in finished_set if rid in ledger.owners]
            if not live_finished:
                return True
            if (
                len(batch.cache_partitions) != len(batch.request_ids)
                or len(batch.block_ids_by_group) != len(batch.request_ids)
            ):
                return False
            finished_pages: set[tuple[int, str, int]] = set()
            for rid in live_finished:
                owner = ledger.owners[rid]
                for group, pages in owner.pages.items():
                    for page in pages:
                        finished_pages.add((owner.partition, group, page))
            for step in ledger._in_flight:
                for req in step.requests:
                    if req.request_id in finished_set:
                        for group, pages in req.pages.items():
                            for page in pages:
                                finished_pages.add((req.partition, group, page))
            if not finished_pages:
                return True
            sliding_groups = ledger.sliding_groups
            for req_id, partition, group_pages in zip(
                batch.request_ids, batch.cache_partitions, batch.block_ids_by_group
            ):
                if partition is None or not isinstance(group_pages, Mapping):
                    return False
                owner = ledger.owners.get(req_id)
                latest_pages = None if owner is None else ledger._latest_pages(req_id, owner)
                for group, pages in group_pages.items():
                    if group in sliding_groups:
                        check_pages = pages
                    else:
                        prev_len = 0 if latest_pages is None else len(latest_pages.get(group, ()))
                        check_pages = pages[prev_len:]
                    for page in check_pages:
                        if (partition, group, page) in finished_pages:
                            return False
            return True

    def release_finished_requests(self, request_ids):
        with self._prefill_cond:
            pending_fin = getattr(self, "_pending_prefill_finalizations", None)
            if pending_fin:
                removed = False
                for rid in request_ids:
                    if rid in pending_fin:
                        pending_fin.discard(rid)
                        removed = True
                if removed:
                    self._prefill_cond.notify_all()
            if getattr(self, "_in_flight_prefills", 0) > 0:
                if self.ledger is None:
                    return
                live_targets = [rid for rid in dict.fromkeys(request_ids) if rid in self.ledger.owners]
                preview_tails = getattr(self, "_engram_preview_tails", None)
                if preview_tails is not None:
                    for rid in request_ids:
                        preview_tails.pop(rid, None)
                if not live_targets:
                    return
                while any(rid in self.ledger._in_flight_request_ids() for rid in live_targets):
                    self._prefill_cond.wait()
                live_targets = [rid for rid in live_targets if rid in self.ledger.owners]
                if not live_targets:
                    return
                if getattr(self, "_in_flight_prefills", 0) > 0:
                    if self._supports_host_only_prefill_reset():
                        self.ledger.release(
                            live_targets,
                            self._reset_request_host_only_for_prefill,
                            insert_front=True,
                        )
                        bounds = getattr(self, "_committed_upper_bounds", None)
                        if bounds is not None:
                            for rid in live_targets:
                                bounds.pop(rid, None)
                        return
                    self._prefill_cond.wait_for(lambda: getattr(self, "_in_flight_prefills", 0) == 0)
        with self._decode_cond:
            if self.ledger is None:
                return
            live_targets = [rid for rid in dict.fromkeys(request_ids) if rid in self.ledger.owners]
            preview_tails = getattr(self, "_engram_preview_tails", None)
            if preview_tails is not None:
                for rid in request_ids:
                    preview_tails.pop(rid, None)
            if not live_targets:
                if self._in_flight_decodes == 0:
                    self._flush_deferred_resets_locked()
                return
            # Wait only for in-flight decode steps that actually reference the finishing requests.
            while any(rid in self.ledger._in_flight_request_ids() for rid in live_targets):
                self._decode_cond.wait()
            live_targets = [rid for rid in live_targets if rid in self.ledger.owners]
            bounds = getattr(self, "_committed_upper_bounds", None)
            if not live_targets:
                if self._in_flight_decodes == 0:
                    self._flush_deferred_resets_locked()
                return
            if self._supports_host_only_pd_decode_reset():
                self.ledger.release(
                    live_targets,
                    self._reset_request_host_only_for_pd_decode,
                )
                if bounds is not None:
                    for rid in live_targets:
                        bounds.pop(rid, None)
                self._decode_cond.notify_all()
                return
            if self._in_flight_decodes > 0:
                # Unrelated decode steps are still in flight: detach KV page ownership and
                # Engram host history immediately so ZOS overlap continues unbroken, and
                # quarantine the device state slots until the next idle/prefill boundary.
                detached = self.ledger.detach_for_deferred_reset(live_targets)
                deferred = getattr(self, "_deferred_resets", None)
                if deferred is None:
                    deferred = []
                    self._deferred_resets = deferred
                for key, owner in detached:
                    if self.resources is not None:
                        self.resources.release_request(key)
                    deferred.append((key, owner))
                if bounds is not None:
                    for rid in live_targets:
                        bounds.pop(rid, None)
                return
            waited = self._flush_deferred_resets_locked()
            if not waited:
                try:
                    with profile_span("v41.wait", cat="v41.host", level="verbose"):
                        self.bindings.wait(self.resources)
                except Exception as exc:
                    self.failed = True
                    if self.resources is not None:
                        self.resources.failed = True
                    self.ledger.poisoned = True
                    if not isinstance(exc, ExecutorFatalError):
                        raise ExecutorFatalError(f"V4.1 release wait failed: {exc}") from exc
                    raise
            self.ledger.release(live_targets, self._reset_request)
            if bounds is not None:
                for rid in live_targets:
                    bounds.pop(rid, None)
            self._decode_cond.notify_all()

    def finalize_prefill(
        self, request_ids, sampled_token_ids, sampling_params=None, *, defer_device_copy: bool = True,
    ):
        """Initialize proposal-first DSpark slot state from prefill anchors without L3 dispatch."""
        del defer_device_copy
        if self.runtime.num_speculative_tokens == 0:
            return
        if self.runtime.num_speculative_tokens != self._draft_tokens:
            raise ValueError(
                f"V4.1 DSpark requires num_speculative_tokens={self._draft_tokens}"
            )
        if len(request_ids) != len(sampled_token_ids):
            raise ValueError("DSpark prefill finalization request and token counts must match")
        cond = getattr(self, "_prefill_cond", None)
        lock_ctx = cond if cond is not None else self._lock
        with lock_ctx:
            try:
                if self.resources is None or not hasattr(self.resources, "initialize_dspark_prefill"):
                    raise MissingCompositeInterface("V4.1 resources do not expose DSpark prefill initialization")
                ledger = self._request_ledger()
                self.resources.initialize_dspark_prefill(
                    ledger,
                    tuple(request_ids),
                    tuple(int(token) for token in sampled_token_ids),
                )
            finally:
                pending_fin = getattr(self, "_pending_prefill_finalizations", None)
                if pending_fin:
                    for rid in request_ids:
                        pending_fin.discard(rid)
                if cond is not None:
                    cond.notify_all()

    @staticmethod
    def _dspark_decode_owner(ledger, key):
        owner = ledger.owners.get(key)
        if owner is None or owner.length < owner.prompt_length:
            raise ValueError("decode requires a completed prefill for the same request")
        if owner.anchor_token is None:
            raise ValueError(f"DSpark decode requires finalize_prefill for request {key!r}")
        return owner

    def _resolve_prepared_decode_plan(
        self,
        ledger: RequestLedger,
        prepared: V41PreparedDecode,
        *,
        optimistic: bool,
    ) -> tuple[
        tuple[tuple[str, int, int, int, Mapping[str, tuple[int, ...]]], ...],
        Mapping[str, tuple[int, ...]],
    ]:
        """Rebase an optimistically prepared plan if a predecessor already committed."""
        rebased_requests = []
        rebased_drafts: dict[str, tuple[int, ...]] = {}
        ends = []
        changed = False
        for key, partition, start, token, pages in prepared.requests:
            owner = self._dspark_decode_owner(ledger, key)
            if type(start) is not int or owner.partition != partition:
                raise ValueError("decode must continue at the committed position and DP partition")
            max_advance = ledger._in_flight_max_advance(key) if optimistic else 0
            min_advance = ledger._in_flight_min_advance(key) if optimistic else 0
            if owner.length <= start <= owner.length + max_advance:
                effective_start = start
            # Both slots can be prepared before the first round is dispatched.
            # Reclaim may therefore publish its bound after this ticket was built.
            elif owner.length + max_advance < start <= max(
                prepared.predecessor_upper_bounds.get(key, owner.length),
                self._committed_upper_bounds.get(key, owner.length),
            ):
                effective_start = owner.length + max_advance
                changed = True
            else:
                raise ValueError("decode must continue at the committed position and DP partition")
            min_anchor = owner.length + min_advance
            count = (
                self.runtime.num_speculative_tokens
                if min_anchor + self.runtime.num_speculative_tokens < ledger.max_seq_len
                else 0
            )
            drafts = (0,) * count
            if drafts != prepared.planned_drafts.get(key):
                changed = True
            rebased_drafts[key] = drafts
            rebased_requests.append((key, partition, effective_start, token, pages))
            ends.append(min(ledger.max_seq_len, effective_start + 1 + count))
        if not changed:
            return prepared.requests, prepared.planned_drafts
        # Pages were already validated in prepare_decode; only recheck extent
        # coverage against the rebased ends using the exact validated tables.
        rebased_pages = [pages for _, _, _, _, pages in rebased_requests]
        validate_page_tables(
            rebased_pages,
            [partition for _, partition, _, _, _ in rebased_requests],
            ends,
            self.bindings.cache_groups,
            defer_ownership=True,
            previous_pages=rebased_pages,
            trust_int_pages=True,
        )
        return tuple(rebased_requests), MappingProxyType(rebased_drafts)

    def _prepare_dspark_decode_accepts_owner_states(self, prepare_fn) -> bool:
        """Check once per callable whether ``prepare_dspark_decode`` accepts snapshot args."""
        cache = getattr(self, "_prepare_dspark_sig_cache", None)
        if cache is None:
            cache = {}
            self._prepare_dspark_sig_cache = cache
        key = getattr(prepare_fn, "__func__", prepare_fn)
        accepted = cache.get(key)
        if accepted is None:
            try:
                params = inspect.signature(prepare_fn).parameters
                accepted = (
                    ("owner_states" in params and "max_seq_len" in params)
                    or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
                )
            except (TypeError, ValueError):
                accepted = False
            cache[key] = accepted
        return accepted

    def _record_committed_upper_bounds(
        self, step: ForwardStep, accepted_counts: Sequence[int], prev_lengths: Mapping[str, int],
    ) -> None:
        bounds = getattr(self, "_committed_upper_bounds", None)
        if bounds is None:
            self._committed_upper_bounds = bounds = {}
        for req, count in zip(step.requests, accepted_counts, strict=True):
            if count < len(req.token_ids):
                bounds[req.request_id] = prev_lengths[req.request_id] + len(req.token_ids)
            else:
                bounds.pop(req.request_id, None)

    def _clear_committed_upper_bounds(self, step: ForwardStep) -> None:
        bounds = getattr(self, "_committed_upper_bounds", None)
        if bounds is not None:
            for req in step.requests:
                bounds.pop(req.request_id, None)

    def prepare_decode(self, model, batch, *, buffer_slot: int = 0) -> V41PreparedDecode:
        """Prepare one V4.1 DSpark decode step into a ping-pong Host buffer slot."""
        with profile_span("v41.V41ModelRunner.prepare_decode", cat="v41.host", level="verbose"):
            if self.runtime.num_speculative_tokens != self._draft_tokens:
                raise ValueError(
                    f"V4.1 prepared decode requires num_speculative_tokens={self._draft_tokens}"
                )
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            raw_requests = decode_requests(
                batch, model.config, self.runtime, self.bindings.cache_groups,
                validate_pages=False,
            )
            cond = getattr(self, "_prefill_cond", None)
            lock_ctx = cond if cond is not None else self._lock
            with lock_ctx:
                if cond is not None:
                    while not self.failed and not self.closed:
                        pending_fin = getattr(self, "_pending_prefill_finalizations", None)
                        has_pending_fin = bool(
                            pending_fin and any(key in pending_fin for key, _, _, _, _ in raw_requests)
                        )
                        if getattr(self, "_in_flight_prefills", 0) == 0 and not has_pending_fin:
                            break
                        ledger = self._request_ledger()
                        needs_prefill = any(
                            (owner := ledger.owners.get(key)) is None
                            or owner.length < owner.prompt_length
                            or owner.anchor_token is None
                            for key, _, _, _, _ in raw_requests
                        )
                        if not needs_prefill:
                            break
                        cond.wait()
                if buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(
                        f"DSpark decode buffer_slot {buffer_slot} is still in flight"
                    )
                ledger = self._request_ledger()
                planned_drafts = {}
                predecessor_upper_bounds: dict[str, int] = {}
                committed_bounds = getattr(self, "_committed_upper_bounds", {})
                ends = []
                previous_pages = []
                owner_states = {}
                max_seq_len = ledger.max_seq_len
                in_flight_latest = {}
                for step in ledger._in_flight:
                    for req in step.requests:
                        in_flight_latest[req.request_id] = req.pages
                for key, _, start, _, _ in raw_requests:
                    owner = self._dspark_decode_owner(ledger, key)
                    previous_pages.append(in_flight_latest.get(key, owner.pages))
                    owner_states[key] = (
                        owner.slot,
                        owner.generation,
                        owner.length,
                        owner.anchor_token,
                    )
                    max_advance = ledger._in_flight_max_advance(key)
                    upper_bound = max(
                        owner.length + max_advance,
                        committed_bounds.get(key, owner.length),
                    )
                    if upper_bound > owner.length:
                        predecessor_upper_bounds[key] = upper_bound
                    min_anchor = owner.length + ledger._in_flight_min_advance(key)
                    count = (self.runtime.num_speculative_tokens
                             if min_anchor + self.runtime.num_speculative_tokens < max_seq_len else 0)
                    planned_drafts[key] = (0,) * count
                    ends.append(min(max_seq_len, start + 1 + count))
            with profile_span("v41.validate_page_tables", cat="v41.host", level="verbose"):
                validated_pages = validate_page_tables(
                    batch.block_ids_by_group, batch.cache_partitions,
                    ends,
                    self.bindings.cache_groups,
                    defer_ownership=True,
                    previous_pages=previous_pages,
                    trust_int_pages=True,
                )
            requests = tuple(
                (key, partition, start, token, pages)
                for (key, partition, start, token, _), pages in zip(raw_requests, validated_pages)
            )
            prepare_fn = self.resources.prepare_dspark_decode
            if self._prepare_dspark_decode_accepts_owner_states(prepare_fn):
                ranks, rows, bound_args = prepare_fn(
                    model=model, batch=batch, buffer_slot=buffer_slot, async_mode=True,
                    owner_states=owner_states, max_seq_len=max_seq_len,
                )
            else:
                with self._lock:
                    ranks, rows, bound_args = prepare_fn(
                        model=model, batch=batch, buffer_slot=buffer_slot, async_mode=True,
                    )
            return V41PreparedDecode(
                buffer_slot=buffer_slot,
                request_ids=tuple(batch.request_ids),
                requests=requests,
                planned_drafts=MappingProxyType(planned_drafts),
                request_ranks=ranks,
                request_rows=rows,
                bound_args=bound_args,
                optimistic=True,
                predecessor_upper_bounds=MappingProxyType(predecessor_upper_bounds),
            )

    def dispatch_prepared_decode(self, model, batch, prepared: V41PreparedDecode) -> V41PendingDecode:
        """Submit a prepared V4.1 DSpark decode step asynchronously without blocking."""
        with profile_span("v41.V41ModelRunner.dispatch_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(prepared, V41PreparedDecode):
                raise TypeError("dispatch_prepared_decode requires a V41PreparedDecode plan")
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            self._wait_for_in_flight_prefills()
            with self._decode_cond:
                if self.failed or self.closed:
                    raise RuntimeError("cannot dispatch decode on a closed or failed runner")
                if prepared.buffer_slot in self._in_flight_decode_slots:
                    raise RuntimeError(
                        f"DSpark decode buffer_slot {prepared.buffer_slot} is already in flight"
                    )
                ledger = self._request_ledger()
                dspark_buffers = getattr(self.resources, "dspark_buffers", None)
                in_flight_slots: set[tuple[int, int]] = set()
                if dspark_buffers is not None:
                    in_flight_slots = {
                        (owner.partition, owner.slot)
                        for req_id in ledger._in_flight_request_ids()
                        if (owner := ledger.owners.get(req_id)) is not None
                    }
                    batch_slots = {
                        (owner.partition, owner.slot)
                        for req_id in prepared.request_ids
                        if (owner := ledger.owners.get(req_id)) is not None
                    }
                    if dspark_buffers.has_dirty_slots() and (
                        dspark_buffers._dirty_slots & batch_slots & in_flight_slots
                    ):
                        while self._in_flight_decodes > 0:
                            self._decode_cond.wait()
                        if self.failed or self.closed:
                            raise RuntimeError("cannot dispatch decode on a closed or failed runner")
                        if getattr(self, "_deferred_resets", None):
                            self._flush_deferred_resets_locked()
                        in_flight_slots = set()
                with profile_span("v41.ledger.begin_decode", cat="v41.host", level="verbose"):
                    requests, planned_drafts = self._resolve_prepared_decode_plan(
                        ledger, prepared, optimistic=prepared.optimistic,
                    )
                    max_in_flight = len(self.resources.dspark_host_resources.decode_slots)
                    step = ledger.begin_decode(
                        requests,
                        drafts=planned_drafts,
                        max_in_flight=max_in_flight,
                        optimistic=prepared.optimistic,
                    )
                    if dspark_buffers is not None:
                        slot_buffers = self.resources.dspark_host_resources.decode_slot(prepared.buffer_slot)
                        dspark_buffers.stage_dirty_slots_into(slot_buffers, exclude=in_flight_slots)
                self._in_flight_decode_slots.add(prepared.buffer_slot)
                self._in_flight_decodes += 1
            try:
                handle = self.resources.submit_dspark_decode(prepared.bound_args)
            except BaseException as exc:
                with self._decode_cond:
                    self._in_flight_decode_slots.discard(prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()
                    self.failed = True
                    if self.resources is not None:
                        self.resources.failed = True
                    self._clear_committed_upper_bounds(step)
                    try:
                        ledger.abort(step, self._reset_request)
                    except Exception:
                        ledger.poisoned = True
                if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                    raise ExecutorFatalError(f"V4.1 DSpark decode dispatch failed: {exc}") from exc
                raise
            return V41PendingDecode(
                prepared=prepared,
                step=step,
                handle=handle,
                model_id=getattr(getattr(model, "config", None), "model_id", None),
            )

    def reclaim_prepared_decode(self, pending: V41PendingDecode) -> DecodeResult:
        """Wait for an in-flight V4.1 DSpark decode handle, consume outputs, and commit."""
        with profile_span("v41.V41ModelRunner.reclaim_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(pending, V41PendingDecode):
                raise TypeError("reclaim_prepared_decode requires a V41PendingDecode handle")
            prepared = pending.prepared
            result_error: BaseException | None = None
            try:
                with profile_span("v41.handle.result", cat="v41.host", level="verbose"):
                    pending.handle.result()
            except BaseException as exc:
                result_error = exc
            with self._decode_cond:
                try:
                    if result_error is not None:
                        raise result_error
                    if self.failed or self.resources is None or self.resources.failed:
                        raise RuntimeError("V4.1 runner failed before reclaim")
                    prev_lengths = {
                        req.request_id: self.ledger.owners[req.request_id].length
                        for req in pending.step.requests
                    }
                    result = self.resources.consume_dspark_decode_outputs(
                        prepared.request_ids,
                        prepared.request_ranks,
                        prepared.request_rows,
                        buffer_slot=prepared.buffer_slot,
                        validate_counts=lambda counts: self.ledger.validate_commit(
                            pending.step, accepted_counts=counts,
                        ),
                    )
                    accepted_counts = [len(tokens) for tokens in result.accepted_token_ids]
                    self.ledger.commit(
                        pending.step,
                        accepted_counts=accepted_counts,
                    )
                    self._record_committed_upper_bounds(pending.step, accepted_counts, prev_lengths)
                    return result
                except BaseException as exc:
                    self.failed = True
                    if self.resources is not None:
                        self.resources.failed = True
                    self._clear_committed_upper_bounds(pending.step)
                    if self.ledger is not None:
                        try:
                            self.ledger.abort(pending.step, self._reset_request)
                        except Exception:
                            self.ledger.poisoned = True
                    if isinstance(exc, Exception) and not isinstance(exc, ExecutorFatalError):
                        raise ExecutorFatalError(f"V4.1 DSpark decode reclaim failed: {exc}") from exc
                    raise
                finally:
                    self._in_flight_decode_slots.discard(prepared.buffer_slot)
                    self._in_flight_decodes -= 1
                    self._decode_cond.notify_all()

    def run_prepared_decode(self, model, batch, prepared: V41PreparedDecode) -> DecodeResult:
        """Synchronous fallback for executing a prepared V4.1 DSpark decode step."""
        with profile_span("v41.V41ModelRunner.run_prepared_decode", cat="v41.host", level="verbose"):
            if not isinstance(prepared, V41PreparedDecode):
                raise TypeError("run_prepared_decode requires a V41PreparedDecode plan")
            if self.resources is None:
                raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
            self._wait_for_in_flight_decodes()
            with self._lock:
                self._flush_deferred_resets_locked()
                ledger = self._request_ledger()
                requests, planned_drafts = self._resolve_prepared_decode_plan(
                    ledger, prepared, optimistic=False,
                )
                step = ledger.begin_decode(
                    requests,
                    drafts=planned_drafts,
                    max_in_flight=1,
                    optimistic=False,
                )
                staged_slots: tuple[tuple[int, int], ...] = ()
                try:
                    prev_lengths = {
                        req.request_id: ledger.owners[req.request_id].length
                        for req in step.requests
                    }
                    if (
                        getattr(self.resources, "dspark_buffers", None) is not None
                        and getattr(self.resources, "dspark_host_resources", None) is not None
                    ):
                        staged_slots = self.resources.dspark_buffers.stage_dirty_slots_into(
                            self.resources.dspark_host_resources.decode_slot(prepared.buffer_slot)
                        )
                    self.resources.run_dspark_decode_bound(prepared.bound_args)
                    result = self.resources.consume_dspark_decode_outputs(
                        prepared.request_ids,
                        prepared.request_ranks,
                        prepared.request_rows,
                        buffer_slot=prepared.buffer_slot,
                        validate_counts=lambda counts: ledger.validate_commit(
                            step, accepted_counts=counts,
                        ),
                    )
                    with profile_span("v41.wait", cat="v41.host", level="verbose"):
                        self.bindings.wait(self.resources)
                    accepted_counts = [len(tokens) for tokens in result.accepted_token_ids]
                    ledger.commit(
                        step,
                        accepted_counts=accepted_counts,
                    )
                    self._record_committed_upper_bounds(step, accepted_counts, prev_lengths)
                    return result
                except Exception:
                    self._clear_committed_upper_bounds(step)
                    if (
                        staged_slots
                        and not self.failed
                        and getattr(self.resources, "dspark_buffers", None) is not None
                    ):
                        self.resources.dspark_buffers.restore_dirty_slots(staged_slots)
                    try:
                        with profile_span("v41.wait", cat="v41.host", level="verbose"):
                            self.bindings.wait(self.resources)
                    except Exception:
                        self.failed = ledger.poisoned = True
                        raise
                    ledger.abort(step, self._reset_request)
                    raise

    def run_dspark_decode_batch(self, model, batch):
        """Lower and execute one DSpark round within its request transaction."""
        if self.resources is None:
            raise MissingCompositeInterface("V4.1 DSpark resources are not initialized")
        with self._decode_cond:
            while self._in_flight_decodes:
                self._decode_cond.wait()
            self._flush_deferred_resets_locked()
            ledger = self._request_ledger()
            requests = decode_requests(batch, model.config, self.runtime, self.bindings.cache_groups)
            planned_drafts = {}
            for key, _, start, _, _ in requests:
                self._dspark_decode_owner(ledger, key)
                count = (self.runtime.num_speculative_tokens
                         if start + self.runtime.num_speculative_tokens < ledger.max_seq_len else 0)
                planned_drafts[key] = (0,) * count
            validate_page_tables(
                batch.block_ids_by_group, batch.cache_partitions,
                [start + 1 + len(planned_drafts[key]) for key, _, start, _, _ in requests],
                self.bindings.cache_groups,
                defer_ownership=True,
            )
            step = ledger.begin_decode(requests, drafts=planned_drafts)
            try:
                dispatch = self.resources.dspark_lowering_provider.lower_decode(model=model, batch=batch)
                if tuple(dispatch.request_ids) != tuple(request.request_id for request in step.requests):
                    raise ValueError("DSpark decode requires its matching request transaction")
                result = self.resources.run_dspark_decode(dispatch.request_ids, dispatch.lowered)
                ledger.commit(step, accepted_counts=[len(tokens) for tokens in result.accepted_token_ids])
                return result
            except Exception as exc:
                if isinstance(exc, ExecutorFatalError):
                    self.failed = ledger.poisoned = True
                    raise
                ledger.abort(step, self._reset_request)
                raise


_MOE_TOKENS_DEPENDENT_MODULES = (
    "gate",
    "hc",
    "expert_routed",
    "expert_shared",
    "mega_moe",
    "decode_moe",
    "dspark_attn",
    "dspark_drafter",
    "prefill_moe",
    "prefill_layer",
    "prefill_fwd",
)


def compile_prefill_fwd(compiler, lib_root, topology, *, dspark=False):
    """Compile the lib's complete CED prefill at the serving row capacity."""
    max_requests = topology.decode_batch
    decode_topology = SegmentTopology.for_decode(
        tp=topology.tp, dp=topology.dp, lm_head_tp=topology.lm_head_tp, max_requests=max_requests,
    )
    load_segment_modules(lib_root, decode_topology)
    prefill_moe_tokens = topology.local_capacity
    config = sys.modules["config"]
    previous_moe_tokens = config.MOE_TOKENS
    package = "models.deepseek_v4_1_flash"
    saved_modules: dict[str, object] = {}
    if prefill_moe_tokens != previous_moe_tokens:
        for short_name in _MOE_TOKENS_DEPENDENT_MODULES:
            for mod_name in (short_name, f"{package}.{short_name}"):
                if mod_name in sys.modules:
                    saved_modules[mod_name] = sys.modules.pop(mod_name)
    previous_argv = sys.argv[:]
    try:
        sys.argv = [previous_argv[0], "--tp", str(topology.tp),
                    "--lm-head-tp", str(topology.lm_head_tp),
                    "--ep", str(topology.world),
                    "--dp", str(topology.dp), "--capacity", str(topology.local_capacity),
                    "--max-requests", str(max_requests)]
        module = importlib.import_module("models.deepseek_v4_1_flash.prefill_fwd")
        if (module.CAPACITY, module.RANKS) != (topology.local_capacity, topology.world):
            raise ValueError("lib prefill_fwd was imported for another capacity or EP topology")
        if getattr(module, "PREFILL_REQUEST_CAPACITY", max_requests) != max_requests:
            raise ValueError("lib prefill_fwd request capacity disagrees with the serving ABI")
        if module.MOE_TOKENS != prefill_moe_tokens:
            raise ValueError(
                f"lib prefill MoE extent {module.MOE_TOKENS} disagrees with expected {prefill_moe_tokens}"
            )
        entry = module.l3_prefill_fwd_dspark if dspark else module.l3_prefill_fwd
        name = "v41_prefill_fwd_dspark" if dspark else "v41_prefill_fwd"
        with _engram_projection_codegen():
            return compiler.compile(name, entry), tuple(entry.param_names)
    finally:
        sys.argv = previous_argv
        if prefill_moe_tokens != previous_moe_tokens:
            config.set_moe_tokens(previous_moe_tokens)
            for short_name in _MOE_TOKENS_DEPENDENT_MODULES:
                for mod_name in (short_name, f"{package}.{short_name}"):
                    if mod_name in saved_modules:
                        sys.modules[mod_name] = saved_modules[mod_name]
                    else:
                        sys.modules.pop(mod_name, None)


def _lib_root():
    configured = os.environ.get("PYPTO_LIB_ROOT")
    root = Path(configured) if configured else Path.cwd() / "pypto-lib"
    root = root.resolve()
    if not (root / "models/deepseek_v4_1_flash/decode_fwd.py").is_file():
        raise MissingCompositeInterface(
            f"V4.1 decode_fwd is absent under {root}; set PYPTO_LIB_ROOT "
            "to a lib checkout containing the complete decode entry")
    return root


def _lib_supports_dynamic_state_slots(root: Path) -> bool:
    """Return True if the selected pypto-lib exposes STATE_SLOTS_DYN (pypto-lib#2431)."""
    model_dir = root / "models/deepseek_v4_1_flash"
    for filename in ("decode_fwd_dspark.py", "decode_metadata.py"):
        path = model_dir / filename
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "STATE_SLOTS_DYN":
                return True
            if isinstance(node, ast.ImportFrom):
                if any(alias.name == "STATE_SLOTS_DYN" for alias in node.names):
                    return True
    return False


def supports_dynamic_state_slots(lib_root=None) -> bool:
    """Return True when the selected pypto-lib declares STATE_SLOTS_DYN."""
    try:
        root = Path(lib_root) if lib_root is not None else _lib_root()
    except (FileNotFoundError, MissingCompositeInterface):
        return False
    return _lib_supports_dynamic_state_slots(root)


def selected_decode_topology(
    lib_root=None, *, dp_size=None, lm_head_tp=None, request_slots=None, decode_batch=None,
):
    """Reject a lib whose import-time decode extent differs from this adapter."""
    root = _lib_root() if lib_root is None else Path(lib_root).resolve()
    config = root / "models/deepseek_v4_1_flash/config.py"
    try:
        module = ast.parse(config.read_text(encoding="utf-8"), filename=str(config))
    except (OSError, SyntaxError) as exc:
        raise MissingCompositeInterface(f"cannot read V4.1 lib decode config: {config}") from exc
    values = {}
    for statement in module.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if not isinstance(target, ast.Name) or target.id not in (
                "DECODE_BATCH", "DSPARK_SUPPORTED_K", "DSPARK_SPEC_TOKENS", "DECODE_SEQ", *_CACHE_GEOMETRY,
                "LOGICAL_BLOCK_SIZE"):
            continue
        if target.id in values:
            raise MissingCompositeInterface(f"duplicate V4.1 lib decode config: {target.id}")
        values[target.id] = statement.value
    from types import SimpleNamespace

    cache_values = {name: value.value for name, value in values.items()
                    if name in _CACHE_GEOMETRY and isinstance(value, ast.Constant)}
    if "BLOCK_SIZE" not in cache_values and "LOGICAL_BLOCK_SIZE" in values:
        value = values["LOGICAL_BLOCK_SIZE"]
        if isinstance(value, ast.Constant):
            cache_values["LOGICAL_BLOCK_SIZE"] = value.value
    validate_lib_cache_abi(SimpleNamespace(**cache_values))
    width = draft_width()
    if width != 3:
        supported = values.get("DSPARK_SUPPORTED_K")
        if not isinstance(supported, ast.Tuple) or not any(
                isinstance(item, ast.Constant) and type(item.value) is int and item.value == width
                for item in supported.elts):
            raise MissingCompositeInterface(
                f"V4.1 K={width} requires a pypto-lib revision declaring it in DSPARK_SUPPORTED_K"
            )
    batch = values.get("DECODE_BATCH")
    spec = values.get("DSPARK_SPEC_TOKENS")
    rows = values.get("DECODE_SEQ")
    if (not isinstance(batch, ast.Constant) or type(batch.value) is not int or batch.value <= 0
            or not isinstance(rows, ast.Constant) or type(rows.value) is not int or rows.value != 4
            or not isinstance(spec, ast.BinOp) or not isinstance(spec.op, ast.Sub)
            or not isinstance(spec.left, ast.Name) or spec.left.id != "DECODE_SEQ"
            or not isinstance(spec.right, ast.Constant) or spec.right.value != 1):
        raise MissingCompositeInterface("V4.1 serving requires a valid four-row DSpark decode ABI")
    lib_decode_batch = batch.value
    has_runtime_decode_batch = any(
        isinstance(statement, ast.FunctionDef) and statement.name == "_apply_runtime_decode_batch"
        for statement in module.body
    )
    max_lib_decode_batch = (
        max(lib_decode_batch, MAX_SUPPORTED_REQUESTS_PER_DP)
        if has_runtime_decode_batch
        else lib_decode_batch
    )
    if dp_size is None:
        dp_size = int(os.environ.get("PYPTO_DSV41_DP_SIZE", "8"))
    if dp_size not in (4, 8):
        raise ValueError("V4.1 DSpark serving supports DP4/EP4 or DP8/EP8")
    resolved_lm_head_tp = _resolve_lm_head_tp(dp_size, lm_head_tp)
    if request_slots is not None and int(request_slots) > max_lib_decode_batch:
        raise MissingCompositeInterface(
            f"V4.1 serving requested {int(request_slots)} decode slots per DP, "
            f"which exceeds the selected pypto-lib DECODE_BATCH={max_lib_decode_batch}"
        )
    if decode_batch is not None:
        if int(decode_batch) <= 0 or int(decode_batch) > max_lib_decode_batch:
            raise MissingCompositeInterface(
                f"V4.1 serving requested decode_batch={int(decode_batch)} per DP, "
                f"which exceeds the selected pypto-lib DECODE_BATCH={max_lib_decode_batch}"
            )
        if request_slots is not None and int(decode_batch) > int(request_slots):
            raise ValueError(
                f"V4.1 decode_batch ({int(decode_batch)}) cannot exceed request_slots ({int(request_slots)})"
            )
        resolved_decode_batch = (
            int(decode_batch) if has_runtime_decode_batch else lib_decode_batch
        )
    else:
        if has_runtime_decode_batch and request_slots is not None:
            resolved_decode_batch = max(lib_decode_batch, int(request_slots))
        else:
            resolved_decode_batch = lib_decode_batch
    if request_slots is not None and int(request_slots) > resolved_decode_batch:
        if not _lib_supports_dynamic_state_slots(root):
            raise MissingCompositeInterface(
                f"V4.1 decoupled state slots (request_slots={int(request_slots)} > "
                f"decode_batch={resolved_decode_batch}) require a pypto-lib revision "
                "declaring STATE_SLOTS_DYN (pypto-lib#2431)"
            )
    return SegmentTopology.for_decode(
        tp=1, dp=dp_size, lm_head_tp=resolved_lm_head_tp, max_requests=resolved_decode_batch,
    )


def _revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # CI and packaged deployments may provide a source archive without a
        # .git directory.  The selected source path is still validated by the
        # ABI checks above; callers may provide a provenance value explicitly.
        return os.environ.get("PYPTO_LIB_REVISION", "archive")


def _sources(layers):
    return (
        tuple(layer.layer_id for layer in layers if layer.kv_source == layer.layer_id),
        tuple(layer.layer_id for layer in layers if layer.index_source == layer.layer_id),
        tuple(layer.layer_id for layer in layers if layer.mode == "c2a_full"),
    )


def _check_runtime_binaries(platform):
    from simpler_setup.runtime_builder import RuntimeBuilder

    RuntimeBuilder(platform=platform).get_binaries("host_build_graph")


def prefill_ring_heap(capacity):
    """Size the four power-of-two ring heaps for the configured prefill capacity.

    A 4K prefill scope needs 4 GiB in rings 0, 1, and 2 (ring 0 exhausts a 2 GiB
    heap on outer-scope allocations and ring 2 saturates 2 GiB under full-DP
    4096-token chunks) while ring 3 only needs 2 GiB. Smaller capacities
    (<= 2K, such as 1024-token chunked prefill) keep 2 GiB in rings 0, 2, and 3,
    reclaiming HBM across both resource sets for DP4 weights and DP8 KV cache.
    """
    attention_heap = max(2 << 30, capacity * (1 << 20))
    if capacity <= 2048:
        return (2 << 30, attention_heap, 2 << 30, 2 << 30)
    if capacity <= 4096:
        return (8 << 30, attention_heap, 4 << 30, (6 << 30) - attention_heap)
    return (max(8 << 30, attention_heap), attention_heap, max(4 << 30, attention_heap // 2), 2 << 30)


def _prefetch_layer_slices(slices_iterable, *, max_buffered_slices=64):
    """Overlap CPU load/pack of layer i+1 with H2D upload of layer i."""
    sentinel = object()
    ready: queue.Queue = queue.Queue(maxsize=max_buffered_slices)
    stop = Event()
    error: list[BaseException] = []

    def _producer():
        try:
            with closing(slices_iterable) as slices:
                for item in slices:
                    while not stop.is_set():
                        try:
                            ready.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
        except BaseException as exc:
            error.append(exc)
        finally:
            while True:
                try:
                    ready.put(sentinel, timeout=0.05)
                    break
                except queue.Full:
                    if stop.is_set():
                        break

    worker_thread = Thread(target=_producer, name="v41-weight-prefetch", daemon=True)
    worker_thread.start()
    try:
        while True:
            item = ready.get()
            if item is sentinel:
                break
            yield item
        if error:
            raise error[0]
    finally:
        stop.set()
        while True:
            try:
                ready.get_nowait()
            except queue.Empty:
                break
        worker_thread.join()


def _stream_decode_weight_slices(model_dir, layout, topology):
    started = time.perf_counter()
    previous_threads = torch.get_num_threads()
    # Keep per-op PyTorch thread count at 1 while the routed expert thread pool
    # fans out across ranks/projections, avoiding OpenMP thread oversubscription.
    if previous_threads != 1:
        torch.set_num_threads(1)
    try:
        slices = iter_decode_weight_slices(
            model_dir, topology, parallel_experts=True, native_moe=layout.native_moe,
            stack_ranks=False,
        )
        with closing(_prefetch_layer_slices(slices)) as prefetched:
            for item in prefetched:
                yield item
                if item.name == "hc_attn_fn":
                    _LOG.info("V4.1 checkpoint layer %d/%d uploaded", item.slot + 1, layout.layers)
                del item
    finally:
        if previous_threads != 1:
            torch.set_num_threads(previous_threads)
    _LOG.info("V4.1 streamed backbone weight load and upload %.2fs", time.perf_counter() - started)
    peak_rss = peak_rss_bytes()
    if peak_rss is not None:
        _LOG.info("V4.1 streamed backbone upload peak RSS %.1f GiB", peak_rss / (1 << 30))


def make_production_bindings(
    model_dir,
    max_seq_len,
    *,
    tokenizer=None,
    dp_size=None,
    lm_head_tp=None,
    dspark_lowering_provider=None,
    request_slots=1,
    decode_batch=None,
):
    model_dir = Path(model_dir).resolve()
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    layers = plan_layers(raw)
    dp_size = (int(os.environ.get("PYPTO_DSV41_DP_SIZE", "8"))
               if dp_size is None else dp_size)
    if dp_size not in (4, 8):
        raise ValueError("PYPTO_DSV41_DP_SIZE must be 4 or 8")
    groups = build_cache_groups(layers, max_seq_len, dp_size=dp_size, request_slots=request_slots)
    root = _lib_root()
    revision = _revision(root)
    topology = selected_decode_topology(
        root, dp_size=dp_size, lm_head_tp=lm_head_tp,
        request_slots=request_slots, decode_batch=decode_batch,
    )

    def allocate(plan, device_ids, runtime, options):
        with draft_profile(runtime.num_speculative_tokens):
            topology.validate_decode_width(runtime.num_speculative_tokens)
            return _allocate(plan, device_ids, runtime, options)

    def _allocate(plan, device_ids, runtime, options):
        from pypto_serving.model.common.compiler.compiler import KernelCompiler
        from pypto_serving.model.common.executor.utils import build_pypto_run_config

        if Path(plan.weights.model_dir).resolve() != model_dir or tuple(plan.layers) != layers:
            raise ValueError("V4.1 binding and execution plan refer to different checkpoints")
        if runtime.max_seq_len != max_seq_len or runtime.kv_cache_groups != groups:
            raise ValueError("V4.1 scheduler and resident cache contracts differ")
        if len(device_ids) != topology.dp or options.platform != "a5":
            raise ValueError(f"V4.1 production binding requires {topology.dp} A5 devices")
        _check_runtime_binaries(options.platform)
        dspark_weight_contract = None
        if runtime.num_speculative_tokens:
            from .dspark_weights import V41DSparkWeightContract

            dspark_loader = V41WeightLoader(
                model_dir, tp_size=topology.tp, tp_rank=0,
                ep_size=topology.world, ep_rank=0, max_load_bytes=512 << 20,
            )
            dspark_weight_contract = V41DSparkWeightContract(dspark_loader)
            # Validate the index before compiling or allocating the worker. The
            # large three-layer draft bank is intentionally packed lazily by
            # the stage-argument provider and is never materialized here.
            dspark_weight_contract.validate_index()
        per_dp_tokens = (
            runtime.max_num_batched_tokens_per_partition
            if runtime.max_num_batched_tokens_per_partition is not None
            else min(runtime.max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP)
        )
        prefill_topology = SegmentTopology.for_prefill(
            dp=topology.dp,
            max_tokens=min(per_dp_tokens, MAX_PREFILL_TOKENS_PER_DP),
            lm_head_tp=topology.lm_head_tp,
            max_requests=topology.decode_batch,
        )
        run_config = replace(
            build_pypto_run_config(
                platform=options.platform,
                device_ids=device_ids,
                pypto_build_dir=options.pypto_build_dir,
                runtime=runtime.chip_runtime,
            ),
            ring_heap=runtime.ring_heap if runtime.ring_heap is not None else [4 << 30, 0, 0, 0],
            ring_task_window=runtime.ring_task_window,
            # DP4's 8K prefill can exhaust ring 2's default dependency pool.
            ring_dep_pool=(runtime.ring_dep_pool if runtime.ring_dep_pool is not None else
                           ((16384, 16384, 32764, 16384) if topology.dp == 4 else None)),
        )
        compiler = KernelCompiler(run_config=run_config, canonicalize_devices=True)
        load_segment_modules(root, topology)
        abi = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
        validate_lib_cache_abi(abi)
        decode_entry = abi.l3_decode_fwd
        decode_names = tuple(decode_entry.param_names)
        kv_sources, index_sources, c2a_sources = _sources(layers)
        layout = DecodeWeightLayout.from_lib(abi, tp_size=topology.tp)
        if (layout.layers, layout.kv_sources, layout.index_sources,
                layout.c2a_sources, layout.world) != (
                    len(layers), len(kv_sources), len(index_sources), len(c2a_sources), topology.world):
            raise ValueError("V4.1 checkpoint source axes disagree with the selected lib")
        DecodeWeightBank.validate_abi(decode_names)

        startup_started = time.perf_counter()
        use_dspark = bool(runtime.num_speculative_tokens)
        if use_dspark:
            decode = None
            decode_counts_are_tensor = False
            dspark_programs, dspark_param_names = compile_decode_fwd_dspark(compiler, root, topology)
        else:
            decode, decode_counts_are_tensor = compile_decode_fwd(compiler, decode_entry, topology)
            dspark_programs, dspark_param_names = {}, {}
        prefill, prefill_names = compile_prefill_fwd(
            compiler, root, prefill_topology, dspark=use_dspark,
        )
        if use_dspark:
            decode_head = None
            decode_head_param_names = ()
        else:
            decode_mod = importlib.import_module("models.deepseek_v4_1_flash.decode_fwd")
            head_entry = getattr(decode_mod, "l3_generation_head", None)
            if head_entry is None:
                raise MissingCompositeInterface("V4.1 decode_fwd must export l3_generation_head")
            decode_head_param_names = tuple(head_entry.param_names)
            decode_head = compiler.compile("v41_generation_head", head_entry)
        _LOG.info("V4.1 kernel preparation %.2fs", time.perf_counter() - startup_started)
        _log_host_memory("JIT")

        rope = importlib.import_module("models.deepseek_v4_1_flash.rope_tables")
        swa_tables = rope.precompute_rope_tables(max_seq_len, False)
        compressed_tables = rope.precompute_rope_tables(max_seq_len, True)
        resolved_ring_heap = run_config.ring_heap
        if isinstance(resolved_ring_heap, int):
            ring_heap_bytes = 4 * max(0, int(resolved_ring_heap))
        elif resolved_ring_heap is not None:
            ring_heap_bytes = sum(max(0, int(size)) for size in resolved_ring_heap)
        else:
            ring_heap_bytes = 0
        explicit_kv_budget = bool(os.environ.get("PYPTO_V41_KV_CACHE_HBM_BUDGET_GB", "").strip())
        kv_memory_budget_bytes = estimate_kv_memory_budget_bytes(
            npu_memory_utilization=runtime.npu_memory_utilization,
            ring_heap_bytes=ring_heap_bytes,
            ep_size=topology.world,
        )
        cache_plan = plan_decode_cache_pools(
            layers, groups, max_seq_len=max_seq_len,
            primary_num_blocks=groups[0].max_blocks_per_seq * request_slots,
            request_slots=request_slots, abi=abi,
            max_prefill_tokens=prefill_topology.capacity,
            kv_memory_budget_bytes=kv_memory_budget_bytes,
            explicit_kv_budget=explicit_kv_budget,
        )
        if (runtime.total_kv_pages is not None and
                runtime.total_kv_pages < cache_plan.primary_num_blocks):
            raise ValueError("configured cache pages cannot hold one V4.1 request")
        resets = make_cache_page_reset_buffers(cache_plan)
        state_reset = make_state_reset_buffer(cache_plan)
        family = cache_plan.family_groups
        host_kwargs = dict(
            max_seq_len=max_seq_len,
            max_requests=cache_plan.physical_request_slots,
            window_pages=cache_plan.physical_group_blocks[family.window],
            c2a_pages=cache_plan.physical_group_blocks[family.c2a],
            c1a_pages=cache_plan.physical_group_blocks[family.c1a],
            rope_tables=swa_tables,
            compressed_rope_tables=compressed_tables,
            engram_k=getattr(abi, "ENGRAM_K", 6144),
            dspark_hidden_size=getattr(abi, "DSPARK_MAIN_IN", None),
            bounded_decoder_replay=runtime.bounded_decoder_replay,
            allocate_rope_tables=False,
        )
        decode_host = PrefillMetadataResources(topology, **host_kwargs)
        decode_input_host = make_input_host_resources(topology, plan.weights.config.hidden_size)
        prefill_logit_rows = (topology.decode_batch + 15) // 16 * 16
        final_host = load_final_output_host_resources(
            model_dir, topology, max_logit_rows=prefill_logit_rows,
        )
        prefill_host_kwargs = dict(
            host_kwargs, max_requests=topology.decode_batch, dspark_hidden_size=None,
        )
        allocate_full_embedding = "embedding_weight" not in prefill_names
        prefill_hosts = tuple(
            PrefillMetadataResources(
                prefill_topology, **prefill_host_kwargs,
                full_hidden_size=plan.weights.config.hidden_size,
                dspark_prefill=use_dspark,
                allocate_full_embedding=allocate_full_embedding,
            )
            for _ in range(2)
        )
        prefill_host = prefill_hosts[0]
        engram_host = None
        if "engram_ids" in set(decode_names) | set(prefill_names):
            tokenizer_adapter = tokenizer
            if tokenizer_adapter is None:
                from pypto_serving.model.tokenizer import load_tokenizer

                tokenizer_adapter = load_tokenizer(model_dir)
            tokenizer_impl = getattr(tokenizer_adapter, "tokenizer", tokenizer_adapter)
            tokenizer_impl = getattr(tokenizer_impl, "_tokenizer", tokenizer_impl)
            engram_host = HostEngramResources(
                model_dir, topology, tokenizer_impl,
                compiled_rows=abi.ENGRAM_ROWS,
            )
        dspark_host = None
        if use_dspark:
            from .dspark_resources import DSparkResourceLayout, allocate_dspark_host_resources

            engram_history = (
                engram_host.host.layout.max_ngram_size - 1
                if engram_host is not None else DSPARK_ENGRAM_HISTORY
            )
            dspark_host = allocate_dspark_host_resources(DSparkResourceLayout(
                dp_size=topology.dp, max_seq_len=max_seq_len,
                vocab_size=plan.weights.config.vocab_size,
                engram_history=engram_history,
                draft_tokens=runtime.num_speculative_tokens,
                max_batch_per_dp=topology.decode_batch,
                max_state_slots=max(cache_plan.request_slots, topology.decode_batch),
            ))
            # Reuse the already validated target RoPE table.  The draft ABI
            # uses the same contiguous [cos | sin] table as the target.
            dspark_host.rope_tables["draft_rope_table"].copy_(
                torch.cat(
                    (swa_tables[0][:max_seq_len], swa_tables[1][:max_seq_len]),
                    dim=-1,
                ).unsqueeze(0),
            )
        programs_by_id = {}
        for program in (prefill, decode, decode_head, *dspark_programs.values()):
            if program is not None:
                programs_by_id.setdefault(id(program.compiled), program)
        programs = tuple(programs_by_id.values())
        bank = load_prepacked_bank(model_dir, layout, decode_names)
        weight_slices = (bank.iter_slices() if bank is not None
                         else _stream_decode_weight_slices(model_dir, layout, topology))
        resident_started = time.perf_counter()
        resident = V41ResidentResources(
            programs, run_config, weight_bank=bank, weight_layout=layout,
            weight_slices=weight_slices, weight_param_names=decode_names,
            cache_plan=cache_plan, state_reset=state_reset, page_resets=resets,
            decode_input_host=decode_input_host,
            prefill_host=prefill_host, prefill_hosts=prefill_hosts, model_dir=model_dir,
            decode_host=decode_host,
            final_host=final_host,
            engram_host=engram_host,
            topology=topology, prefill_program=prefill, prefill_param_names=prefill_names,
            dspark_programs=dspark_programs, dspark_param_names=dspark_param_names,
            max_seq_len=max_seq_len,
            dspark_weight_contract=dspark_weight_contract,
            dspark_lowering_provider=dspark_lowering_provider,
            dspark_host_resources=dspark_host,
            exportable_cache_fields=options.exportable_cache_fields,
            chip_service_factories=options.chip_service_factories,
            decode_head_program=decode_head,
            decode_head_param_names=decode_head_param_names,
        )
        del bank
        _LOG.info("V4.1 resident upload and allocation %.2fs",
                  time.perf_counter() - resident_started)
        _log_host_memory("resident upload")
        try:
            if decode is not None:
                resident.bind_decode_fwd(decode, decode_names, run_config, decode_counts_are_tensor)
            if dspark_host is not None and dspark_lowering_provider is None:
                from .dspark_resources import V41DSparkLoweringProvider

                resident.dspark_lowering_provider = V41DSparkLoweringProvider(
                    dspark_host, payload_builder=resident._dspark_payload,
                    state_resolver=resident._resolve_dspark_state,
                    target_param_names=decode_names,
                    decode_param_names=dspark_param_names["decode"],
                )
        except BaseException:
            resident.close()
            raise
        return resident, cache_plan.primary_num_blocks

    return CompositeBindings(
        revision=revision,
        initialize=lambda embeddings, step, resources: resources.begin_step(embeddings, step),
        output=lambda state, step, resources: resources.finish_step(state, step),
        allocate=allocate,
        reset_request=lambda resources, key, owner: resources.reset_request(key, owner),
        close=lambda resources: resources.close(),
        cache_groups=groups,
        segment_topology=topology,
        input_layout="tp_local_token",
        output_layout="tp_local_token",
        prefill_backbone=lambda step, resources: resources.run_prefill_fwd(step),
        decode_backbone=lambda state, step, resources: resources.run_decode_fwd(
            state, step),
    )
