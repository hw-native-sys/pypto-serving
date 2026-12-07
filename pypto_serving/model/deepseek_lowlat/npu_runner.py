# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run chunk prefill and ordered K5 decode on a persistent TP8 Worker."""

from concurrent.futures import Future
from dataclasses import dataclass, field, replace
import importlib
import json
import logging
from math import ceil, prod
import threading
import time

import torch

from pypto_serving.config.types import DecodeBatch, DecodeResult, PrefillBatch, PrefillResult
from pypto_serving.model.common.runner.model_runner import ModelRunner
from pypto_serving.serving.model_extension import RequestExecutionContext

from .cache import LowlatCachePool, PrefixPageCopies, TENSOR_GROUPS, checkpoint_proof, validate_resume
from .decode_runtime import NativeRuntime
from .decoding import (
    DecodeReservation,
    LowlatDecodeExtension,
    NativeDecodeRetirement,
    decode_reservation_payload,
    encode_decode_extension,
    encode_reservation,
    encode_retirement,
    validate_native_capacity,
    validate_reservation,
)
from .execution_policy import decode_prefill_metadata
from .profiling import operation
from .task_args import (
    DTYPES,
    HOST_PARAMETERS,
    DecodeTransferSlots,
    PrefillTransferSlots,
    TensorArena,
    borrow_view,
    frame_shape,
    parameter_rows,
)
from .weight_loader import LowlatWeightStore
from .weight_spec import WEIGHT_NAMES
from .worker_options import native_worker_options


@dataclass
class LowlatRequestState:
    request_id: str
    generation: int
    prompt_len: int
    prefilled_tokens: int = 0
    kv_committed_tokens: int = 0
    last_sampled_token: int | None = None
    phase: str = "prefill"
    pending_handles: list = field(default_factory=list)

    def check_prefill(self, start, length):
        if (
            self.phase != "prefill"
            or start != self.prefilled_tokens
            or not 0 < length <= self.prompt_len - start
        ):
            raise ValueError("lowlat prefill cursor or request phase mismatch")

    def commit_prefill(self, end):
        self.prefilled_tokens = self.kv_committed_tokens = end

    def check_decode(self, position, token):
        if self.phase != "decode" or position != self.kv_committed_tokens or token != self.last_sampled_token:
            raise ValueError("lowlat decode cursor/token does not match the committed request")


@dataclass(frozen=True)
class PreparedNativeDecode:
    reservation: DecodeReservation
    cache_generation: int
    pages: tuple


@dataclass(frozen=True)
class PendingNativeDecode:
    prepared: PreparedNativeDecode
    submission: Future
    submitted_at: float
    accepted_depth: int

    @property
    def handle(self):
        return self.submission.result()

    def result(self):
        return self.handle.result()


class PublishedPrefill:
    def __init__(self, handle):
        self.handle = handle
        self.published = False

    @operation("lowlat.prefill.wait")
    def result(self, *args, **kwargs):
        result = self.handle.result(*args, **kwargs)
        self.published = True
        return result


class PrefillSubmissions:
    """Forward the original adapter API while recording every accepted handle."""

    def __init__(self, worker, state, transfers):
        self.worker, self.state, self.transfers = worker, state, transfers
        self.handles = []
        self.recoverable_failure = False

    def mark_recoverable_failure(self):
        """Mark a failure that happened before any runtime handle was submitted."""
        if self.handles:
            raise RuntimeError("a prefill handle was already submitted")
        self.recoverable_failure = True

    def __getattr__(self, name):
        return getattr(self.worker, name)

    @operation("lowlat.prefill.submit", category="kernel")
    def submit(self, *args, **kwargs):
        handle = self.worker.submit(*args, **kwargs)
        self.state.pending_handles.append(handle)
        published = PublishedPrefill(handle)
        self.handles.append(published)
        return published

    @operation("lowlat.prefill.expand.submit", category="kernel")
    def submit_expansion(self, program, embedding, hidden, *, config):
        handle = self.worker.submit(program, embedding, hidden, config=config)
        self.state.pending_handles.append(handle)
        return handle

    def ensure_published(self):
        if len(self.handles) != 1 or not all(handle.published for handle in self.handles):
            raise RuntimeError("prefill requires one successful whole-chunk publication")

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if kind is not None:
            if not self.recoverable_failure:
                self.transfers.poison()
            return False
        try:
            self.ensure_published()
            for published in self.handles:
                self.state.pending_handles.remove(published.handle)
        except BaseException:
            self.transfers.poison()
            raise
        return False


logger = logging.getLogger(__name__)
_PREFIX = "models.deepseek_v4_flash_lowlat"
_EMBEDDING_WIDTH = 4096


class LowlatModelRunner(ModelRunner):
    supports_async_decode_reclaim = True

    def __init__(self, programs, contract, *, cache_initialization="on-demand"):
        super().__init__()
        if set(programs.native) != {1, 2}:
            raise ValueError("lowlat requires both native decode programs")
        self.native = NativeRuntime(programs, frame_count=2)
        self._native_lock = threading.RLock()
        self._accepted = []
        self._seen_reservations = set()
        self._diagnostic_id = 0
        self.programs, self.contract = programs, contract
        self.worker = self.arena = self.cache = self.weights = None
        self.state = None
        self.generation = 0
        self.request_contexts = {}
        self.cache_publications = []
        self.prefix_copies = None
        self.prefix_namespace = ""
        self.decode_bindings = {}
        self.prefill_bindings = {}
        self.prefill_input = None
        self.prefill_weights = {}
        self.prefill_transfers = None
        self.run_config = None
        self._closed = False
        self.transfers = None
        if cache_initialization not in ("on-demand", "request"):
            raise ValueError("unknown lowlat cache initialization policy")
        self.cache_initialization = cache_initialization

    def init_kv_cache(self, model_id, config, runtime, *, num_pages=None):
        if num_pages is not None or runtime.total_kv_pages is not None:
            raise ValueError("lowlat uses a complete grouped B1 pool, not total_kv_pages")
        base = self.programs.run_config
        self.chunk_capacity = (
            ceil(min(runtime.max_prefill_tokens_per_request or 128, runtime.max_num_batched_tokens, 8192) / 8)
            * 8
        )
        self.host_slots = {"num_tokens_per_owner": torch.ones((8,), dtype=torch.int32).share_memory_()}
        with self.programs.context():
            compact_input = importlib.import_module(_PREFIX + ".prefill_host_inputs").CompactInput
            self.prefill_input = compact_input(self.chunk_capacity)
        self.transfers = DecodeTransferSlots(self.programs.single_metadata)
        self.prefill_transfers = PrefillTransferSlots(self.programs, self.chunk_capacity)
        self.cache = LowlatCachePool(self.programs, None, runtime.kv_cache_groups)
        cache_hosts = self.cache.prepare_host_templates(self.chunk_capacity)
        self.prefix_namespace = self.programs.prefix_namespace
        self.cache.preserve_contents = bool(self.prefix_namespace)
        if self.prefix_namespace:
            self.prefix_copies = PrefixPageCopies()
        additional_hosts = self.native.inherited
        if self.prefix_copies is not None:
            additional_hosts = (*additional_hosts, self.prefix_copies.host)
        self.run_config = replace(
            base,
            codegen_only=False,
            ring_heap=runtime.ring_heap,
            ring_task_window=runtime.ring_task_window,
            ring_dep_pool=runtime.ring_dep_pool,
        )
        with native_worker_options():
            self.worker = self.programs.single.compiled.prepare(
                self.run_config,
                extra_compiled=[
                    self.programs.prefill.compiled, self.programs.prefill_expand.compiled,
                    *(program.compiled for program in self.programs.native.values()),
                ],
                persistent=True,
                reset_persistent_windows=False,
                inherited_host_tensors=[*self.host_slots.values(), self.prefill_input.storage,
                                        *self.transfers.inherited, *cache_hosts,
                                        *self.prefill_transfers.inherited,
                                        *additional_hosts],
            )
        self.arena = TensorArena(self.worker)
        self.cache.arena = self.arena
        self.weights = LowlatWeightStore(self.programs.model, self.programs, self.arena)
        frames = sum(
            prod(frame_shape(name, row["shape"], self.chunk_capacity)[1:])
            * torch.empty((), dtype=DTYPES[row["dtype"]]).element_size()
            for profile, metadata in (("single", self.programs.single_metadata),
                                      ("prefill", self.programs.prefill_metadata))
            for name, row in parameter_rows(metadata).items()
            if name not in WEIGHT_NAMES
            and name not in TENSOR_GROUPS
            and name not in HOST_PARAMETERS
            and not (profile == "prefill" and name in ("wo_a", "wo_b"))
            and not (profile == "prefill" and name in self.prefill_transfers.names)
            and row["shape"] is not None
        )
        frames += max(self.native.planned_extra_bytes(set(parameter_rows(self.programs.single_metadata))))
        frames += self.prefill_transfers.bytes_per_rank
        frames += self.chunk_capacity * _EMBEDDING_WIDTH * torch.bfloat16.itemsize
        self._check_budget(
            runtime, self.weights.planned_bytes_per_rank() + self.cache.bytes_per_rank() + frames
        )
        # Reserve the complete fixed B1 cache before the lengthy checkpoint
        # upload, then verify the remaining weight/scratch budget against the
        # actual allocations. Admission must not leave cache capacity unclaimed.
        self.cache.allocate()
        self._check_budget(runtime, self.weights.planned_bytes_per_rank() + frames)
        self.weights.load()
        self.prefill_weights = self.weights.prefill_bindings()
        self._allocate_frames()
        self.transfers.bind(
            self.arena, self.decode_bindings,
            {**self.weights.owners, **self.cache.owners, **self.decode_bindings},
            self.programs.single_metadata, self.programs.single.compiled,
        )
        self.native.allocate(self)
        self._check_budget(runtime, 0)
        return self.cache.counts["ori"]

    def register_contexts(self, contexts):
        for context in contexts:
            if not isinstance(context, RequestExecutionContext) or context.initial_output_tokens:
                raise ValueError("native requests require an explicit new B1 execution context")
            validate_native_capacity(prompt_tokens=context.prompt_tokens,
                                     max_output_tokens=context.max_output_tokens,
                                     physical_capacity=self.contract.compiled_context)
            if context.request_id in self.request_contexts or self.state is not None:
                raise ValueError("native request registration would interleave generations")
        if len(contexts) > 1:
            raise ValueError("native B1 cannot register multiple requests at once")
        self.request_contexts.update((c.request_id, c) for c in contexts)

    def _after_prefill(self, batch, result):
        with self.programs.context():
            from models.deepseek_v4_flash_lowlat.prefill_metadata import prefill_tap_positions

            positions = prefill_tap_positions(batch.chunk_starts[0], batch.chunk_lens[0])
        self.native.history.capture(self.worker, result["target_hidden"], positions,
                                    prompt_length=self.state.prompt_len, generation=self.state.generation)

    def _check_budget(self, runtime, additional):
        snapshots = []
        for rank in range(8):
            free, total = self.worker.device_memory_info(rank)
            available = int(total * runtime.npu_memory_utilization) - (total - free)
            snapshots.append({"rank": rank, "free": free, "total": total, "budget": available})
        logger.info(
            "lowlat memory budget: additional=%d, tightest=%d bytes",
            additional,
            min(item["budget"] for item in snapshots),
        )
        history = getattr(self, "memory_history", [])
        history.append({"additional_bytes_required": additional, "ranks": snapshots})
        self.memory_history = history
        (self.programs.output_dir / "lowlat-memory.json").write_text(json.dumps(history, indent=2) + "\n")
        for item in snapshots:
            if additional > item["budget"]:
                raise RuntimeError(
                    f"lowlat rank {item['rank']}: required additional {additional} bytes, budget {item['budget']}"
                )

    def _allocate_frames(self):
        self.prefill_bindings["prefill_embedding"] = self.arena.allocate(
            (8, self.chunk_capacity, _EMBEDDING_WIDTH), torch.bfloat16,
        )
        for profile, metadata, destination in (
            ("single", self.programs.single_metadata, self.decode_bindings),
            ("prefill", self.programs.prefill_metadata, self.prefill_bindings),
        ):
            for name, row in parameter_rows(metadata).items():
                if (name in self.weights.owners or name in TENSOR_GROUPS or row["shape"] is None
                        or profile == "prefill" and (name in ("wo_a", "wo_b")
                            or name in self.prefill_transfers.names)):
                    continue
                if name in HOST_PARAMETERS:
                    destination[name] = self.host_slots[name]
                    continue
                shape = frame_shape(name, row["shape"], self.chunk_capacity)
                destination[name] = self.arena.allocate(tuple(shape), DTYPES[row["dtype"]])
        self.prefill_bindings.update(self.prefill_transfers.bind(self.arena))
        with self.programs.context():
            utils = importlib.import_module(_PREFIX + ".utils")
            cfg = importlib.import_module(_PREFIX + ".config").FLASH
            ropes = [utils.build_rope_tables(cfg, ratio, max_seq_len=self.programs.context_capacity) for ratio in (0, 4)]
        self.rope_cos = torch.stack([pair[0] for pair in ropes])
        self.rope_sin = torch.stack([pair[1] for pair in ropes])
        for name, host in (("freqs_cos", self.rope_cos), ("freqs_sin", self.rope_sin)):
            self.arena.copy(self.decode_bindings[name], host.unsqueeze(0).expand(8, *host.shape))
        for name, fill in (
            ("sampling_temperatures", 0.0),
            ("sampling_top_ks", 1),
            ("sampling_seeds", 0),
            ("sampling_positions", 0),
        ):
            owner = self.decode_bindings[name]
            self.arena.copy(owner, torch.full(tuple(owner.shape), fill, dtype=owner.dtype))
        owner = self.prefill_bindings["grammar_mask"]
        self.arena.copy(owner, torch.full(tuple(owner.shape), -1, dtype=owner.dtype))
        with self.programs.context():
            adapter = importlib.import_module(_PREFIX + ".prefill_fwd")
            controls = {**adapter.prepare_projection_bindings(), **adapter.prepare_causal_bindings()}
        for name, host in controls.items():
            self.arena.copy(self.prefill_bindings[name], host)
        owner = self.prefill_bindings["echo_diagnostics"]
        self.arena.copy(owner, torch.zeros(tuple(owner.shape), dtype=owner.dtype))
        # The selected prefill plan disables ECHO and causal/projection sharing.
        self.prefill_bindings.update(echo_epoch=1, echo_first_chunk=1)

    def _stage(self, destination, inputs):
        result = dict(destination)
        packed = {}
        if destination is self.prefill_bindings:
            packed = self.prefill_transfers.stage(inputs, revision=(self.state.generation,
                tuple(table._version for table in self.cache._tables.values())))
            result.update(packed)
        for name, host in inputs.items():
            if name not in destination or name in packed:
                continue
            owner = destination[name]
            value = (
                owner
                if tuple(host.shape) == tuple(owner.shape)
                else borrow_view(self.worker, owner, host.shape)
            )
            self.arena.copy(value, host)
            result[name] = value
        return result

    def _recover_prefill_stage_failure(self, submissions, state):
        """Recover a failed pre-submit staging copy only as an all-or-nothing action.

        A failed copy may have left either transfer slot partially initialized.  The
        submission scope may skip its normal decode poison only after both slots are
        idle, no runtime handle is pending, and both invalidations have completed.
        """
        prefill = self.prefill_transfers
        decode = self.transfers
        if not (
            prefill is not None
            and hasattr(prefill, "recover_after_stage_failure")
            and hasattr(decode, "recover_after_prefill_failure")
        ):
            return False
        if (
            getattr(prefill, "busy", False)
            or getattr(decode, "busy", False)
            or state.pending_handles
            or submissions.handles
        ):
            return False

        try:
            prefill.recover_after_stage_failure()
            decode.recover_after_prefill_failure()
            submissions.mark_recoverable_failure()
        except BaseException:
            # The first recovery may already have cleared its poison.  Preserve
            # poison on both sides whenever the paired recovery is incomplete.
            poison_prefill = getattr(prefill, "poison", None)
            if poison_prefill is not None:
                poison_prefill()
            else:
                prefill.poisoned = True
            decode.poison()
            raise
        return True

    def _read_sample(self, owner):
        host = self.transfers.readback
        self.worker.copy_from(host.data_ptr(), owner.shards[0].data_ptr, 4, worker_id=0)
        token = int(host[0])
        if not 0 <= token < 129280:
            raise RuntimeError(f"lowlat sampled invalid token ID: {token}")
        return token

    def _request(self, request_ids, prompt_len=None):
        if self._closed or (self.transfers is not None and self.transfers.poisoned):
            raise RuntimeError("lowlat Worker is closed or has poisoned transfers")
        if len(request_ids) != 1:
            raise ValueError("lowlat M0 accepts exactly one active request")
        if self.state is None:
            context = self.request_contexts.get(request_ids[0])
            if context is None:
                raise ValueError("native request has no admission-resolved execution context")
            if prompt_len != context.prompt_tokens:
                raise ValueError("native prompt differs from its registered context")
            generation = self.generation + 1
            self.cache.begin_generation(generation)
            if self.cache_initialization == "request":
                try:
                    # This executor owns every physical pool buffer exclusively;
                    # initialized pages still need a real scheduler claim.
                    self.cache.initialize_private_pool(generation)
                except Exception:
                    self.transfers.poison()
                    raise
            try:
                self.native.history.begin(generation)
            except Exception:
                self.transfers.poison()
                raise
            self.generation = generation
            self.state = LowlatRequestState(request_ids[0], generation, prompt_len)
            if getattr(context, "prefix_resume", None) is not None:
                try:
                    hit=validate_resume(context.prefix_resume,namespace=self.prefix_namespace,
                                        context=context,cache=self.cache)
                    self.state.commit_prefill(hit)
                except Exception:
                    self.transfers.poison()
                    raise
        if self.state.request_id != request_ids[0]:
            raise ValueError("lowlat cannot interleave active requests")
        return self.state

    @operation("lowlat.prefill", category="lowlat")
    def run_prefill(self, model, batch):
        state = self._request(batch.request_ids, batch.prompt_lens[0])
        start, length = batch.chunk_starts[0], batch.chunk_lens[0]
        state.check_prefill(start, length)
        if length > self.chunk_capacity or batch.constraint_states:
            raise ValueError("unsupported lowlat prefill chunk or constraints")
        terminal = start + length == state.prompt_len


        payload = batch.model_extensions.get(state.request_id, b"")
        metadata=decode_prefill_metadata(payload)
        with PrefillSubmissions(self.worker, state, self.transfers) as submissions:
            if self.prefix_namespace and metadata.page_identities:
                self.cache.adopt_page_identities(metadata.page_identities)
            tables, counts = self.cache.tables_for(batch.block_ids_by_group[0], input_end=start + length)
            context=self.request_contexts.get(state.request_id)
            resume=getattr(context,"prefix_resume",None)
            if resume is not None and start==resume.hit_tokens:
                before=self.prefix_copies.bytes_copied
                self.prefix_copies.copy(self.cache,source=resume.tables,
                    destination=batch.block_ids_by_group[0],ranges=resume.valid_ranges)
                logger.info("LOWLAT_PREFIX_RESTORE %s",json.dumps(dict(request_id=state.request_id,
                    hit_tokens=resume.hit_tokens,replay_tokens=resume.replay_tokens,
                    copy_bytes=self.prefix_copies.bytes_copied-before,mapping_version=1)))
            offset = batch.chunk_offsets[0]
            tokens = batch.token_ids[offset : offset + length].to(device="cpu", dtype=torch.int64)
            with self.programs.context():
                helper = importlib.import_module(_PREFIX + ".prefill_metadata")
                adapter = importlib.import_module(_PREFIX + ".prefill_fwd")
                inputs = helper.prepare_prefill_metadata(
                    tokens,
                    start_pos=start,
                    tables=tables,
                    caches=self.cache.owners,
                    rope_cos=self.rope_cos,
                    rope_sin=self.rope_sin,
                    max_logit_rows=self.prefill_bindings["sampled_ids"].shape[1],
                    terminal=terminal,
                    block_counts=counts,
                )
                embeddings = batch.input_embeddings
                if embeddings is None:
                    embeddings = self.weights.lookup_embeddings(tokens)
                else:
                    embeddings = embeddings[offset : offset + length]
                compact = self.prefill_input.fill(embeddings)
                inputs["prefill_embedding"] = compact
                inputs["input_ids"] = inputs.pop("input_ids_full")
                padded = compact.shape[1]
                hidden_shape = (8, padded, 4, _EMBEDDING_WIDTH)
                self.prefill_input.begin_copy()
                copy_active = True
                try:
                    scratch = self._stage(self.prefill_bindings, inputs)
                except BaseException:
                    # End the host-input lease before touching either transfer
                    # slot; recovery must observe all copy leases as idle.
                    self.prefill_input.end_copy()
                    copy_active = False
                    self._recover_prefill_stage_failure(submissions, state)
                    raise
                finally:
                    if copy_active:
                        self.prefill_input.end_copy()
                for name, shape in (
                    ("x_hc", hidden_shape),
                    ("attn_stage", hidden_shape),
                    ("x_out", (8, padded, 4096)),
                    ("dspark_target_hidden", (8, padded // 8, 12288)),
                ):
                    scratch[name] = borrow_view(self.worker, self.prefill_bindings[name], shape)
                input_handle = submissions.submit_expansion(
                    self.programs.prefill_expand.compiled, scratch.pop("prefill_embedding"), scratch["x_hc"],
                    config=self.run_config,
                )
                input_handle.result()
                state.pending_handles.remove(input_handle)
                scratch["input_ids_full"] = scratch["input_ids"]
                # The chunk adapter checks this host layout but does not dispatch it.
                scratch["local_request_ids"] = inputs["local_request_ids"]
                scratch["target_hidden"] = scratch.pop("dspark_target_hidden")
                # Each name has exactly one owner category at the final ABI boundary.
                result_bindings = adapter.prepare_prefill_bindings(
                    self.worker, self.cache.owners, self.prefill_weights, {}, scratch
                )
                result = adapter.submit_prefill(
                    submissions,
                    {"chunk": self.programs.prefill.compiled},
                    {"chunk": self.programs.prefill_metadata},
                    result_bindings,
                    group_tokens=length,
                    terminal=terminal,
                    config=self.run_config,
                )
            submissions.ensure_published()
            self._after_prefill(batch, result)
            sampled = (
                torch.tensor([self._read_sample(result["sampled_ids"])], dtype=torch.int64) if terminal else None
            )
            plan=metadata.checkpoint_plan
            if plan is not None:

                plan.__post_init__()
                if (not self.prefix_namespace or plan.request_id!=state.request_id
                        or plan.generation!=context.execution_generation or plan.mapping_version!=1
                        or plan.boundary!=start+length
                        or plan.complete_logical_pages!=self.cache.checkpoint_ranges(plan.boundary)
                        or {k:tuple(v) for k,v in batch.block_ids_by_group[0].items()}!=plan.source_tables
                        or set(plan.source_pages)!=set(metadata.page_identities)):
                    raise ValueError("Checkpoint copy plan differs from the confirmed prefill")
                self.cache.adopt_page_identities(plan.destination_pages)
                self.prefix_copies.copy(self.cache,source=plan.source_tables,
                    destination=plan.destination_tables,ranges=plan.complete_logical_pages)
                self.cache_publications.append(checkpoint_proof(plan))
                logger.info("LOWLAT_PREFIX_CHECKPOINT %s",json.dumps(dict(request_id=state.request_id,
                    boundary=plan.boundary,mapping_version=1)))
            state.commit_prefill(start + length)
            return PrefillResult(last_hidden=None, logits=None, sampled_token_ids=sampled)

    def finalize_prefill(self, request_ids, sampled_token_ids, sampling_params=None):
        self._seed_decode(request_ids, sampled_token_ids)
        if self.native.state is not None:
            self._publish_tables()

    @operation("lowlat.native.seed", category="lowlat")
    def _seed_decode(self, request_ids, sampled_token_ids):
        state = self._request(request_ids)
        if state.prefilled_tokens != state.prompt_len or len(sampled_token_ids) != 1:
            raise ValueError("native finalize requires one complete real prefill")
        try:
            self.native.start(context=self.request_contexts[state.request_id], generation=state.generation,
                              token=int(sampled_token_ids[0]), rope_cos=self.rope_cos[0], rope_sin=self.rope_sin[0])
        except Exception:
            self.transfers.poison()
            raise
        state.last_sampled_token = int(sampled_token_ids[0])
        state.phase = "decode"

    def _publish_tables(self):
        # Actual B1 scheduler ownership is fixed before the first prefill.
        # No copy or mutable table preparation occurs while a parent is accepted.
        if self._accepted:
            raise RuntimeError("cannot mutate shared native tables with accepted parents")
        self.transfers.acquire(self.state.generation, self.programs.single.compiled)
        try:
            self.transfers.stage_tables(self.cache._tables, self.cache._counts)
        except Exception:
            self.transfers.poison()
            raise
        self.transfers.complete()

    @operation("lowlat.native.prepare", category="lowlat")
    def prepare_decode(self, model, batch, *, buffer_slot=0):
        if len(batch.request_ids) != 1 or len(batch.model_extensions) != 1:
            raise ValueError("native pipeline requires one explicit reservation")
        reservation = decode_reservation_payload(batch.model_extensions[0])
        validate_reservation(reservation)
        with self._native_lock:
            state = self._request(batch.request_ids)
            context = self.request_contexts[state.request_id]
            if (reservation.request_id != state.request_id
                    or reservation.generation != context.execution_generation
                    or reservation.physical_input_end != context.prompt_tokens+context.max_output_tokens+6
                    or batch.constraint_states or batch.stop_token_masks
                    or any(p.temperature != 0 or p.forbidden_token_ids for p in batch.sampling_params)):
                raise ValueError("native reservation differs from the admitted execution context")
            if len(batch.block_ids_by_group) != 1:
                raise ValueError("native preparation requires real scheduler pages")
            pages = tuple((name, tuple(batch.block_ids_by_group[0][name])) for name in self.cache.specs)
            if any(ids != self.cache._page_ids[name] for name, ids in pages):
                raise ValueError("native prepared pages differ from the pinned physical snapshot")
            return PreparedNativeDecode(reservation, state.generation, pages)

    def prepared_decode_requires_token(self, prepared):
        return False

    @operation("lowlat.native.dispatch", category="lowlat")
    def dispatch_prepared_decode(self, model, batch, prepared):
        if not isinstance(prepared, PreparedNativeDecode):
            raise TypeError("native dispatch requires its prepared immutable reservation")
        with self._native_lock:
            state = self._request(batch.request_ids)
            reservation = prepared.reservation
            context = self.request_contexts[state.request_id]
            if (prepared.cache_generation != state.generation
                    or reservation.generation != context.execution_generation
                    or reservation.reservation_id in self._seen_reservations
                    or self.native.state is None or self.native.state.remaining <= 0
                    or len(self._accepted) >= 2
                    or any(ids != self.cache._page_ids[name] for name, ids in prepared.pages)):
                raise RuntimeError("stale, duplicate or unowned native reservation")
            remaining = self.native.state.remaining
            if self._accepted:
                first = self._accepted[0].prepared.reservation
                if (first.cycles != 2 or reservation.cycles != 2 or remaining < 24
                        or first.frame_id == reservation.frame_id):
                    raise RuntimeError("native successor violates24token/two-cycle/free-frame admission")
                remaining -= first.max_output_tokens
            if (remaining < reservation.remaining_lower_bound
                    or (reservation.cycles == 2 and remaining < 7)):
                raise RuntimeError("native reservation has no conservative remaining budget")
            started = time.perf_counter()
            self.native.frames.reserve(reservation.frame_id, generation=state.generation,
                                       cycles=reservation.cycles)
            pending = PendingNativeDecode(prepared, Future(), started, len(self._accepted)+1)
            self._accepted.append(pending)
            self._seen_reservations.add(reservation.reservation_id)
            state.pending_handles.append(pending)
        # A successor submit can wait for its predecessor inside the runtime.
        # Its reserved frame and submission future retain ownership while the
        # completed predecessor is captured independently on the output lane.
        try:
            handle = self.native.frames.submit_reserved(reservation.frame_id,
                generation=prepared.cache_generation, cycles=reservation.cycles)
        except BaseException as error:
            pending.submission.set_exception(error)
            self.transfers.poison()
            raise
        pending.submission.set_result(handle)
        return pending

    @operation("lowlat.native.retire", category="lowlat")
    def reclaim_prepared_decode(self, pending):
        if not isinstance(pending, PendingNativeDecode):
            raise TypeError("native reclaim requires its own accepted ticket")
        # Blocking publication must not hold the admission lock: a second parent
        # may prepare/accept while the first executes, with launch depth still1.
        index = pending.prepared.reservation.frame_id
        pending.submission.result()
        self.native.frames.complete(index)
        with self._native_lock:
            if not self._accepted or self._accepted[0] is not pending:
                raise RuntimeError("native parent capture must retire in accepted order")
            state = self.state
            if state is None or pending.prepared.cache_generation != state.generation:
                raise RuntimeError("native parent belongs to a released generation")
            try:
                packet = self.native.frames.capture(index, generation=state.generation, state=self.native.state)
                if len(packet.token_ids) > pending.prepared.reservation.max_output_tokens:
                    raise RuntimeError("native output exceeds its explicit reservation")
                # Token tuples own the handoff; no downstream reader retains a shared frame.
                receipt = encode_retirement(NativeDecodeRetirement(
                    pending.prepared.reservation.reservation_id,
                    state.request_id,
                    pending.prepared.reservation.generation,
                    packet.controls[0][2] + 1,
                    packet.state.anchor + 1,
                    packet.advances,
                    packet.accepted,
                    len(packet.token_ids),
                    packet.state.remaining,
                    packet.state.epoch,
                ))
                result = DecodeResult(None, None, sampled_token_ids=torch.tensor([packet.state.last_token]),
                    accepted_token_ids=[list(packet.token_ids)], num_draft_tokens=None,
                    model_extension=encode_decode_extension(LowlatDecodeExtension(
                        (pending.prepared.reservation.reservation_id,),
                        (receipt,),
                    )))
                self.native.commit(packet)
                self.native.frames.consume(index)
                self.native.frames.release(index)
            except Exception:
                self.transfers.poison()
                raise
            self._accepted.pop(0)
            state.pending_handles.remove(pending)
            state.kv_committed_tokens = packet.state.anchor+1
            state.last_sampled_token = packet.state.last_token
            logger.info("LOWLAT_NATIVE_PARENT_METRIC %s", json.dumps(dict(
                reservation_id=pending.prepared.reservation.reservation_id,
                cycles=len(packet.controls), attempted_drafts=5*len(packet.controls),
                accepted_drafts=sum(packet.accepted), emitted=len(packet.token_ids),
                elapsed_ms=(time.perf_counter()-pending.submitted_at)*1000,
                accepted_parents_remaining=len(self._accepted), launch_depth=1)))
            return result

    def run_prepared_decode(self, model, batch, prepared):
        return self.reclaim_prepared_decode(self.dispatch_prepared_decode(model, batch, prepared))

    def run_decode(self, model, batch):
        if batch.model_extensions:
            return self.run_prepared_decode(model, batch, self.prepare_decode(model, batch))
        # Warmup and offline diagnostics still execute exactly one bounded parent.
        # Production async commands must carry the scheduler's reservation.
        state = self._request(batch.request_ids)
        context = self.request_contexts[state.request_id]
        if self.native.state is None or self.native.state.remaining <= 0:
            raise ValueError("native request has no remaining output")
        position = int(batch.seq_lens.reshape(-1)[0])-1
        state.check_decode(position, int(batch.token_ids.reshape(-1)[0]))
        self.cache.tables_for(batch.block_ids_by_group[0], input_end=position+6)
        self._publish_tables()
        self._diagnostic_id -= 1
        remaining = self.native.state.remaining
        cycles = 2 if remaining >= 7 else 1
        # IDs occupy a disjoint positive range from the scheduler's monotonic IDs.
        reservation = DecodeReservation(2**62+self._diagnostic_id, state.request_id,
            context.execution_generation or 1, cycles, min(6*cycles, remaining),
            context.prompt_tokens+context.max_output_tokens+6, remaining, 0)
        if not context.execution_generation:
            self.request_contexts[state.request_id] = replace(context, execution_generation=1)
        batch = replace(
            batch,
            model_extensions=(encode_reservation(reservation),),
        )
        return self.run_prepared_decode(model, batch, self.prepare_decode(model, batch))

    def preflight(self, record):
        # Before publishing the pools to the scheduler, reserve private warmup
        # pages from them. The next owner reinitializes those pages completely.
        ids = ["__lowlat_warmup__"]
        # A two-output probe needs one prompt token and six lookahead positions.
        max_output_tokens = 2 if self.contract.compiled_context >= 9 else 1
        context = RequestExecutionContext(ids[0], 1, max_output_tokens)
        self.register_contexts([context])
        input_extent = 9 if max_output_tokens == 2 else 1
        groups = {
            spec.name: list(range(ceil(input_extent / spec.spec.token_capacity)))
            for spec in record.runtime.kv_cache_groups
        }
        batch = PrefillBatch(
            ids,
            torch.zeros(1, dtype=torch.int64),
            None,
            [1],
            [1],
            [0],
            [0],
            prompt_lens=[1],
            block_ids_by_group=[groups],
        )
        result = self.run_prefill(record.runtime_model, batch)
        token = int(result.sampled_token_ids[0])
        self.finalize_prefill(ids, [token])
        if max_output_tokens == 2:
            self.run_decode(
                record.runtime_model,
                DecodeBatch(ids, torch.tensor([token]), None, torch.tensor([2]), block_ids_by_group=[groups]),
            )
        self.release_finished_requests(ids)
        logger.info("lowlat preflight complete (native decode exercised: %s)", max_output_tokens == 2)

    def release_finished_requests(self, request_ids):
        if self.state is None or self.state.request_id not in request_ids:
            for request_id in request_ids:
                self.request_contexts.pop(request_id, None)
            return
        # Retire accepted parents in order even if their tokens will be discarded.
        while self._accepted:
            self.reclaim_prepared_decode(self._accepted[0])
        self.state.phase = "draining"
        for handle in self.state.pending_handles:
            handle.result()
        self.state.pending_handles.clear()
        self.native.release()
        self.cache.release()
        if self.transfers is not None and not self.transfers.poisoned:
            self.transfers.invalidate_request()
        self.request_contexts.pop(self.state.request_id,None)
        self.state = None
        self._seen_reservations.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Worker shutdown establishes completion even when a failed dispatch
        # prevents individual frees; never reuse its buffers after failure.
        try:
            if self.state is not None:
                self.release_finished_requests([self.state.request_id])
            if self.arena is not None:
                self.arena.close()
        except Exception:
            logger.exception("lowlat buffer teardown failed; shutting down its Worker")
        finally:
            if self.worker is not None:
                try:
                    self.worker.close()
                except Exception:
                    logger.exception("lowlat Worker teardown failed")

    def close_kv_cache(self):
        self.close()

    def _alloc_kv_cache_tensor(self, shape, dtype):
        raise RuntimeError("lowlat requires the grouped cache pool")

    def _free_kv_cache_tensor(self, tensor):
        raise RuntimeError("lowlat cache owners belong to its TensorArena")
