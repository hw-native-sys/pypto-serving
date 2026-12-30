# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Model-specific transfer semantics; generic PD code only consumes this interface."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from math import lcm, prod
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkStepDescriptor

from pypto_serving.tools.observe import record, span
from pypto_serving.tools.profile import profile_span
from .planner import Geometry, rank_mapping
from .protocol import Component, Contract, Prefix, digest
from .worker import WorkerRuntime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PreparedBootstrapRow:
    """Private Host inputs owned by a prepared Decode batch."""

    request_id: str
    descriptor: DSparkStepDescriptor
    descriptor_row: torch.Tensor
    first_token: int
    sampled_row: torch.Tensor
    tail_positions: torch.Tensor
    position_ring: torch.Tensor
    generation_row: torch.Tensor


class ModelAdapter(Protocol):
    partial_pages = False
    needs_prompt_history = False
    commit_received_state = False
    overlap_decode_restore = False
    independent_state_operations: tuple[str, ...] = ()
    mapping = staticmethod(rank_mapping)

    def validate_mapping(self, source, destination, placement, mapping):
        if not mapping or mapping != self.mapping(
                source, destination, source.partition(mapping[0][0]), placement.partition):
            raise ValueError("invalid PD partition/TP slot mapping")

    def prefill_options(self, engine_config):
        """Return scheduler and worker-extension options for a standalone Prefill node."""
        return {}, {}

    def deployment(self, engine_config, config, role): ...
    def prefix_spec(self, tokens, cache) -> Prefix: ...
    def state_ranges(self, groups, end): ...
    def contract(self, model, geometry) -> Contract: ...
    def state_slot_capacity(self, geometry) -> int: ...
    def worker_factory(self, **kwargs): ...


CACHE_COMPONENTS = (
    Component("ori", "ori", "ori"), Component("hca_cmp", "cmp_c128", "hca_cmp"),
    Component("csa_cmp", "cmp_c4", "csa_cmp"), Component("idx_k", "idx", "index"),
    Component("idx_scale", "idx", "index"), Component("hca_state", "hca_state", "hca_state", True),
    Component("csa_state", "csa_state", "csa_state", True),
    Component("csa_inner_state", "csa_inner_state", "csa_inner_state", True),
)
COMPONENTS = CACHE_COMPONENTS + (Component("bootstrap_hidden", "bootstrap", "bootstrap", True),)
TENSORS = dict(zip((c.name for c in CACHE_COMPONENTS), (
    "kv_cache", "hca_cmp_kv", "csa_cmp_kv", "idx_kv_cache", "idx_kv_scale",
    "hca_compress_state", "csa_compress_state", "csa_inner_compress_state")))


def cache_prefix(tokens, cache, *, cache_salt=b""):
    groups = tuple(g.name for g in cache.group_specs if g.sliding_window is None)
    hashes = (cache.compute_group_block_hashes(tokens, group_names=groups, cache_salt=cache_salt)
              if cache.enable_prefix_cache else {})
    return Prefix(len(tokens), cache.group_prefix_cache_alignment, hashes)


class A3Adapter(ModelAdapter):
    requires_speculative_pd = False
    prefix_spec = staticmethod(cache_prefix)

    def deployment(self, engine_config, config, role):
        tokens = engine_config.runtime_config.num_speculative_tokens
        if self.requires_speculative_pd and tokens <= 0:
            raise ValueError("PD deployment requires speculative decoding")
        if self.requires_speculative_pd and role == "decode" and tokens not in (5, 7):
            raise ValueError(f"PD Decode requires DSpark K5 or K7, got K{tokens}")
        if config.provider not in ("mooncake", "hccs"):
            raise ValueError("A2/A3 PD requires Mooncake or native HCCS")
        prefill = role == "prefill"
        capture = prefill and tokens > 0
        tokens = 0 if prefill else tokens
        return tokens, dict(execution_role=role, num_speculative_tokens=tokens, capture_prefill_tail=capture)


class DeepSeekDSpark(A3Adapter):
    requires_speculative_pd = True

    def prefill_options(self, engine_config):
        if (engine_config.enable_chunk_prefill and engine_config.enable_prefix_cache
                and not engine_config.resolve_dplb() and not engine_config.runtime_config.kv_offload_bytes):
            return dict(prefer_hbm=True, fill_gaps=True), {}
        return {}, {}

    @staticmethod
    def state_slot_capacity(geometry):
        return next(region.blocks for region in geometry if region.name == "bootstrap_hidden")

    @staticmethod
    def state_ranges(groups, end):
        """Logical state pages covering the terminal tail and its checkpoint.

        These pages are request-local even when all target KV is shared. Ring
        storage beyond this range is working capacity, not transferable state.
        """
        alignment = lcm(*(g.spec.token_capacity for g in groups))
        boundary = max(0, end - 1) // alignment * alignment
        names = {c.group for c in CACHE_COMPONENTS if c.final}
        return {g.name: (max(0, boundary - g.sliding_window) // g.spec.token_capacity,
                         (end + g.spec.token_capacity - 1) // g.spec.token_capacity)
                for g in groups if g.name in names}

    def contract(self, model, geometry):
        if {g.name for g in geometry} != {c.name for c in COMPONENTS}:
            raise ValueError("DSpark requires target cache, final state and bootstrap hidden")
        geometry = {g.name: g for g in geometry}
        a, b = geometry["idx_k"], geometry["idx_scale"]
        if (a.layers, a.blocks, a.rows) != (b.layers, b.blocks, b.rows):
            raise ValueError("index K/scale geometry mismatch")
        # Pair only peers that agree on terminal-state coverage as well as bytes.
        layout = digest(("history-prefix-state-tail", tuple(geometry[c.name].layout for c in COMPONENTS)))
        return Contract("deepseek-v4-dspark", model, layout, COMPONENTS)

    @staticmethod
    def validate(config):
        if config.temperature != 0.0 or config.top_p != 1.0 or config.top_k is not None:
            raise ValueError("DSpark PD requires greedy sampling")

    @staticmethod
    def worker_factory(**kwargs):
        return DSparkExtension(**kwargs)


def select_adapter(executor):
    if executor == "PyptoDeepSeekV4DSparkExecutor":
        return DeepSeekDSpark()
    if executor == "PyptoDeepSeekV41A3Executor":
        from pypto_serving.model.deepseek_v41_a3.pd_adapter import DeepSeekV41A3

        return DeepSeekV41A3()
    if executor == "PyptoDeepSeekV41Executor":
        from pypto_serving.model.deepseek_v41.pd import V41Adapter

        return V41Adapter()
    raise ValueError(f"no PD model adapter for {executor}")


@dataclass(frozen=True)
class SourceState:
    lease: int
    generation: int
    error: str = ""


class DSparkExtension:
    def __init__(self, *, settings, runner, progress_channel=None):
        self.runner, self.compiled = runner, runner._compiled
        self.worker, self.cache = runner._shared_l3_worker, runner._materialize_decode_device_cache
        self.draft_states = runner._drafter_states
        self.ranks = self.compiled.layout.ranks
        self.tp = self.compiled.layout.tp_size
        if self.compiled.prefill_capture is None or (
            runner.speculative and self.compiled.bootstrap_metadata is None
        ):
            raise ValueError("PD requires device prompt-tail capture and Decode bootstrap")
        self.transfer = WorkerRuntime(settings, self, progress_channel)
        self.source_states = {}
        self.source_lock = threading.Lock()
        if not runner.speculative:
            runner.release_finished_requests = self.wrap_release(runner.release_finished_requests)

    def regions(self):
        cache = self.cache()
        return {**{name: cache[tensor] for name, tensor in TENSORS.items()},
                "bootstrap_hidden": self.runner._device_scratch[("prefill_state", "hidden")]}

    def geometry(self):
        layers = tuple(p.layer_id for p in self.compiled.layer_plan)
        hca = tuple(p.layer_id for p in self.compiled.layer_plan if p.compress_ratio == 128)
        csa = tuple(p.layer_id for p in self.compiled.layer_plan if p.compress_ratio == 4)
        mappings = dict(ori=layers, hca_cmp=hca, csa_cmp=csa, idx_k=csa, idx_scale=csa,
                        hca_state=hca, csa_state=csa, csa_inner_state=csa)
        result = []
        regions = self.regions()
        for name in TENSORS:
            tensor = regions[name]
            shard = tensor.shards[0]
            shape = tuple(shard.shape)
            indices = mappings[name]
            if not indices or len(shape) < 2 or shape[0] % len(indices):
                raise ValueError("invalid DSpark layer/block/token layout")
            item, remainder = divmod(shard.nbytes, prod(shape))
            if remainder or item <= 0:
                raise ValueError("invalid DSpark storage extent")
            result.append(Geometry(name, indices, shape[0] // len(indices), shape[1],
                                   prod(shape[2:]) * item, str(shard.dtype)))
        tail = regions["bootstrap_hidden"].shards[0]
        slots, rows, _ = tail.shape
        result.append(Geometry("bootstrap_hidden", (0,), slots, rows,
                               tail.nbytes // (slots * rows), str(tail.dtype)))
        return tuple(result)

    @staticmethod
    def allocation_options(scope, name=""):
        return {"exportable": True} if scope == "cache" or (scope, name) == ("prefill_state", "hidden") else {}

    def worker_ready(self):
        self.transfer.worker_ready()
        # The base is otherwise lazy and can race with HIXL's first peer link.
        # DistributedWorker exposes it only through its native Worker today;
        # keep this SDK ABI dependency inside the model's PD adapter.
        with span(logger, "pd.compute_communication.initialize"):
            self.worker()._w._ensure_comm_base()

    def needs_source_tail_capture(self, descriptors):
        window = self.compiled.layout.sliding_window
        return any(row.chunk_start < row.prompt_len and row.chunk_end > max(0, row.prompt_len - window)
                   for row in descriptors)

    def wrap_capture(self, capture):
        if self.runner.speculative:
            return capture
        def retain(batch, inputs, **kwargs):
            # P only exports the final prompt tail. Keep the existing all-rank
            # collective intact when any packed request overlaps that window.
            needed = inputs.source_tail_capture
            if needed is None:
                needed = self.needs_source_tail_capture(inputs.descriptors)
            if needed:
                result = capture(batch, inputs, **kwargs)
                for request, row in zip(inputs.request_ids, inputs.descriptors, strict=True):
                    if row.chunk_end == row.prompt_len:
                        self.publish_source_state(request)
                return result
        return retain

    def publish_source_state(self, request):
        """Publish only on the compute lane, after final device capture returns."""
        import torch
        with span(logger, "pd.source.ready", log=False, request=request):
            state = self.draft_states[request]
            window = self.compiled.layout.sliding_window
            expected = torch.arange(max(0, state.prompt_len - window), state.prompt_len, dtype=torch.int64)
            error = ("handoff requires the complete prompt tail"
                     if state.prefill_tail_positions is None or not torch.equal(state.prefill_tail_positions, expected)
                     else "")
            with self.source_lock:
                previous = self.source_states.get(request)
                if previous is not None and (previous.lease, previous.generation) != (state.lease, state.generation):
                    error = "source lease changed before retirement"
                if previous is None and len(self.source_states) >= self.transfer.settings.capacity:
                    error = "source state capacity exceeded"
                else:
                    self.source_states[request] = SourceState(state.lease, state.generation, error)
            if error:
                # A per-request metadata rejection must not fail the shared
                # compute step. The final query rejects only this handoff.
                record(logger, "source.rejected", request=request, reason=error)

    def source_state(self, request):
        # The progress thread reads an immutable result, never runner state.
        with span(logger, "pd.source.read", log=False, request=request):
            with self.source_lock:
                value = self.source_states.get(request)
                if value is None:
                    raise ValueError("source final state is not ready")
                if value.error:
                    raise ValueError(value.error)
                return {"bootstrap": value.lease}

    def wrap_release(self, release):
        def retire(requests):
            requests = tuple(requests)
            with self.source_lock:
                for request in requests:
                    self.source_states.pop(request, None)
            return release(requests)
        return retire

    def wrap_prepare(self, prepare):
        def build(batch, *, buffer_slot):
            plan = prepare(batch, buffer_slot=buffer_slot)
            bootstrap = self._prepare_bootstrap_rows(batch.prefill_first_tokens)
            return replace(plan, bootstrap_rows=bootstrap) if bootstrap else plan
        return build

    def wrap_dispatch(self, dispatch):
        def submit(batch, plan):
            self.before_compute()
            if plan.bootstrap_rows:
                self.bootstrap(plan.bootstrap_rows)
            return dispatch(batch, plan)
        return submit

    def before_compute(self):
        gate = self.transfer.gate
        with gate.condition:
            gate.check_healthy()
            if gate.maintenance:
                raise RuntimeError("device compute attempted during PD maintenance")

    def handle(self, operation, value):
        if operation == "reserve_state":
            if not self.runner._drafter_free_leases[value["partition"]]:
                return {"capacity_exhausted": True}
            state = self.runner._reserve_drafter_state(value["request"], group=value["partition"],
                prompt_len=value["prompt_len"], defer_device_clear=True)
            state.committed_count = state.prompt_len
            return {"bootstrap": state.lease}
        if operation == "discard_state":
            self.runner.release_finished_requests((value,))
            return None
        raise ValueError("unknown model operation")

    def _prepare_bootstrap_rows(self, first_tokens: tuple[tuple[str, int], ...]) -> tuple[_PreparedBootstrapRow, ...]:
        """Prepare private Host rows while the previous Decode batch is in flight."""
        fresh = [
            (request_id, token, state)
            for request_id, token in first_tokens
            if not (state := self.draft_states[request_id]).device_state_initialized
        ]
        if not fresh:
            return ()
        import torch
        from pypto_serving.model.deepseek_dspark.npu_runner import (
            DSPARK_SAMPLED_IDS_PAD, DSparkStepDescriptor,
        )

        window = self.compiled.layout.sliding_window
        max_position = self.runner._require_rope_tables().max_position
        ordinals = {}
        prepared = []
        for request_id, token, state in fresh:
            ordinal = ordinals.get(state.group, 0)
            ordinals[state.group] = ordinal + 1
            length = state.prompt_len
            positions = torch.arange(max(0, length - window), length, dtype=torch.int64)
            descriptor = DSparkStepDescriptor(
                state.lease, state.generation, state.group, length - 1, 1, length, 0, 1, 0, ordinal,
                bootstrap_enabled=length + self.compiled.layout.draft_tokens - 1 < max_position,
            )
            ring = torch.full((window,), -1, dtype=torch.int32)
            ring[positions % window] = positions.to(torch.int32)
            prepared.append(_PreparedBootstrapRow(
                request_id=request_id, descriptor=descriptor,
                descriptor_row=torch.tensor(descriptor.to_row(), dtype=torch.int32),
                first_token=token, sampled_row=torch.full((DSPARK_SAMPLED_IDS_PAD,), token, dtype=torch.int32),
                tail_positions=positions, position_ring=ring,
                generation_row=self.runner._prefill_generation_row(state.generation),
            ))
        return tuple(prepared)

    def bootstrap(self, prepared_rows: tuple[_PreparedBootstrapRow, ...]) -> None:
        """Publish prepared Host inputs and seed device state before this batch's Decode."""
        fresh = []
        for row in prepared_rows:
            state = self.draft_states[row.request_id]
            descriptor = row.descriptor
            if (state.group, state.lease, state.generation) != (
                descriptor.cache_partition, descriptor.request_slot, descriptor.generation,
            ):
                raise RuntimeError(f"Stale PD bootstrap lease for {row.request_id!r}")
            if not state.device_state_initialized:
                fresh.append((row, state))
        if not fresh:
            return
        runner = self.runner
        if runner._eplb is not None:
            runner._eplb.check_healthy()
        if self.compiled.bootstrap_metadata is None:
            raise RuntimeError("PD continuation requires device prefill bootstrap")
        requests = [row.request_id for row, _ in fresh]
        grants = {row.request_id: (row.generation_row, row.position_ring) for row, _ in fresh}
        descriptors = {row.request_id: row.descriptor_row for row, _ in fresh}
        profile_args = {"requests": len(requests)}
        with profile_span("pd.dspark.bootstrap", cat="pd", args=profile_args):
            with profile_span("pd.dspark.bootstrap.wait", cat="pd", args=profile_args):
                runner._wait_for_pending_decode_dispatches()
            # Scrub reused draft KV, preserving the received target cache and hidden tail.
            for row, state in fresh:
                key = state.group, state.lease
                if key in runner._drafter_dirty_leases:
                    runner._clear_drafter_lease(*key)
                    runner._drafter_dirty_leases.remove(key)
                state.prefill_tail_end = row.descriptor.prompt_len
                state.prefill_tail_start = state.prefill_tail_end - row.tail_positions.numel()
                state.prefill_tail_positions = row.tail_positions
                state.prefill_descriptor = row.descriptor
                state.current_token_id = row.first_token
            runner._grant_prefill_generations(requests, prepared_rows=grants)
            sampled = runner._prefill_prepared_device["sampled_ids"]
            worker = self.worker()
            for row, state in fresh:
                source = row.sampled_row
                size = source.numel() * source.element_size()
                for rank in range(state.group * self.tp, (state.group + 1) * self.tp):
                    worker.copy_to(
                        sampled.shards[rank].data_ptr, source.data_ptr(), size,
                        dst_offset=row.descriptor.block_table_row * size, worker_id=sampled.worker_ids[rank],
                    )
            with profile_span("pd.dspark.bootstrap.execute", cat="pd", args=profile_args):
                runner._bootstrap_prefill_requests(requests, [0] * len(requests), descriptor_rows=descriptors)

    def set_profile_active(self, active):
        for owner in self.transfer.owners:
            owner.call("profile", active=active)

    def close(self):
        self.transfer.close()
        with self.source_lock:
            self.source_states.clear()
