# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lowlat admission, scheduling, replay and confirmed execution."""

from dataclasses import dataclass

import msgspec

from pypto_serving.model.execution_policy import ExecutionPolicy
from pypto_serving.serving.memory.protocol import CachePageIdentity, GroupCacheCopyPlan
from pypto_serving.serving.model_extension import RequestExecutionContext
from pypto_serving.serving.sched.execution import RequestPolicyState, SchedulingPolicy, StepPolicyState

from .contract import validate_sampling
from .decoding import DecodeReservation, PrefixResumeDescriptor, choose_native_parent, validate_native_capacity


@dataclass(frozen=True)
class LowlatRequestContext(RequestExecutionContext):
    prefix_resume: PrefixResumeDescriptor | None = None


@dataclass(frozen=True)
class LowlatRequestMetadata:
    prefix_resume: PrefixResumeDescriptor | None = None
    version: int = 1


@dataclass(frozen=True)
class LowlatPrefillMetadata:
    page_identities: tuple[CachePageIdentity, ...] = ()
    checkpoint_plan: GroupCacheCopyPlan | None = None
    version: int = 1


def decode_prefill_metadata(payload):
    metadata = (
        msgspec.msgpack.decode(payload, type=LowlatPrefillMetadata) if payload else LowlatPrefillMetadata()
    )
    if metadata.version != 1:
        raise ValueError("Unsupported lowlat prefill metadata version")
    return metadata


def decode_request_metadata(payload):
    metadata = (
        msgspec.msgpack.decode(payload, type=LowlatRequestMetadata) if payload else LowlatRequestMetadata()
    )
    if metadata.version != 1:
        raise ValueError("Unsupported lowlat request metadata version")
    return metadata


class LowlatExecutionPolicy(ExecutionPolicy):
    requires_token_budget = True

    def resolve_async_scheduling(self):
        if self.config.resolve_runtime_config().num_speculative_tokens != 5 or self.config.async_scheduling is False:
            raise ValueError("lowlat requires K5 and async scheduling")
        return True

    def validate_min_tokens(self, value):
        if value:
            raise ValueError("lowlat M0 does not support min_tokens")

    def validate_generate_config(self, config, *, constraint_spec=None):
        if self.config.max_num_running_reqs != 1:
            raise ValueError("lowlat requires B1")
        validate_sampling(config, constraint_spec=constraint_spec)

    def validate_request_budget(self, prompt_tokens, output_tokens):
        runtime = self.config.resolve_runtime_config()
        effective = min(output_tokens, runtime.max_seq_len - prompt_tokens)
        validate_native_capacity(
            prompt_tokens=prompt_tokens,
            max_output_tokens=effective,
            physical_capacity=runtime.max_seq_len,
        )

    def scheduler_options(self):
        return dict(
            execution_policy=LowlatSchedulingPolicy(
                self.config.executor_kwargs.get("prefix_cache_namespace", "")
            )
        )

    def request_metadata(self, request):
        resume = request.execution_state.prefix_resume if request.execution_state is not None else None
        return msgspec.msgpack.encode(LowlatRequestMetadata(resume)) if resume is not None else b""

    def prefill_metadata(self, scheduled, *, is_new, cache):
        prefix = self.config.executor_kwargs.get("prefix_cache_namespace", "")
        if not prefix:
            return b""
        pages = (
            cache.group_page_identities(scheduled.block_ids_by_group, scheduled.cache_partition)
            if (is_new or getattr(scheduled.execution_plan, "checkpoint", None) is not None)
            else ()
        )
        return msgspec.msgpack.encode(
            LowlatPrefillMetadata(pages, getattr(scheduled.execution_plan, "checkpoint", None))
        )

    def confirm_step(self, output, result, cache):
        from .decoding import decode_decode_extension, decode_retirement, validate_native_retirement

        expected = [s for s in output.scheduled_requests if s.model_execution_plan is not None]
        if expected:
            if not result.model_extension:
                raise ValueError("lowlat step is missing its execution extension")
            extension = decode_decode_extension(result.model_extension)
            retired_reservation_ids = extension.retired_reservation_ids
            execution_receipts = extension.execution_receipts
            if retired_reservation_ids != tuple(
                s.model_execution_plan.reservation_id for s in expected
            ) or len(execution_receipts) != len(expected):
                raise ValueError("native physical retirement receipt count/ID differs")
        else:
            # A prefill-only step has no native parent to retire. Its result may
            # still carry cache publication proofs, which are validated below.
            execution_receipts = ()
        updates = []
        for scheduled, payload in zip(expected, execution_receipts, strict=True):
            receipt = decode_retirement(payload)
            request = scheduled.request
            validate_native_retirement(
                receipt,
                scheduled.model_execution_plan,
                previous_input_end=request.execution_state.physical_end,
                previous_raw_outputs=request.execution_state.raw_output_count,
                max_output_tokens=request.max_new_tokens,
                actual_token_count=len(result.new_tokens.get(request.request_id, [])),
            )
            updates.append((scheduled, receipt))
        expected_copies = {
            s.request.request_id: s
            for s in output.scheduled_requests
            if getattr(s.execution_plan, "checkpoint", None) is not None
        }
        proofs = {p.request_id: p for p in result.cache_publications}
        if len(proofs) != len(result.cache_publications) or set(expected_copies) != set(proofs):
            raise ValueError("Checkpoint completion receipts do not match scheduled copies")
        publications = []
        for request_id, scheduled in expected_copies.items():
            if scheduled.request.status.is_finished or scheduled.request.status.name == "PREEMPTED":
                continue
            plan = getattr(scheduled.execution_plan, "checkpoint", None)
            proof = proofs[request_id]
            if (
                proof.page_identities != plan.destination_pages
                or proof.complete_logical_pages != plan.complete_logical_pages
            ):
                raise ValueError("Checkpoint receipt differs from reserved copy plan")
            kwargs = dict(
                request_id=request_id,
                generation=scheduled.request.execution_generation,
                mapping_version=plan.mapping_version,
                snapshot=plan.destination_tables,
                partition=scheduled.cache_partition,
                block_hashes=scheduled.request.group_block_hashes,
            )
            cache.publish_group_page_proof(proof, **kwargs, validate_only=True)
            publications.append((scheduled, proof, kwargs))
        # No model cursor or cache hash is changed until every receipt is valid.
        for scheduled, proof, kwargs in publications:
            cache.publish_group_page_proof(proof, **kwargs)
            cache.release_prefix_checkpoint(scheduled.request.request_id)
            scheduled.request.execution_state.checkpoint_complete = True
        for scheduled, receipt in updates:
            scheduled.confirmed_input_end = receipt.physical_input_end
            scheduled.request.execution_state.physical_end = receipt.physical_input_end
            scheduled.request.execution_state.raw_output_count += receipt.raw_output_tokens


@dataclass
class LowlatScheduleState(RequestPolicyState):
    prefix_resume: PrefixResumeDescriptor | None = None
    checkpoint_complete: bool = False
    physical_end: int = 0
    raw_output_count: int = 1


@dataclass
class LowlatStepPlan(StepPolicyState):
    checkpoint: GroupCacheCopyPlan | None = None


@dataclass(frozen=True)
class LowlatSchedulingPolicy(SchedulingPolicy):
    prefix_namespace: str = ""

    @property
    def uses_model_execution_plan(self):
        return True

    @property
    def explicit_cache_publication(self):
        return bool(self.prefix_namespace)

    @property
    def serial_prefill(self):
        return self.explicit_cache_publication

    def validate_config(self, config):
        if (
            config.num_speculative_tokens != 5
            or not config.async_scheduling
            or config.max_num_running_reqs != 1
            or config.max_num_scheduled_tokens < 12
            or (config.enable_prefix_cache and not self.prefix_namespace)
        ):
            raise ValueError(
                "native pipeline requires async B1, K5, confirmed prefix policy and12token budget"
            )

    def admit(self, scheduler, request):
        request.execution_state = LowlatScheduleState()
        if request.request_id in scheduler.requests or scheduler.pending_reservations(request.request_id):
            raise ValueError("native request ID still owns a generation")
        if self.allocation_extent(scheduler.config, request, 0) > scheduler.config.max_seq_len:
            raise ValueError("native request has no six-position physical lookahead")
        request.execution_generation = scheduler.next_execution_generation()
        request.execution_state.physical_end = request.num_prompt_tokens

    def reserve_execution_plan(self, scheduler, request):
        pending = scheduler.pending_reservations(request.request_id)
        remaining = request.max_new_tokens - len(request.output_token_ids)
        choice = choose_native_parent(remaining, pending)
        if choice is None:
            return None
        cycles, lower_bound = choice
        reservation_id = scheduler.next_reservation_id()
        return DecodeReservation(
            reservation_id,
            request.request_id,
            request.execution_generation,
            cycles,
            min(cycles * 6, lower_bound),
            request.num_prompt_tokens + request.max_new_tokens + 6,
            lower_bound,
            next(i for i in (0, 1) if i not in {r.frame_id for r in pending}),
        )

    def adopt_prefix(self, scheduler, request):
        if not (request.num_computed_tokens and self.prefix_namespace):
            return
        manager = scheduler.kv_cache_manager
        tables, pages = manager.detach_prefix_ring(request.request_id)
        request.execution_state.prefix_resume = PrefixResumeDescriptor(
            self.prefix_namespace,
            request.request_id,
            request.execution_generation,
            request.num_computed_tokens,
            request.num_prompt_tokens - request.num_computed_tokens,
            1,
            pages,
            manager.group_checkpoint_ranges(request.num_computed_tokens),
            tables,
        )

    def prepare_steps(self, scheduler, output):
        if not self.prefix_namespace:
            return
        manager = scheduler.kv_cache_manager
        for scheduled in output.scheduled_requests:
            request = scheduled.request
            end = scheduled.num_computed_tokens + scheduled.num_new_tokens
            if (
                scheduled.is_prefill
                and end == request.group_checkpoint_boundary
                and end > 0
                and not request.execution_state.checkpoint_complete
            ):
                plan = manager.reserve_prefix_checkpoint(
                    request.request_id,
                    generation=request.execution_generation,
                    boundary=end,
                    snapshot=scheduled.block_ids_by_group,
                )
                scheduled.execution_plan = LowlatStepPlan(plan)
            auxiliary = []
            if (
                isinstance(scheduled.execution_plan, LowlatStepPlan)
                and scheduled.execution_plan.checkpoint is not None
            ):
                auxiliary.append(scheduled.execution_plan.checkpoint.destination_tables)
            if (
                scheduled.is_prefill
                and request.execution_state.prefix_resume is not None
                and scheduled.num_computed_tokens == request.execution_state.prefix_resume.hit_tokens
            ):
                auxiliary.append(
                    {
                        name: tuple(p for p in ids if p >= 0)
                        for name, ids in request.execution_state.prefix_resume.tables.items()
                    }
                )
            # Generic snapshot pins keep copy endpoints live through cancellation.
            leases = []
            try:
                for snapshot in auxiliary:
                    leases.append(manager.retain_group_block_snapshot(snapshot, scheduled.cache_partition))
            except BaseException:
                for lease in leases:
                    manager.release_group_block_snapshot(lease)
                raise
            scheduled.cache_aux_snapshots = tuple(leases)

    def limit_prefill(self, request, limit):
        boundary = request.group_checkpoint_boundary or 0
        return (
            min(limit, boundary - request.num_computed_tokens)
            if (self.prefix_namespace and request.num_computed_tokens < boundary)
            else limit
        )

    def allocation_extent(self, config, request, extent):
        return (
            request.num_prompt_tokens
            + request.max_new_tokens
            + (6 if request.max_new_tokens > 1 else 0)
        )

    def reset_waiting(self, request):
        request.execution_state.prefix_resume = None

    def confirmed_prefill(self, scheduler, request):
        if self.prefix_namespace:
            request.terminal_prefill_in_flight = False
            scheduler.kv_cache_manager.release_prefix_resume_pins(request.request_id)
