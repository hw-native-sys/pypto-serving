# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Allocator-owned leases for externally populated grouped cache pages."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .kv_cache import GroupBlockSnapshot


class GroupReservationState(str, Enum):
    """Lifecycle of an externally filled grouped-cache allocation."""

    CONSTRUCTING = "CONSTRUCTING"
    READY = "READY"
    IN_USE = "IN_USE"
    RELEASED = "RELEASED"
    QUARANTINED = "QUARANTINED"


@dataclass(frozen=True)
class GroupCacheReservation:
    """One externally populated reservation backed by the normal grouped block pools."""

    reservation_id: str
    request_id: str
    token_capacity: int  # Logical generation limit, not preallocated output pages.
    prompt_token_count: int
    partition: int
    block_ids_by_group: dict[str, tuple[int, ...]]
    shared_block_ids_by_group: dict[str, tuple[int, ...]]
    writable_block_ids_by_group: dict[str, tuple[int, ...]]
    prefix_block_hashes: dict[str, tuple[bytes, ...]]
    prefix_hit_tokens: int
    published_block_counts: dict[str, int]
    state: GroupReservationState
    shared_prefix_snapshot: GroupBlockSnapshot | None = field(default=None, repr=False, compare=False)
    write_authorized: bool = False
    restore_pending: bool = False
    publication_valid_from: dict[str, int] = field(default_factory=dict)
    quarantined_block_ids_by_group: dict[str, tuple[int, ...]] = field(default_factory=dict)


class GroupedCacheReservations:
    """One lease ledger owned by the existing cache manager, never another allocator."""

    def __init__(self, manager):
        self.manager = manager
        self._group_reservations: dict[str, GroupCacheReservation] = {}

    def reserve_group_cache(
        self,
        reservation_id: str,
        request_id: str,
        token_capacity: int,
        *,
        partition: int | None = None,
        prompt_token_count: int | None = None,
        prefix_block_hashes: dict[str, list[bytes]] | None = None,
        shareable_group_names: tuple[str, ...] = (),
        preferred_partition: int | None = None,
        partitions: Sequence[int] | None = None,
        placement_score=None, restoring_prefix=None,
    ) -> GroupCacheReservation:
        """Atomically reserve every configured group through the existing allocator.

        A reservation is deliberately not a second page allocator. It is a
        lifecycle record around ``ensure_group_blocks`` and the same request maps
        used by local scheduling. Callers own request deduplication; a live
        reservation identity cannot be reused.
        """
        from .kv_cache import KVCacheCapacityError

        if not self.manager._group_pools:
            raise RuntimeError("grouped cache must be initialized before reservation")
        if not isinstance(reservation_id, str) or not reservation_id:
            raise ValueError("reservation_id must be a nonempty string")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if type(token_capacity) is not int or token_capacity <= 0:
            raise ValueError("token_capacity must be a positive integer")
        prompt_tokens = token_capacity if prompt_token_count is None else prompt_token_count
        if type(prompt_tokens) is not int or not 0 < prompt_tokens <= token_capacity:
            raise ValueError("prompt_token_count must be within the reservation capacity")
        if any(pool.spec.sliding_window is None and
               token_capacity > pool.spec.max_blocks_per_seq * pool.spec.spec.token_capacity
               for pool in self.manager._group_pools.values()):
            raise ValueError("logical generation limit exceeds full-history cache tables")
        prefix_hashes = prefix_block_hashes or {}
        if prefix_hashes and not shareable_group_names:
            raise ValueError("prefix hashes require explicit shareable cache groups")
        load_tokens = prompt_tokens if self.manager.enable_dplb else None

        if reservation_id in self._group_reservations:
            raise ValueError("reservation identity is already in use")
        if request_id in self.manager._group_request_partitions:
            raise ValueError(f"request {request_id!r} already owns grouped cache blocks")

        # The normal allocator preflights every group before mutation. The catch
        # still rolls back an unexpected mid-allocation exception so a failed
        # reservation cannot strand a partially populated request.
        shared_snapshot = None
        try:
            shared_ids: dict[str, list[int]] = {name: [] for name in self.manager._group_pools}
            prefix_hit_tokens = 0
            selected_prefix_partition = None
            if restoring_prefix is not None:
                # The tier already pinned the exact history and unpublished LOAD targets.
                # Claim them in place. No shared rolling ring can change these owners.
                tables, boundary, owner = restoring_prefix
                if any(blocks and self.manager._group_pools[name].spec.sliding_window is not None
                       for name, blocks in tables.items()):
                    raise ValueError("only full history can overlap a remote handoff")
                shared_ids, prefix_hit_tokens, selected_prefix_partition = self.manager.claim_group_prefix_blocks(
                    request_id, tables, boundary, owner, load_tokens=load_tokens)
                if placement_score is not None:
                    self.manager._next_group_partition = (owner + 1) % self.manager.group_partition_count
            elif prefix_hashes and self.manager.enable_prefix_cache:
                (
                    shared_ids,
                    prefix_hit_tokens,
                    selected_prefix_partition,
                ) = self.manager.acquire_group_prefix_blocks(
                    request_id,
                    prefix_hashes,
                    max_cache_hit_tokens=prompt_tokens,
                    shareable_group_names=shareable_group_names,
                    partition=partition,
                    preferred_partition=preferred_partition,
                    partitions=partitions,
                    token_count=prompt_tokens if partitions is not None else None,
                    load_tokens=load_tokens,
                    allocation_tokens=load_tokens, placement_score=placement_score,
                )
                if prefix_hit_tokens:
                    # A cached page may otherwise have only this request as an
                    # owner. Keep a separate read-only reference so suffix ring
                    # growth cannot reuse it as a remote-write destination.
                    shared_snapshot = self.manager.pin_cached_group_blocks(
                        {name: pool.request_blocks[request_id] for name, pool in self.manager._group_pools.items()},
                        selected_prefix_partition, token_count=prefix_hit_tokens)
            def allocate():
                owner = selected_prefix_partition if selected_prefix_partition is not None else partition
                if partitions is not None and owner is None:
                    owner = self.manager.select_group_partition(request_id, prompt_tokens, partitions=partitions)
                if partitions is not None and owner not in partitions:
                    raise KVCacheCapacityError("no eligible group can hold the received prompt")
                self.manager.ensure_group_blocks(
                    request_id, prompt_tokens, partition=owner, load_tokens=load_tokens,
                )
                selected = self.manager.group_request_partition(request_id)
                if selected is None:
                    raise RuntimeError("grouped reservation has no selected partition")
                # Only the received prompt is physically backed. The logical
                # generation limit is checked on adoption; normal Decode grows
                # the same tables one scheduled step at a time.
                return selected

            try:
                selected = allocate()
            except KVCacheCapacityError:
                if not prefix_hit_tokens or restoring_prefix is not None:
                    raise
                # Like local Scheduler admission, a rank-local hit must not
                # strand a request when cold capacity is available. No writer
                # has been authorized: drop the read-only view and retry once
                # through the normal allocator, never as a transfer retry.
                self.manager.release_all_group_requests(request_id)
                self.manager.release_group_block_snapshot(shared_snapshot)
                shared_snapshot = None
                shared_ids = {name: [] for name in self.manager._group_pools}
                prefix_hit_tokens, selected_prefix_partition = 0, None
                selected = allocate()
            block_ids = {
                name: [
                    pool.local_block_id(block)
                    for block in pool.request_blocks[request_id]
                    if block is not None
                ]
                for name, pool in self.manager._group_pools.items()
            }
        except BaseException:
            if request_id in self.manager._group_request_partitions:
                self.manager.release_all_group_requests(request_id)
            if shared_snapshot is not None:
                self.manager.release_group_block_snapshot(shared_snapshot)
            raise

        shared = {name: tuple(shared_ids.get(name, ())) for name in self.manager._group_pools}
        shared_sets = {name: set(ids) for name, ids in shared.items()}
        writable = {
            name: tuple(block_id for block_id in block_ids[name] if block_id not in shared_sets[name])
            for name in self.manager._group_pools
        }
        cached_counts = {
            name: min(
                prefix_hit_tokens // self.manager._group_pools[name].spec.spec.token_capacity,
                len(prefix_hashes.get(name, ())),
            )
            for name in prefix_hashes
        }
        reservation = GroupCacheReservation(
            reservation_id=reservation_id,
            request_id=request_id,
            token_capacity=token_capacity,
            prompt_token_count=prompt_tokens,
            partition=selected,
            block_ids_by_group={name: tuple(ids) for name, ids in block_ids.items()},
            shared_block_ids_by_group=shared,
            writable_block_ids_by_group=writable,
            prefix_block_hashes={name: tuple(values) for name, values in prefix_hashes.items()},
            prefix_hit_tokens=prefix_hit_tokens,
            published_block_counts=cached_counts,
            state=GroupReservationState.CONSTRUCTING,
            shared_prefix_snapshot=shared_snapshot,
            restore_pending=restoring_prefix is not None,
        )
        self._group_reservations[reservation_id] = reservation
        return reservation

    def group_cache_reservation(self, reservation_id: str) -> GroupCacheReservation | None:
        """Return the stable reservation fact for status/query handling."""
        return self._group_reservations.get(reservation_id)

    def authorize_group_cache_write(self, reservation_id: str) -> GroupCacheReservation:
        """Mark the destination pages as exposed to a remote writer."""
        current = self._require_group_reservation(reservation_id)
        if current.state is GroupReservationState.CONSTRUCTING:
            current = replace(current, write_authorized=True)
            self._group_reservations[reservation_id] = current
            return current
        raise ValueError(f"cannot authorize a reservation in state {current.state.value}")

    def finish_restore(self, reservation_id: str, success: bool) -> None:
        """Only the last successful local copy can clear this gate, never cancellation."""
        if success:
            current = self._require_group_reservation(reservation_id)
            self._group_reservations[reservation_id] = replace(current, restore_pending=False)

    def commit_group_cache(
        self,
        reservation_id: str,
        *,
        valid_from: dict[str, int] | None = None,
    ) -> GroupCacheReservation:
        """Atomically publish a completely received reservation as READY."""
        publication_floor = dict(valid_from or {})
        unknown = set(publication_floor) - set(self.manager._group_pools)
        if unknown:
            raise ValueError("unknown cache groups in publication floor: " + ", ".join(sorted(unknown)))
        if any(type(value) is not int or value < 0 for value in publication_floor.values()):
            raise ValueError("cache publication floors must be non-negative integers")
        current = self._require_group_reservation(reservation_id)
        if current.state is not GroupReservationState.CONSTRUCTING:
            raise ValueError(f"cannot commit a reservation in state {current.state.value}")
        if not current.write_authorized:
            raise ValueError("cannot commit a reservation before remote-write authorization")
        if current.restore_pending:
            raise RuntimeError("cannot publish a reservation while its prefix is loading")
        published = self.manager.cache_group_blocks(
            current.request_id,
            {name: list(values) for name, values in current.prefix_block_hashes.items()},
            current.prompt_token_count,
            current.published_block_counts,
            valid_from=publication_floor,
        )
        # Completion proves all authorized writes stopped. Normal Decode now
        # owns its table; detached old Prefix tails no longer need a second pin.
        if current.shared_prefix_snapshot is not None:
            self.manager.release_group_block_snapshot(current.shared_prefix_snapshot)
        current = replace(
            current,
            state=GroupReservationState.READY,
            published_block_counts=published,
            publication_valid_from=publication_floor,
            shared_prefix_snapshot=None,
        )
        self._group_reservations[reservation_id] = current
        return current

    def adopt_group_cache(self, reservation_id: str) -> GroupCacheReservation:
        """Transfer a READY reservation into the normal Decode request lifecycle."""
        current = self._require_group_reservation(reservation_id)
        if current.state is not GroupReservationState.READY:
            raise ValueError(f"cannot adopt a reservation in state {current.state.value}")
        current = replace(current, state=GroupReservationState.IN_USE)
        self._group_reservations[reservation_id] = current
        return current

    def quarantine_group_cache(self, reservation_id: str) -> GroupCacheReservation:
        """Quarantine only remote-writable pages after an uncertain write.

        Shared prefix references remain pinned until owner recovery so the
        request view stays intact, but they are never classified as polluted.
        """
        current = self._require_group_reservation(reservation_id)
        if current.state is GroupReservationState.RELEASED:
            raise ValueError("released reservations cannot be quarantined")
        if current.state is GroupReservationState.QUARANTINED:
            return current
        current = replace(
            current,
            state=GroupReservationState.QUARANTINED,
            quarantined_block_ids_by_group=current.writable_block_ids_by_group,
        )
        self._group_reservations[reservation_id] = current
        return current

    def release_group_cache(
        self,
        reservation_id: str,
        *,
        confirmed_stopped: bool = False,
        quarantine_expired: bool = False,
    ) -> GroupCacheReservation:
        """Release through the normal group pools after confirmation or quarantine expiry.

        Timeout reuse is limited to an already quarantined lease. Expiry carries
        no guarantee that a submitted native write has stopped.
        """
        current = self._require_group_reservation(reservation_id)
        if current.state is GroupReservationState.RELEASED:
            return current
        if quarantine_expired and current.state is not GroupReservationState.QUARANTINED:
            raise ValueError("quarantine has not been established for this reservation")
        uncertain = (
            current.state
            in (
                GroupReservationState.CONSTRUCTING,
                GroupReservationState.QUARANTINED,
            )
            and current.write_authorized
        )
        if uncertain and not (confirmed_stopped or quarantine_expired):
            raise RuntimeError("reservation may still have a native writer; keep it quarantined")
        self.manager.release_all_group_requests(current.request_id)
        if current.shared_prefix_snapshot is not None:
            self.manager.release_group_block_snapshot(current.shared_prefix_snapshot)
        if current.state is GroupReservationState.QUARANTINED:
            self.manager.reset_free_group_blocks(current.partition, current.quarantined_block_ids_by_group)
        current = replace(current, state=GroupReservationState.RELEASED, shared_prefix_snapshot=None)
        self._group_reservations[reservation_id] = current
        return current

    def retire_group_cache_reservation(self, reservation_id: str) -> None:
        """Forget a released allocator fact; request tombstones belong to its caller."""
        current = self._require_group_reservation(reservation_id)
        if current.state is not GroupReservationState.RELEASED:
            raise RuntimeError("only a released grouped reservation can be retired")
        self._group_reservations.pop(reservation_id)

    def _require_group_reservation(self, reservation_id: str) -> GroupCacheReservation:
        try:
            return self._group_reservations[reservation_id]
        except KeyError as exc:
            raise KeyError(f"unknown grouped cache reservation {reservation_id!r}") from exc
