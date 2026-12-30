# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pure chunk planning from Serving snapshots, never from a private Prefix index."""

import math

import msgspec

from .protocol import Copy, Plan


class Geometry(msgspec.Struct, frozen=True, gc=False):
    name: str
    layers: tuple[int, ...]
    blocks: int
    rows: int
    row_bytes: int
    dtype: str

    @property
    def page_bytes(self):
        return self.rows * self.row_bytes

    @property
    def extent(self):
        return len(self.layers) * self.blocks * self.page_bytes

    @property
    def layout(self):
        return self.name, self.layers, self.rows, self.row_bytes, self.dtype


def rank_mapping(source_topology, destination_topology, source_partition, destination_partition):
    """Select a complete source replica for every required destination owner."""
    for topology, partition in ((source_topology, source_partition),
                                (destination_topology, destination_partition)):
        if type(partition) is not int or not 0 <= partition < len(topology.groups):
            raise ValueError("invalid partition/rank topology")
    source = source_topology.groups[source_partition]
    return tuple((source[rank % len(source)], rank)
                 for rank in destination_topology.groups[destination_partition])


def rolling_bounds(group, p_hit, end, alignment, *, accept_legacy_tail=False):
    """Keep the Decode tail and the latest queryable checkpoint, when resident."""
    page = group.spec.token_capacity
    boundary = max(0, end - 1) // alignment * alignment
    lower = max(p_hit - group.sliding_window, max(0, boundary - group.sliding_window))
    upper = max(0, end - group.sliding_window) // page * page
    # Older A3 senders included earlier pages. Decode still verifies every declared byte.
    return (lower if group.prefix_cacheable or accept_legacy_tail else upper), upper


def valid_from(groups, components, p_hit, end, source, destination):
    final = {c.group for c in components if c.final}
    alignment = math.lcm(*(g.spec.token_capacity for g in groups))
    floors = {}
    for group in groups:
        if group.sliding_window is None or group.name in final:
            continue
        page = group.spec.token_capacity
        lower, upper = rolling_bounds(group, p_hit, end, alignment)
        logical_end = math.ceil(end / page)
        floor = max(lower, max(0, logical_end - min(len(source[group.name]),
                    len(destination[group.name]))) * page)
        if floor > upper:
            raise ValueError("rolling snapshot cannot cover the Decode tail")
        floors[group.name] = floor
    return floors


def page_indices(group, component, start, end, final, table, p_hit, d_hit, publication_floor, state_ranges):
    capacity = group.spec.token_capacity
    logical_end = (end + capacity - 1) // capacity
    if component.final:
        if not final:
            return ()
        indices = range(*state_ranges[group.name])
        if not 0 <= indices.start <= indices.stop == logical_end:
            raise ValueError("invalid final state range")
    else:
        if group.sliding_window is not None:
            if not final:
                return ()  # D consumes rolling KV only after final commit.
            floor = publication_floor[group.name]
        else:
            floor = max(start, d_hit)
        indices = range(floor // capacity, end // capacity)
    if group.sliding_window is not None and indices:
        if indices.start < max(0, logical_end - len(table)):
            raise ValueError("rolling snapshot cannot cover required logical pages")
    storage_block_size = group.spec.storage_block_size
    result = [(i, storage_block_size) for i in indices] if storage_block_size > 0 else []
    remainder = end % capacity
    if final and remainder and (component.final or group.sliding_window is not None or end > d_hit):
        tail_idx = end // capacity
        tail_rows = remainder // group.spec.compress_ratio
        if result and tail_idx < result[-1][0]:
            rows = dict(result)
            rows[tail_idx] = tail_rows
            return tuple((i, n) for i, n in sorted(rows.items()) if n > 0)
        if result and result[-1][0] == tail_idx:
            if tail_rows > 0:
                result[-1] = (tail_idx, tail_rows)
            else:
                result.pop()
        elif tail_rows > 0:
            result.append((tail_idx, tail_rows))
    return tuple(result)


def physical(group, table, logical):
    if not table:
        raise ValueError("empty cache table")
    slot = logical if group.sliding_window is None else logical % len(table)
    if slot >= len(table):
        raise ValueError("logical cache block outside snapshot")
    return table[slot]


def merge_ranges(ranges, *, reject_overlap=False):
    """Normalize coverage, rejecting repeated writes before merging adjacency."""
    result = []
    for start, end in sorted(ranges):
        if result and start <= result[-1][1]:
            if reject_overlap and start < result[-1][1]:
                raise ValueError("write aliases shared Prefix or another write")
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return tuple(result)


def _mapped_runs(pages, page_rows):
    """Coalesce paired pages in physical order, keeping only the valid tail rows."""
    runs = []
    # Sort pairs together. Independently sorting the tables would permute the KV.
    for sb, db, rows in sorted(pages):
        if not 0 < rows <= page_rows:
            raise ValueError("invalid number of rows in cache page")
        source, destination = sb * page_rows, db * page_rows
        if runs:
            a, b, count = runs[-1]
            if a + count == source and b + count == destination:
                runs[-1] = (a, b, count + rows)
                continue
        runs.append((source, destination, rows))
    return tuple(runs)


def inspect_copies(copies, limits, *, split, native=None):
    """Check the complete plan before returning sender batches or receiver coverage."""
    if native is not None:
        return native.inspect(copies, limits, split)
    batches, occupied, is_sorted, limit_cache = {}, {}, {}, {}
    prev_sr = prev_dr = prev_comp = None
    src = dst = page = unit = 0
    spans = None
    cur_sorted = True
    cur_dest_key = None
    batch_list = None
    for c in copies:
        sr = c.source_rank
        dr = c.destination_rank
        comp = c.component
        if sr != prev_sr or dr != prev_dr or comp != prev_comp:
            if cur_dest_key is not None:
                is_sorted[cur_dest_key] = cur_sorted
            key = (sr, dr, comp)
            cached = limit_cache.get(key)
            if cached is None:
                cached = limits(sr, dr, comp)
                limit_cache[key] = cached
            src, dst, page, unit = cached
            prev_sr, prev_dr, prev_comp = sr, dr, comp
            cur_dest_key = (dr, comp)
            spans = occupied.get(cur_dest_key)
            if spans is None:
                spans = []
                occupied[cur_dest_key] = spans
                cur_sorted = True
            else:
                cur_sorted = is_sorted[cur_dest_key]
            if split:
                batch_list = batches.setdefault((sr, dr), [])
        source_offset = c.source_offset
        destination_offset = c.destination_offset
        length = c.length
        if (source_offset < 0 or destination_offset < 0 or length <= 0 or length % unit
                or source_offset % page or destination_offset % page
                or source_offset + length > src or destination_offset + length > dst):
            raise ValueError("copy outside compatible physical layout")
        dest_end = destination_offset + length
        if not spans:
            spans.append((destination_offset, dest_end))
        elif cur_sorted:
            prev_start, prev_end = spans[-1]
            if destination_offset == prev_end:
                spans[-1] = (prev_start, dest_end)
            elif destination_offset > prev_end:
                spans.append((destination_offset, dest_end))
            elif dest_end > prev_start:
                raise ValueError("write aliases shared Prefix or another write")
            else:
                cur_sorted = False
                spans.append((destination_offset, dest_end))
        else:
            spans.append((destination_offset, dest_end))
        if split:
            batch_list.append(c)
    if cur_dest_key is not None:
        is_sorted[cur_dest_key] = cur_sorted
    for key, span_list in occupied.items():
        if is_sorted[key]:
            occupied[key] = tuple(span_list)
        else:
            occupied[key] = merge_ranges(span_list, reject_overlap=True)
    return batches if split else occupied


def plan_chunk(binding, chunk, placement, contract, groups, source, destination, p_hit, mapping,
               continuation_digest, state_ranges, *, partial_pages=False, native=None):
    specs = {g.name: g for g in groups}
    src = {g.name: g for g in source}
    dst = {g.name: g for g in destination}
    start = 0 if chunk.chunk == 0 else chunk.start
    if chunk.request != binding.request or placement.request != binding.request:
        raise ValueError("chunk/placement belongs to another request")
    if not 0 <= start < chunk.end or placement.hit < 0 or not 0 <= p_hit <= chunk.end:
        raise ValueError("invalid chunk or Prefix range")
    if set(chunk.blocks) != set(specs) or set(placement.blocks) != set(specs):
        raise ValueError("cache snapshot differs from model groups")
    for tables in (chunk.blocks, placement.blocks):
        if any(len(table) != len(set(table)) or any(type(b) is not int or b < 0 for b in table)
               for table in tables.values()):
            raise ValueError("invalid physical block table")
    floors = (valid_from(groups, contract.components, p_hit, chunk.end, chunk.blocks,
                         placement.blocks) if chunk.final else {})
    copies, units, mapped = [], [], {}
    for sr, dr in mapping:
        for component in contract.components:
            if component.final and not chunk.final:
                continue
            a, b = src[component.name], dst[component.name]
            if a.layout != b.layout or min(a.blocks, b.blocks) <= 0:
                raise ValueError("incompatible source/destination geometry")
            units.append((dr, component.name))
            key = component.group, component.final, a.rows
            source_rows, destination_rows = a.blocks * a.rows, b.blocks * b.rows
            if component.group not in specs:
                # Private state is one whole slot, independent of page indexing.
                runs = ((chunk.state_slots[component.group] * a.rows,
                         placement.state_slots[component.group] * b.rows, a.rows),)
            else:
                if key not in mapped:
                    group = specs[component.group]
                    p, d = chunk.blocks[group.name], placement.blocks[group.name]
                    indices = page_indices(group, component, start, chunk.end, chunk.final,
                                           p, p_hit, placement.hit, floors, state_ranges)
                    rolling = group.sliding_window is not None
                    if rolling and len(indices) > len(d):
                        raise ValueError("destination ring cannot cover required logical pages")
                    if native is not None:
                        mapped[key] = native.Runs(p, d, indices, rolling, a.rows, partial_pages)
                    else:
                        pages = ((physical(group, p, i), physical(group, d, i), rows if partial_pages else a.rows)
                                 for i, rows in indices)
                        mapped[key] = _mapped_runs(pages, a.rows)
                runs = mapped[key]
                if native is not None:
                    runs.emit(copies, Copy, component.name, sr, dr, len(a.layers),
                              source_rows, destination_rows, a.row_bytes)
                    continue
            if any(min(s, d) < 0 or s + n > source_rows or d + n > destination_rows for s, d, n in runs):
                raise ValueError("physical block outside registered region")
            for layer in range(len(a.layers)):
                for s, d, n in runs:
                    copies.append(Copy(component.name, sr, dr, (layer * source_rows + s) * a.row_bytes,
                                       (layer * destination_rows + d) * b.row_bytes, n * a.row_bytes))
    return Plan(binding, continuation_digest, chunk.chunk, start, chunk.end, chunk.final, mapping,
                tuple(copies), tuple(units), chunk.first_token, floors)


class SourcePins:
    def __init__(self, cache):
        self.cache = cache
        self.active = {}

    def retain(self, chunk, *, snapshot=None):
        """Adopt a dispatch pin, or retain the confirmed synchronous table."""
        snapshots = self.active.get(chunk.request, {})
        if chunk.chunk in snapshots:
            raise RuntimeError("source snapshot already retained")
        if snapshot is None:
            snapshot = self.cache.retain_group_block_snapshot(chunk.blocks, chunk.partition, token_count=chunk.end)
        self.active.setdefault(chunk.request, {})[chunk.chunk] = snapshot

    def release(self, request, chunk=None):
        snapshots = self.active[request]
        for number in tuple(snapshots) if chunk is None else (chunk,):
            self.cache.release_group_block_snapshot(snapshots.pop(number))
        if not snapshots:
            self.active.pop(request)
