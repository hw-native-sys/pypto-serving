# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 grouped-cache ABI and request continuation for PD."""

from dataclasses import dataclass
from functools import cached_property
from math import prod
from threading import Lock

from pypto_serving.pd.a5_fabric import native_fabric_export_available, overlay_fabric_available
from pypto_serving.pd.a5_owner import A5Owner
from pypto_serving.pd.adapter import ModelAdapter, cache_prefix
from pypto_serving.pd.load_balancing import decode_soft_skew_score
from pypto_serving.pd.planner import Geometry
from pypto_serving.pd.protocol import Component, Contract, digest
from pypto_serving.pd.worker import WorkerRuntime

from .cache_pools import HISTORY_BACKINGS, packed_source_span
from .dspark_resources import DSPARK_DRAFT_PAGES_PER_SLOT, DSPARK_DRAFT_WINDOW
from .dspark_runtime import SUPPORTED_DRAFT_WIDTHS


STATE = "compressor"
HISTORY_FIELDS = {
    "kv": "compressed_cache_pool",
    "index": "index_cache_pool",
    "scale": "index_cache_scale_pool",
}


@dataclass(frozen=True)
class CacheRegion:
    pool: str
    offset: int
    shape: tuple[int, ...]
    geometry: Geometry


def cache_regions(plan, groups):
    """Split packed backing at producer boundaries without moving any bytes."""
    specs = {spec.name: spec for spec in plan.buffers}
    layers = {group.name: tuple(group.layer_indices) for group in groups}
    regions = {}

    def add(name, pool, producers, indices):
        spec = specs[pool]
        if len(indices) != len(producers):
            raise ValueError("PD cache geometry requires one span per producer")
        offset, (pages, rows, *tail), item_bytes = packed_source_span(plan, spec, indices)
        geometry = Geometry(name, producers, pages, rows, prod(tail) * item_bytes, str(spec.dtype))
        regions[name] = CacheRegion(pool, offset, (len(producers) * pages, rows, *tail), geometry)

    family = plan.family_groups
    add("window", "window_cache_pool", layers[family.window], plan.group_sources[family.window]["window"])
    for group, short in ((family.c2a, "c2a"), (family.c1a, "c1a")):
        for name, pool in HISTORY_FIELDS.items():
            add(f"{short}_{name}", pool, layers[group], plan.group_sources[group][HISTORY_BACKINGS[pool]])
    add(STATE, "state_cache_pool", layers[family.c2a], tuple(range(len(layers[family.c2a]))))
    return regions


COMPONENTS = (Component("window", "window", "window"), *(
    Component(f"{group}_{field}", group, group)
    for group in ("c2a", "c1a") for field in HISTORY_FIELDS
), Component(STATE, STATE, STATE, True))
DRAFT_COMPONENT = Component(DSPARK_DRAFT_WINDOW, STATE, DSPARK_DRAFT_WINDOW, True)


def _a5_tiered_score(backend, dp, work, chunks, hit, needs_load, size):
    """Keep hot HBM prefixes local without discarding DDR-only hits or trapping on long queues."""
    del backend, dp
    copy_rounds = (1 + (size + 149_999_999) // 150_000_000) if needs_load else 0
    # Resident HBM hits get up to 16 rounds (~1.8s) of queue grace (bounded by chunks saved)
    # so normal queues never spill cross-DP via DDR, while monster cold prompts (50-125 chunks)
    # still shed waiting hits to idle DPs and DDR-only hits always beat hit==0 recompute.
    hbm_grace = min(work, hit // 4096, 16) if (not needs_load and hit > 0) else 0
    return (work - hbm_grace + chunks + copy_rounds, needs_load, work, -hit, size)


class V41Adapter(ModelAdapter):
    commit_received_state = True
    commit_state_tail_tokens = 16
    overlap_decode_restore = True
    independent_state_operations = ("reserve_state", "commit_state")
    prefix_spec = staticmethod(cache_prefix)

    def prefill_options(self, engine_config):
        if engine_config.enable_prefix_cache:
            if not engine_config.runtime_config.kv_offload_bytes:
                return dict(prefer_hbm=True), {}
            # Cap early pre-binding at 32 (4/DP on DP8) so long cold prompts cannot trap
            # dozens of pre-bound requests or pin excess HBM across idle partitions.
            return dict(tiered_score=_a5_tiered_score, binding_limit=32), {}
        return {}, {}

    @staticmethod
    def decode_score(cache, requests, config):
        if cache.group_partition_count > 1 and cache.enable_prefix_cache and not cache.enable_dplb:
            return decode_soft_skew_score(cache, requests, max_skew=4, penalty_tokens_per_excess=8192)
        return None

    @staticmethod
    def state_slot_capacity(geometry):
        # The last physical slot is reserved for padding in the compute pool.
        return next(region.blocks - 1 for region in geometry if region.name == STATE)

    @staticmethod
    def state_ranges(groups, end):
        # The compressor state uses a private request slot instead of scheduler pages.
        return {}

    @staticmethod
    def validate(config):
        if not 0 <= config.temperature < float("inf") or not 0 < config.top_p <= 1:
            raise ValueError("V4.1 PD sampling needs a finite nonnegative temperature and top_p in (0, 1]")
        if config.top_k is not None:
            raise ValueError("top_k is not supported for DeepSeek V4.1")

    @staticmethod
    def deployment(engine, config, role):
        if engine.platform != "a5" or len(engine.worker_device_ids()) not in (4, 8):
            raise ValueError("V4.1 PD requires four or eight A5 devices per node")
        runtime = engine.runtime_config
        if type(runtime.num_speculative_tokens) is not int or runtime.num_speculative_tokens not in (
            0, *SUPPORTED_DRAFT_WIDTHS,
        ):
            raise ValueError("V4.1 PD requires target-only decoding or DSpark K from 1 to 7")
        if runtime.kv_offload_bytes and not engine.enable_prefix_cache:
            raise ValueError("DDR offload requires prefix caching")
        if config.provider != "fabric_v2":
            raise ValueError("V4.1 PD requires the fabric_v2 provider")
        return runtime.num_speculative_tokens, {}

    @staticmethod
    def contract(model, geometry):
        by_name = {item.name: item for item in geometry}
        draft = by_name.get(DSPARK_DRAFT_WINDOW)
        components = COMPONENTS if draft is None else (*COMPONENTS, DRAFT_COMPONENT)
        if by_name.keys() != {component.name for component in components} or len(by_name) != len(geometry):
            raise ValueError("V4.1 transfer geometry must cover all cache fields")
        if draft is not None and draft.blocks < V41Adapter.state_slot_capacity(geometry):
            raise ValueError("V4.1 draft window must cover all request state slots")
        layout = digest(("v41-packed-pending-pair-v1", tuple(by_name[c.name].layout for c in components)))
        return Contract("deepseek-v4.1-flash", model, layout, components)

    @staticmethod
    def worker_factory(**kwargs):
        if getattr(kwargs.get("runner"), "is_timed_mock", False):
            from .mock_sim import V41MockPDExtension

            return V41MockPDExtension(**kwargs)
        return V41Extension(**kwargs)


class V41Extension:
    exportable_cache_fields = frozenset((*HISTORY_BACKINGS, "window_cache_pool", "state_cache_pool"))

    def __init__(self, *, settings, runner, progress_channel=None):
        self.runner = runner
        self.ranks, self.tp = runner.plan.placement.dp_size, 1
        self.use_dspark = runner.runtime.num_speculative_tokens in SUPPORTED_DRAFT_WIDTHS
        # Both reserve_state and commit_state touch only private, unscheduled slots
        # in host memory (device slot headers are staged per step on decode); drain
        # lazily only when a partition's free list is exhausted while deferred resets
        # for that partition are pending.
        self.reserve_state_requires_drain = False
        role = getattr(settings, "role", "")
        if role == "decode":
            runner._pd_decode_role = True
        elif role == "prefill":
            runner._pd_prefill_role = True
        if self.use_dspark:
            self.exportable_cache_fields = self.exportable_cache_fields | {DSPARK_DRAFT_WINDOW}
        self.transfer = WorkerRuntime(settings, self, progress_channel)
        self.cache_offload = None
        self._source_slots = {}
        self._source_lock = Lock()
        self._regions = None

    def worker(self):
        return self.runner.resources.worker

    def model_ready(self):
        if self.cache_offload is None:
            raise RuntimeError("V4.1 PD cache offload is not configured")
        self.cache_offload.model_ready()

    def chip_service_factories(self):
        use_native = native_fabric_export_available() and not overlay_fabric_available()
        self.transfer.owners = tuple(
            A5Owner(self.transfer.settings, rank, device, native_export=use_native)
            for rank, device in enumerate(self.runner.device_ids)
        )
        if use_native:
            return None
        return {owner.rank: owner.factory for owner in self.transfer.owners}

    @cached_property
    def region_specs(self):
        return cache_regions(self.runner.resources.cache.plan, self.runner.bindings.cache_groups)

    def geometry(self):
        geometry = tuple(region.geometry for region in self.region_specs.values())
        if not self.use_dspark:
            return geometry
        tensor = self.runner.resources.dspark_cache.window_cache
        _, layers, pages, rows, *tail = tensor.shape
        slots, remainder = divmod(pages, DSPARK_DRAFT_PAGES_PER_SLOT)
        if remainder:
            raise ValueError("V4.1 draft window must contain whole request slots")
        return (*geometry, Geometry(DSPARK_DRAFT_WINDOW, tuple(range(layers)), slots,
                                    rows * DSPARK_DRAFT_PAGES_PER_SLOT, prod(tail), str(tensor.shards[0].dtype)))

    def regions(self):
        if self._regions is None:
            from pypto.runtime import StackedDeviceTensor

            worker = self.worker()
            regions = {}
            for name, region in self.region_specs.items():
                base = self.runner.resources.cache.full(region.pool)
                shards = tuple(worker.view_tensor(shard, region.shape, byte_offset=region.offset, worker_id=rank)
                               for rank, shard in enumerate(base.shards))
                regions[name] = StackedDeviceTensor(shards, (self.ranks, *region.shape), base.worker_ids)
            if self.use_dspark:
                regions[DSPARK_DRAFT_WINDOW] = self.runner.resources.dspark_cache.window_cache
            self._regions = regions
        return self._regions

    def prefill_complete(self, request_ids):
        if self.transfer.settings.role == "prefill":
            ledger = self.runner.ledger
            with self._source_lock:
                for request in request_ids:
                    owner = ledger.owners[request]
                    if owner.length == owner.prompt_length:
                        self._source_slots[request] = owner.slot

    def source_state(self, request):
        with self._source_lock:
            if request not in self._source_slots:
                raise ValueError("confirmed terminal V4.1 state is not available")
            return {STATE: self._source_slots[request]}

    def retire(self, request_ids):
        with self._source_lock:
            for request in request_ids:
                self._source_slots.pop(request, None)

    def is_host_only_command(self, operation):
        return operation in ("reserve_state", "commit_state")

    def handle(self, operation, value):
        runner = self.runner
        if operation == "discard_state":
            runner.release_finished_requests((value,))
            return None
        with runner._lock:
            ledger = runner._request_ledger()
            if operation == "reserve_state":
                request = value["request"]
                partition = value["partition"]
                prompt_len = value["prompt_len"]
                owner = ledger.reserve_import(request, partition, prompt_len)
                if owner is None and self.use_dspark:
                    # Only drain in-flight Decode if this partition actually has
                    # quarantined deferred resets that draining can free.
                    has_partition_deferred = any(
                        o.partition == partition
                        for _, o in (getattr(runner, "_deferred_resets", None) or ())
                    )
                    if has_partition_deferred:
                        if getattr(runner, "_in_flight_decodes", 0) > 0:
                            decode_cond = getattr(runner, "_decode_cond", None)
                            if decode_cond is not None:
                                while (
                                    getattr(runner, "_in_flight_decodes", 0) > 0
                                    and not runner.failed
                                    and not runner.closed
                                    and not ledger.free[partition]
                                ):
                                    decode_cond.wait()
                        if getattr(runner, "_in_flight_decodes", 0) == 0 and getattr(runner, "_deferred_resets", None):
                            runner._flush_deferred_resets_locked()
                        owner = ledger.reserve_import(request, partition, prompt_len)
                if owner is None:
                    return {"capacity_exhausted": True}
                # K0 receives a complete compressor slot before Decode. DSpark only needs
                # host-side draft metadata reset here; device headers are staged per step
                # on the next decode dispatch.
                if self.use_dspark:
                    try:
                        if getattr(runner.resources, "dspark_buffers", None) is not None:
                            preview_tails = getattr(runner, "_engram_preview_tails", None)
                            if preview_tails is not None:
                                preview_tails.pop(request, None)
                            runner.resources.reset_request_host_only(request, owner)
                        else:
                            runner._reset_request(request, owner)
                    except Exception:
                        ledger.poisoned = True
                        raise
                return {STATE: owner.slot}
            if operation == "commit_state":
                request, tokens = value["request"], value["tokens"]
                prompt_len = value.get("prompt_len")
                if set(value["pages"]) != {g.name for g in runner.bindings.cache_groups}:
                    raise ValueError("imported V4.1 pages must match all cache groups")
                ledger.commit_import(
                    request,
                    prompt_len if prompt_len is not None else tokens,
                    value["pages"],
                    value["hit"],
                )
                if runner.resources.engram_host is not None:
                    runner.resources.engram_host.host.seed_continuation(
                        request, tokens, prompt_length=prompt_len,
                    )
                if self.use_dspark:
                    runner.finalize_prefill((request,), (value["first_token"],))
                return None
        raise ValueError("unknown V4.1 model operation")

    def set_profile_active(self, active):
        # Fabric transfer timings are reported with native completion.
        pass
