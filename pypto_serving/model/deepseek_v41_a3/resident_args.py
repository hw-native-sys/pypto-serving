# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving-side replay of resident TaskArgs for A3 host_orch entries."""

from __future__ import annotations

import logging
import threading

_LOG = logging.getLogger(__name__)

# Belt-and-suspenders: one lock around the orch.get_or_allocate_domain/get_domain
# monkeypatch in _call_entry.  The real invariant is that entry calls are
# serialized by the caller (npu_runner's _device_io_lock wraps every submit);
# this module-level lock covers any path that bypasses it.
_ORCH_PATCH_LOCK = threading.RLock()


def _orchestration_shape_ok(entry_fn, state):
    """Check a generated host_orch entry matches the replay contract.

    Requires the entry signature codegen emits, and exactly one packet append /
    one chip submit in the source, and at most one get_or_allocate_domain call
    (so the captured packets are one-per-rank on a single domain path).
    A runtime execute_layers scalar is rejected at __call__ time instead
    (the replay key does not include scalar values).
    """
    import inspect
    from pathlib import Path

    if not getattr(entry_fn, "_pypto_distributed_entry", False):
        return False
    try:
        names = set(inspect.signature(entry_fn).parameters)
    except (TypeError, ValueError):
        return False
    if not {"tensors", "callables", "sub_ids", "_keep", "world_size"} <= names:
        return False
    code = getattr(entry_fn, "__code__", None)
    if code is None:
        return False
    source = Path(code.co_filename)
    if source.name != "host_orch.py" or not source.is_file():
        return False
    text = source.read_text(encoding="utf-8")
    if text.count("_keep.append(") != 1 or text.count("_submit_chip(") != 1:
        return False
    if text.count("get_or_allocate_domain(") > 1:
        return False
    if "__comm_d0_ord" in text and not all("__comm_d0_ord" in f for f in state["base_tensor_frames"]):
        return False
    return True


def _host_binding(value):
    return (id(value), value.data_ptr(), value.dtype, tuple(value.shape), tuple(value.stride()))


class _ResidentEntry:
    """Replay cached TaskArgs packets of a host_orch entry (one submit per rank).

    The worker still owns submission, teardown, domain lifetime, dependencies
    and the completion fence; only the packed task descriptors (TaskArgs) are
    reused while argument identities and host bindings stay unchanged.
    """

    def __init__(self, entry_fn, param_names, chip_name):
        self.entry_fn = entry_fn
        self.param_names = tuple(param_names)
        self.params = None
        self.chip_name = chip_name
        self.globals = entry_fn.__globals__
        self.cache = {}
        self.stats = {"hit": 0, "build": 0}
        self.enabled = True
        self.__dict__.update(getattr(entry_fn, "__dict__", {}))

    def _domains_match(self, orch, alloc_specs, alloc_doms, get_pairs):
        for spec, dom in zip(alloc_specs, alloc_doms):
            if orch.get_or_allocate_domain(**spec) is not dom:
                return False
        get_domain = getattr(orch, "get_domain", None)
        for ref, dom in get_pairs:
            if get_domain is None:
                return False
            if get_domain(ref) is not dom:
                return False
        return True

    def __call__(self, orch, args, config, *, tensors, callables, sub_ids, _keep,
                 world_size, _window_sources=None, domain_prefix="", persistent=True):
        try:
            if (not self.enabled or getattr(config, "output_prefix", None)
                    or "execute_layers__ssa_v0" in tensors):
                return self._call_entry(orch, args, config, tensors=tensors, callables=callables,
                                        sub_ids=sub_ids, _keep=_keep, world_size=world_size,
                                        _window_sources=_window_sources,
                                        domain_prefix=domain_prefix, persistent=persistent)
            import torch
            if self.params is None:
                self.params = tuple(n for n in self.param_names if n in tensors)
            values = tuple(tensors[n] for n in self.params)
            ordering = tensors.get("__comm_d0_ord") or ()
            hosts = tuple(v for v in values if isinstance(v, torch.Tensor)) + tuple(ordering)
            chip = callables.get(self.chip_name)
            key = (tuple(map(id, values)), tuple(_host_binding(v) for v in hosts), id(chip))
            cached = self.cache.get(key)
            if cached is not None:
                alloc_specs, alloc_doms, get_pairs, packets, keepalive = cached
                with _ORCH_PATCH_LOCK:
                    domains_ok = self._domains_match(orch, alloc_specs, alloc_doms, get_pairs)
                if domains_ok:
                    _keep.extend(packets)
                    submit_chip = self.globals["_submit_chip"]
                    for rank, packet in enumerate(packets):
                        submit_chip(orch, chip, packet, config, rank)
                    self.stats["hit"] += 1
                    if self.stats["hit"] % 200 == 0:
                        _LOG.info("[resident] %s stats hit=%d build=%d", self.chip_name,
                                  self.stats["hit"], self.stats["build"])
                    return
                _LOG.warning("[resident] %s domain mismatch on replay", self.chip_name)
                self.cache.pop(key, None)
            return self._call_entry(orch, args, config, tensors=tensors, callables=callables,
                                    sub_ids=sub_ids, _keep=_keep, world_size=world_size,
                                    _window_sources=_window_sources,
                                    domain_prefix=domain_prefix, persistent=persistent,
                                    cache_key=key, chip=chip, keepalive=(values, hosts, chip))
        except Exception:
            self.enabled = False
            _LOG.exception("[resident] replay failed; disabled for this worker")
            return self._call_entry(orch, args, config, tensors=tensors, callables=callables,
                                    sub_ids=sub_ids, _keep=_keep, world_size=world_size,
                                    _window_sources=_window_sources,
                                    domain_prefix=domain_prefix, persistent=persistent)

    def _call_entry(self, orch, args, config, *, tensors, callables, sub_ids, _keep, world_size,
                    _window_sources, domain_prefix, persistent,
                    cache_key=None, chip=None, keepalive=None):
        captured_alloc = []
        captured_get = []
        orig_alloc = orch.get_or_allocate_domain
        orig_get = getattr(orch, "get_domain", None)

        def rec_alloc(**kw):
            dom = orig_alloc(**kw)
            captured_alloc.append((kw, dom))
            return dom

        def rec_get(ref):
            dom = orig_get(ref)
            captured_get.append((ref, dom))
            return dom

        started = len(_keep)
        with _ORCH_PATCH_LOCK:
            orch.get_or_allocate_domain = rec_alloc
            if orig_get is not None:
                orch.get_domain = rec_get
            try:
                result = self.entry_fn(orch, args, config, tensors=tensors, callables=callables,
                                       sub_ids=sub_ids, _keep=_keep, world_size=world_size,
                                       _window_sources=_window_sources,
                                       domain_prefix=domain_prefix, persistent=persistent)
            finally:
                orch.get_or_allocate_domain = orig_alloc
                if orig_get is not None:
                    orch.get_domain = orig_get
        if cache_key is not None:
            packets = tuple(_keep[started:])
            if self.stats["build"] < 6:
                _LOG.info("[resident] build %s: packets=%d world=%d alloc=%d get=%d",
                          self.chip_name, len(packets), world_size,
                          len(captured_alloc), len(captured_get))
            if len(packets) == world_size:
                self.cache[cache_key] = (
                    tuple(kw for kw, _ in captured_alloc),
                    tuple(dom for _, dom in captured_alloc),
                    tuple(captured_get),
                    packets,
                    keepalive,
                )
                self.stats["build"] += 1
        return result


def _bind_program(worker, programs, name, chip_name):
    prog = programs.get(name)
    if prog is None:
        return None
    compiled = getattr(prog, "compiled", prog)
    state = worker._states.get(compiled)
    if state is None:
        return None
    entry = state.get("entry_fn")
    if not _orchestration_shape_ok(entry, state):
        return None
    plan = _ResidentEntry(entry, tuple(p.name for p in state["param_infos"]), chip_name)
    state["entry_fn"] = plan
    return plan


def bind_resident_programs(worker, programs):
    """Wrap host_orch entries of the decode-side programs whose shape matches replay."""
    entries = []
    if not getattr(worker, "_persistent", False):
        return entries
    for name, chip_name in (("decode", "l2_decode_fwd"),
                            ("input_pack", "l2_input_pack_with_pre_mix"),
                            ("engram_device", "l2_device_lookup"),
                            ("prefill", "l2_prefill_fwd")):
        plan = _bind_program(worker, programs, name, chip_name)
        if plan is not None:
            entries.append((name, plan))
    if not entries:
        _LOG.warning(
            "[resident] no host_orch entries matched the replay shape; resident replay disabled")
    return entries
