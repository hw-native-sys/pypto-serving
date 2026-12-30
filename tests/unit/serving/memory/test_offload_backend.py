# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Batch/TP completion, diagnostics and the engine-loop lifecycle seam."""
import asyncio
import ctypes
from mmap import PAGESIZE
import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from pypto_serving.serving.memory.tiering.backend import Endpoint, SimplerBackend
from tests.unit.serving.memory.test_cache_offload import attach, fixture, prompt, until, warm


class Owner:
    def __init__(self, failed=False):
        self.failed, self.calls = failed, []
        self.parent = SimpleNamespace(close=lambda: None)

    def stop(self):
        self.call("stop")

    def call(self, operation, payload=None):
        self.calls.append((operation, payload))
        if operation == 'copy_batch':
            if self.failed:
                raise RuntimeError('native result unknown')
            return dict(pages=[dict(handle=h, bytes=sum(s[3]*s[4] for s in spans),
                stopped=True, native_completed=True) for h, _, _, spans in payload[1]],
                prepare_start_ns=0, prepare_end_ns=1, started_ns=2, submitted_ns=3,
                completed_ns=4, native_commands=len(payload[1]))


@pytest.mark.parametrize('tp,failed,replicated', [(1, False, False), (2, False, False), (2, True, False),
                                                (2, False, True), (4, False, False),
                                                (4, True, False), (4, False, True)])
def test_tp_index_scale_completion_and_unknown_retirement(tp, failed, replicated):
    owners = [Owner(failed and i == 0) for i in range(2 * tp)]
    groups = {'idx': (('k', 2, 7, 128, 0), ('scale', 2, 7, 4, 0))}
    backend = SimplerBackend(owners, dict(tp=tp, groups=groups, replicated=replicated), tp*4*PAGESIZE)
    copies = 1 if replicated else tp
    try:
        if not replicated:
            with pytest.raises(ValueError, match="replicated TP"):
                backend.load_backlog(0, 0)
        assert backend.batch_bytes == {"store": 256 << 20, "load": 256 << 20}
        assert backend.reserve(1, ('idx', 0, 0)) and len(set(backend.records[1].extents)) == copies
        future = backend.store(1, ('idx', 0, 0))
        if failed:
            with pytest.raises(RuntimeError, match='unknown'):
                future.result(2)
        else:
            assert future.result(2)['bytes'] == copies*264
            loaded, = backend.load(((1, ('idx', 1, 2)),), request='r')
            assert loaded.result(2)['native_completed']
            assert list(backend.pop_completed('load')) == [(1, 1)]
            extents = backend.records[1].extents * (tp // copies)
            for owner, extent in zip(owners[tp:], extents, strict=True):
                load, = [payload for op, payload in owner.calls if op == 'copy_batch']
                direction, ((handle, offset, size, spans),) = load
                assert (direction, handle, (offset, size)) == ('load', 1, extent)
                assert [(span[0], span[1]) for span in spans] == [('k', 256), ('scale', 8)]
            backend.release(1).result(2)
            assert backend.extents.free == [(0, tp*4*PAGESIZE)]
    finally:
        if failed:
            with pytest.raises(RuntimeError, match='uncertain'):
                backend.close()
        else:
            backend.close()
    if failed:
        assert backend.records and not any(op == 'stop' for o in owners for op, _ in o.calls)
    else:
        assert all(o.calls[-1][0] == 'stop' for o in owners)


@pytest.mark.parametrize("fail", [False, True])
def test_queued_load_waits_for_all_readers_and_preserves_unknown(fail):
    owners = [Owner(), Owner()]
    backend = SimplerBackend(owners, dict(tp=2, replicated=True, groups={"kv": (("k", 1, 4, 32, 0),)}),
                             4 * PAGESIZE)
    gate, ready = threading.Event(), threading.Event()
    try:
        backend.set_notify(ready.set)
        assert backend.reserve(1, ("kv", 0, 0))
        backend.store(1, ("kv", 0, 0)).result(2)
        assert ready.wait(3)
        ready.clear()
        original = owners[1].call

        def delayed(*args):
            assert gate.wait(3)
            return original(*args)

        owners[1].call, owners[1].failed = delayed, fail
        job, = backend.load_queued([(1, ("kv", 0, 1))], request="r")
        assert not list(backend.pop_completed("load")) and backend.records[1].active == 1
        with pytest.raises(RuntimeError, match="no completion proof"):
            job.result()
        gate.set()
        assert ready.wait(3) and list(backend.pop_completed("load")) == [(1, 0)]
        if fail:
            with pytest.raises(RuntimeError, match="unknown"):
                job.result()
            assert backend.records[1].uncertain
        else:
            assert job.result() == dict(bytes=64, native_completed=True, stopped=True)
            backend.release(1).result(2)
    finally:
        gate.set()
        if fail:
            with pytest.raises(RuntimeError, match="uncertain"):
                backend.close()
        else:
            backend.close()


def test_replicated_tp4_stripes_whole_store_pages_across_batches():
    owners = [Owner() for _ in range(4)]
    geometry = dict(tp=4, replicated=True, groups={"kv": (("k", 2, 8, 64, 0),)})
    backend = SimplerBackend(owners, geometry, 8 * PAGESIZE)
    pages = [(i, ("kv", 0, i)) for i in range(7)]
    try:
        for handle, page in pages:
            assert backend.reserve(handle, page)
        # Submit complete batches so the progress thread cannot split the test input.
        for batch in (pages[:5], pages[5:]):
            for future in backend._submit("store", batch):
                assert future.result(2)["bytes"] == 128
    finally:
        backend.close()
    for rank, owner in enumerate(owners):
        writes = [row for op, payload in owner.calls if op == "copy_batch" for row in payload[1]]
        assert [(h, offset, fields[0][1]) for h, offset, _, fields in writes] == [
            (i, i * PAGESIZE, i * 64) for i in range(rank, 7, 4)
        ]
    assert sorted(backend.pop_completed("store")) == list(range(7))
    assert backend.pending_bytes[0, "store"] == 0


@pytest.mark.parametrize("ranks", [4, 8])
def test_v41_packed_history_and_owner_layout(ranks):
    import torch

    from pypto_serving.model.deepseek_v41.cache_offload import HISTORY_BACKINGS, history_regions
    from pypto_serving.model.deepseek_v41.cache_pools import CacheBufferSpec, DecodeCachePlan
    from pypto_serving.model.deepseek_v41.task_args import V41CacheGroups

    widths = dict(zip(HISTORY_BACKINGS, (320, 64, 4), strict=True))
    family = V41CacheGroups("window", "c2a", "c1a")
    sources = {"c2a": {"compressed": (0, 1, 2), "index": (0, 1, 2)},
               "c1a": {"compressed": (3,), "index": (3,)}}
    specs = tuple(CacheBufferSpec(name, (ranks, 80, 64, 1, width), torch.uint8)
                  for name, width in widths.items())
    plan = DecodeCachePlan(3, family, {"c2a": 15, "c1a": 15}, {"c2a": 16, "c1a": 16},
                           sources, specs, 1, 2)
    owners = [Owner() for _ in range(ranks)]
    backend = SimplerBackend(owners, dict(tp=1, groups=history_regions(plan)), 1 << 20)
    try:
        for group, producers, rows, size in (("c2a", 3, 64, 74496), ("c1a", 1, 128, 49664)):
            destination = (group, ranks - 1, 15)
            route, spans, actual = backend.plan(destination)
            assert route == (ranks - 1,) and actual == size
            for name, device, _, page_bytes, layers, pitch in spans:
                base = 0 if group == "c2a" else 3 * 16 * 64 * widths[name]
                assert (device, page_bytes, layers, pitch) == (
                    base + 15 * rows * widths[name], rows * widths[name], producers, 16 * rows * widths[name])
            assert backend.reserve(1, destination)
            assert backend.store(1, destination).result(2)["bytes"] == size
            loaded, = backend.load(((1, (group, ranks - 1, 1)),))
            assert loaded.result(2)["bytes"] == size
            backend.release(1).result(2)
        assert all(not owner.calls for owner in owners[:-1])
        with pytest.raises(ValueError, match="outside physical region"):
            backend.plan(("c1a", 0, 16))
    finally:
        backend.close()


@pytest.mark.parametrize("ddr_first", [True, False])
def test_v41_pd_and_ddr_hold_independent_exports(ddr_first):
    from dataclasses import dataclass
    from pypto_serving.model.deepseek_v41.cache_offload import V41CacheOffload
    from pypto_serving.pd.a5_owner import A5Owner

    @dataclass
    class Export:
        token: int
        device_id: int = 0
        handle_type: str = "fabric"
        shareable_handle: int = 0
        superpod_id: int = 0
        fabric_handle: bytes = bytes(128)
        logical_bytes: int = 64
        mapping_bytes: int = 4096

    endpoint, worker = Mock(), Mock()
    tensor = SimpleNamespace(buffer=object(), byte_offset=0, nbytes=64)
    pd = A5Owner(SimpleNamespace(boot="d", role="decode"), 0)
    pd.start(0)
    ddr = V41CacheOffload(None, (endpoint,), None, None)
    ddr.worker = worker
    ddr.processes.append(Mock(exitcode=0))
    worker.export_buffer.side_effect = [Export(1), Export(2)]
    pd.register(worker, tensor, "kv")
    ddr._register_shard("kv", 0, endpoint, tensor)
    assert endpoint.call.call_args.args[1][1]["token"] == 2
    endpoint.stopped.value = False
    with pytest.raises(RuntimeError, match="did not retire"):
        ddr.close()
    worker.release_export.assert_not_called()
    endpoint.stopped.value = True
    first, second = (ddr.close, pd.release) if ddr_first else (pd.release, ddr.close)
    first()
    worker.release_export.assert_called_once_with(Export(2 if ddr_first else 1))
    second()
    assert worker.release_export.call_args_list[-1] == call(Export(1 if ddr_first else 2))
    pd.close()


def test_partial_native_import_held_until_clean_unmap(monkeypatch):
    from simpler import buffer_export
    from pypto_serving.serving.memory.tiering.simpler import NativeCopy

    monkeypatch.setattr(ctypes, "CDLL", Mock())
    monkeypatch.setattr(NativeCopy, "_call", Mock())
    monkeypatch.setattr(buffer_export, "BufferExport", SimpleNamespace)
    mapping = Mock()
    mapping.close.side_effect = [RuntimeError("unmap failed"), None]
    monkeypatch.setattr(buffer_export, "BufferMapping", Mock(side_effect=buffer_export.BufferImportError(mapping)))
    owner = NativeCopy(0)
    with pytest.raises(buffer_export.BufferImportError):
        owner.register("kv", {"device_id": 0})
    with pytest.raises(RuntimeError, match="unmap failed"):
        owner.close()
    assert "kv" in owner.regions
    owner.close()
    assert not owner.regions


@pytest.mark.parametrize("platform,windows,batch_copy",
                         [("a5", (None,), True), ("a5", (None, 128), False), ("a2a3", (None,), False)])
def test_native_copy_defaults(monkeypatch, platform, windows, batch_copy):
    from pypto_serving.serving.memory.tiering import native

    commands = []
    monkeypatch.setenv("ASCEND_HOME_PATH", "/unused")
    monkeypatch.setattr(native.subprocess, "run", lambda command, **_: commands.append(command))
    groups = tuple(SimpleNamespace(sliding_window=window) for window in windows)
    library, limits = native.build_copy_library(platform=platform, groups=groups)
    with library:
        assert ("-DPYPTO_A5_DDR_COPY" in commands[0]) is batch_copy
        assert limits == ({"store": 4 << 20, "load": 16 << 20} if batch_copy else None)


@pytest.mark.parametrize("enabled", [False, True])
def test_v41_executor_offload_assembly(monkeypatch, enabled):
    from pypto_serving.model.deepseek_v41 import npu_executor
    from pypto_serving.model.deepseek_v41.cache_offload import HISTORY_BACKINGS

    events = []
    model_runner = SimpleNamespace(preflight=lambda: 16, close=lambda: events.append("model"))
    failed_runner = SimpleNamespace(preflight=Mock(side_effect=RuntimeError("preflight failed")), closed=True)
    runners = iter((failed_runner, model_runner))
    offload = SimpleNamespace(close=lambda: events.append("offload"))

    def create_runner(*args, build_options, **kwargs):
        assert build_options.exportable_cache_fields == (frozenset(HISTORY_BACKINGS) if enabled else frozenset())
        return next(runners)

    create_offload = Mock(return_value=offload)

    monkeypatch.setattr(npu_executor, "V41ExecutionPlan", lambda *_: object())
    monkeypatch.setattr(npu_executor, "V41ModelRunner", create_runner)
    cache_groups = (SimpleNamespace(num_partitions=4, max_requests_per_partition=1),)
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    bindings = SimpleNamespace(cache_groups=cache_groups, segment_topology=SegmentTopology.for_decode(dp=4))
    record = SimpleNamespace(runtime=SimpleNamespace(kv_cache_groups=cache_groups, max_batch_size=4),
                             runtime_model=SimpleNamespace(extra={"model_dir": "model"}))
    executor = npu_executor.DeepSeekV41PyptoExecutor(
        device_ids=range(4), bindings=bindings, cache_offload_factory=create_offload if enabled else None)
    with pytest.raises(RuntimeError, match="preflight failed"):
        executor.register_model("model", record)
    assert executor.runtime_extensions() == () and not create_offload.called
    assert executor.register_model("model", record) == 16
    assert executor.runtime_extensions() == ((offload,) if enabled else ())
    assert create_offload.call_args_list == ([call(runner=model_runner)] if enabled else [])
    executor.close()
    assert events == (["offload", "model"] if enabled else ["model"])


def test_completion_releases_copy_refs_before_model_result_and_ignores_late_notifications():
    async def run():
        cache, tier, backend = fixture()
        backend.hold = True
        session = attach(tier)
        model = asyncio.get_running_loop().create_future()
        warm(cache, prompt(0, 129))
        assert tier.tier.inflight and any(b.ref_cnt for p in cache._group_pools.values() for b in p.blocks)
        await asyncio.to_thread(lambda: [f.set_result(dict(bytes=1, stopped=True, native_completed=True))
                                        for f in backend.waiting])
        await until(lambda: not tier.tier.inflight)
        assert not model.done() and all(not b.ref_cnt for p in cache._group_pools.values() for b in p.blocks)
        session._notify()
        await session.close()
        session._notify()
        session._consume()
        await asyncio.sleep(0)
        assert cache.tiering is None and tier.tier.used == 0
        model.set_result(None)
    asyncio.run(run())


def test_timeout_quarantines_endpoint_before_any_later_send():
    sent = []
    pipe = SimpleNamespace(send=sent.append, poll=lambda timeout: False)
    endpoint = Endpoint(pipe, None, SimpleNamespace(value=0), threading.Lock(),
                        SimpleNamespace(value=False), SimpleNamespace(value=False), SimpleNamespace(value=True))
    with pytest.raises(RuntimeError, match='response timeout'):
        endpoint.call('copy_batch')
    with pytest.raises(RuntimeError, match='quarantined'):
        endpoint.stop()
    assert len(sent) == 1 and not endpoint.stopped.value
    with pytest.raises(ValueError, match='largest page footprint'):
        SimplerBackend([], dict(tp=4, groups={'idx': (('k', 2, 7, 128, 0),)}), PAGESIZE)


@pytest.mark.parametrize("poisoned", [False, True])
def test_registration_error_only_allows_confirmed_cleanup(poisoned):
    sent = []
    replies = iter(((1, False, ("partial import", poisoned)), (2, True, None)))
    pipe = SimpleNamespace(send=sent.append, poll=lambda _: True, recv=lambda: next(replies))
    endpoint = Endpoint(pipe, None, SimpleNamespace(value=0), threading.Lock(),
                        SimpleNamespace(value=False), SimpleNamespace(value=False), SimpleNamespace(value=True))
    with pytest.raises(RuntimeError, match="partial import"):
        endpoint.call("register")
    with pytest.raises(RuntimeError, match="quarantined"):
        endpoint.call("copy_batch")
    if poisoned:
        with pytest.raises(RuntimeError, match="quarantined"):
            endpoint.call("stop")
        assert len(sent) == 1 and not endpoint.stopped.value
    else:
        endpoint.call("stop")
        assert len(sent) == 2 and endpoint.stopped.value


@pytest.mark.parametrize("poisoned", [False, True])
def test_export_is_released_only_after_cache_stop_ack(poisoned):
    from pypto_serving.serving.memory.tiering.owners import CacheCopyOwners

    sent, released = [], []
    replies = iter(((1, False, ("partial import", False)),
                    (2, False, ("unmap failed", poisoned)), (3, True, None)))
    pipe = SimpleNamespace(send=sent.append, poll=lambda _: True, recv=lambda: next(replies))
    endpoint = Endpoint(pipe, None, SimpleNamespace(value=0), threading.Lock(),
                        SimpleNamespace(value=False), SimpleNamespace(value=False), SimpleNamespace(value=True))

    def release(export):
        assert endpoint.stopped.value
        released.append(export)

    extension = CacheCopyOwners((endpoint,), None, None)
    extension.worker = SimpleNamespace(release_export=release)
    extension.exports.append("lease")
    extension.processes.append(SimpleNamespace(join=lambda _: None, exitcode=0))
    with pytest.raises(RuntimeError, match="partial import"):
        endpoint.call("register")
    if poisoned:
        with pytest.raises(RuntimeError, match="unmap failed"):
            extension.close()
        assert len(sent) == 2 and not released and extension.exports == ["lease"]
    else:
        extension.close()
        assert len(sent) == 3 and released == ["lease"] and not extension.exports


@pytest.mark.parametrize('started,spawned,failed',
                         [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_partial_startup_releases_pool_only_after_owner_ack(started, spawned, failed):
    async def run():
        _, tier, _ = fixture()
        session, events = attach(tier), []
        def stop(*args):
            events.append('owner')
            if failed:
                raise RuntimeError('stop unknown')
        session.cache, session._worker_started = None, started
        session.owners = [SimpleNamespace(started=SimpleNamespace(value=spawned),
                                         stopped=SimpleNamespace(value=False), stop=stop)]
        session.pool.close = lambda: events.append('pool')
        session.copy_library.cleanup = lambda: events.append('helper')
        if failed:
            with pytest.raises(RuntimeError, match='stop unknown'):
                await session.close()
            assert events == ['owner']
        else:
            await session.close()
            assert events == (['owner'] if spawned else []) + ['pool', 'helper']
    asyncio.run(run())


def test_drain_failure_stops_progress_thread_and_retains_pool():
    async def run():
        owner = Owner(failed=True)
        backend = SimplerBackend([owner], dict(tp=1, groups={'idx': (('k', 1, 2, 4, 0),)}), PAGESIZE)
        assert backend.reserve(1, ('idx', 0, 0))
        with pytest.raises(RuntimeError, match='unknown'):
            backend.store(1, ('idx', 0, 0)).result(2)
        _, tier, _ = fixture()
        tier.backend = backend
        session, freed = attach(tier), []
        tier.begin_close = lambda: (_ for _ in ()).throw(RuntimeError('drain failed'))
        session.pool.close = lambda: freed.append('pool')
        session.copy_library.cleanup = lambda: freed.append('helper')
        with pytest.raises(RuntimeError, match='drain failed'):
            await session.close()
        assert not backend.thread.is_alive() and backend.records and not freed
        assert not any(op == 'stop' for op, _ in owner.calls)
    asyncio.run(run())


@pytest.mark.parametrize("initialized", [0, 100002])
def test_copy_process_finalizes_only_its_own_acl(monkeypatch, initialized):
    from pypto_serving.serving.utils import native_buffers

    acl = Mock()
    acl.aclInit.return_value = initialized
    for fn in (acl.aclrtSetDevice, acl.aclrtCreateContext, acl.aclrtSetCurrentContext,
               acl.aclrtDestroyContext, acl.aclFinalize):
        fn.return_value = 0
    monkeypatch.setattr(native_buffers.ctypes, "CDLL", lambda _: acl)
    context = native_buffers.DeviceContext(0)
    context.close()
    context.finalize()
    context.finalize()
    assert acl.aclFinalize.call_count == int(initialized == 0)


def test_copy_owner_finishing_initialization_after_timeout_stops(monkeypatch):
    from pypto_serving.serving.memory.tiering import simpler
    release, closed = threading.Event(), []
    retired = SimpleNamespace(value=False)
    monkeypatch.setattr(simpler, 'DeviceContext', lambda _: SimpleNamespace(
        bind=lambda: None, close=lambda: closed.append('context'), finalize=lambda: closed.append('finalize')))
    monkeypatch.setattr(simpler, 'NativeCopy', lambda _: SimpleNamespace(
        initialize_pool=lambda _: release.wait(2), close=lambda: closed.append(True)))
    monkeypatch.setenv('PYPTO_WORKER_INIT_TIMEOUT', '0')
    monkeypatch.setattr(simpler.logger, 'exception', lambda *_: release.set())
    process_main = threading.Thread(target=simpler.serve_copy,
        args=(None, SimpleNamespace(close=lambda: None), {}, retired), daemon=True)
    process_main.start()
    try:
        process_main.join(2)
        assert not process_main.is_alive() and retired.value and closed == [True, 'context', 'finalize']
    finally:
        release.set()


@pytest.mark.parametrize('stage,rollback_fails', [
    ('context', False), ('attach', False), ('stream', False), ('import', False),
    ('prefault', False), ('register', False),
    ('helper', False), ('helper', True)])
def test_copy_owner_initialization_rolls_back_only_acquired_stages(monkeypatch, stage, rollback_fails):
    from simpler import buffer
    from pypto_serving.serving.memory.tiering import simpler
    events, retired = [], SimpleNamespace(value=False)
    def context(device):
        events.append('context')
        if stage == 'context':
            raise RuntimeError('ACL context unavailable')
        def bind():
            events.append('attach')
            if stage == 'attach':
                raise RuntimeError('attach failed')
        return SimpleNamespace(bind=bind, close=lambda: events.append('context-close'))
    monkeypatch.setattr(simpler, 'DeviceContext', context)
    def call(name, *args):
        events.append(name)
        if name == 'aclrtCreateStream':
            ctypes.cast(args[0], ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(1)
        return int((stage == 'stream' and name == 'aclrtCreateStream')
                   or (stage == 'register' and name == 'aclrtHostRegisterV2')
                   or (rollback_fails and name == 'aclrtHostUnregister'))
    acl = SimpleNamespace(**{name: (lambda *args, n=name: call(n, *args)) for name in (
        'aclrtCreateStream', 'aclrtDestroyStream', 'aclrtSynchronizeStream',
        'aclrtHostRegisterV2', 'aclrtHostUnregister')})
    def acquire(name):
        events.append(name)
        if stage == name:
            raise ValueError('injected ' + name)
        return SimpleNamespace(base=1, nbytes=4096, identity='pool')
    helper = SimpleNamespace(prefault_read=lambda *args: acquire('prefault'))
    if stage != 'helper':
        helper.copy_cache_batch = lambda *args: events.append('copy')
    monkeypatch.setattr(simpler.ctypes, 'CDLL', lambda name: acl if name == 'libascendcl.so' else helper)
    monkeypatch.setattr(simpler, '_descriptor', lambda wire: wire)
    monkeypatch.setattr(simpler, 'advise', lambda *args: None)
    monkeypatch.setattr(buffer, 'ImportRegistry', lambda _: SimpleNamespace(
        materialize=lambda _: acquire('import'), unregister=lambda _: events.append('unmap')))
    service = simpler.CopyService.__new__(simpler.CopyService)
    with pytest.raises(RuntimeError, match='ACL context' if stage == 'context' else 'initialization failed'):
        service.__init__(None, SimpleNamespace(close=lambda: None), {'copy_library': 'helper'}, retired)
    if stage == 'context':
        assert retired.value and not hasattr(service, 'thread')
        return
    service.thread.join(2)
    assert not service.thread.is_alive() and 'copy' not in events
    assert ('aclrtHostUnregister' in events) == (stage == 'helper')
    assert ('unmap' in events) == (stage not in ('attach', 'stream', 'import') and not rollback_fails)
    assert ('aclrtDestroyStream' in events) == (stage not in ('attach', 'stream') and not rollback_fails)
    if rollback_fails:
        assert not retired.value and isinstance(service.error, AttributeError)
        with pytest.raises(RuntimeError, match='not been safely retired'):
            service.close()
    else:
        assert retired.value
        service.close()
