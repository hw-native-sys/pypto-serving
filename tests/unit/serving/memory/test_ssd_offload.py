# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import ctypes
import errno
from mmap import PAGESIZE, mmap
import multiprocessing as mp
import os
from threading import Event
import time
from types import SimpleNamespace

import pytest

from pypto_serving.config.types import KVCacheGroupSpec, KVCacheSpec
from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError, KvCacheManager
from pypto_serving.serving.memory.tiering.archive import SSDArchive
from pypto_serving.serving.memory.tiering.backend import SimplerBackend, endpoints
from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.memory.tiering.ssd import FileLane
from tests.unit.serving.memory.test_offload_backend import Owner


class MemoryOwner(Owner):
    def __init__(self, backing, rank):
        super().__init__()
        self.backing = backing
        self.data = bytearray((rank + i // 64) % 256 for i in range(1024))

    def call(self, operation, payload=None):
        if operation == "copy_batch":
            direction, pages = payload
            for _, base, _, spans in pages:
                for _, device, host, count, rows, pitch in spans:
                    for row in range(rows):
                        src = device + row * pitch
                        dst = base + host + row * count
                        if direction == "store":
                            self.backing[dst:dst + count] = self.data[src:src + count]
                        else:
                            self.data[src:src + count] = self.backing[dst:dst + count]
        return super().call(operation, payload)


def until(cache, predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        cache.progress()
        assert time.monotonic() < deadline, "SSD progress timed out"
        time.sleep(.001)


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="requires Linux direct I/O")
@pytest.mark.parametrize("read_error", [False, True])
def test_ssd_mixed_prefix_and_shared_cancel(tmp_path, monkeypatch, read_error):
    names = ("c1a", "c2a")
    groups = tuple(KVCacheGroupSpec(name, (0,), KVCacheSpec(128, 128, 1), 8, num_partitions=2)
                   for name in names)
    manager = KvCacheManager(enable_prefix_cache=True)
    manager.init_groups(groups, max_batch_size=2)
    geometry = dict(tp=1, groups={name: (("packed", 1, 8, 64, i * 512),) for i, name in enumerate(names)})
    owner, = endpoints(mp.get_context("spawn"), 1)
    with mmap(-1, 8 * PAGESIZE) as backing:
        pool = SimpleNamespace(base=ctypes.addressof(ctypes.c_char.from_buffer(backing)), nbytes=len(backing))
        try:
            lane = FileLane(pool, owner.child, tmp_path, 8 * PAGESIZE)
        except OSError as error:
            if error.errno in (errno.EINVAL, errno.EOPNOTSUPP):
                pytest.skip(f"test filesystem lacks direct I/O or hole-punch: {error}")
            raise
        ranks = [MemoryOwner(backing, rank) for rank in range(2)]
        backend = SimplerBackend(ranks, geometry, len(backing), restore_windows=True)
        cache = TieredCache(manager, backend, backend.capacity)
        archive = cache.archive = SSDArchive(cache.tier, owner, 8 * PAGESIZE, write_bytes=2 * PAGESIZE)
        tokens = list(range(385))
        hashes = manager.compute_group_block_hashes(tokens)
        keys = [(name, hashes[name][i]) for i in range(3) for name in names]
        try:
            for i, (name, value) in enumerate(keys):
                source = name, 0, i // 2
                pin = manager.pin_cached_group_blocks({}, 0)
                cache.tier.capture((name, value), source, 64, pin, charge=PAGESIZE)
            until(cache, lambda: all(archive.lookup(key) for key in keys))
            assert all(cache.tier.lookup(key) is None for key in keys[:2])
            assert all(cache.tier.lookup(key) for key in keys[2:])
            assert not any(p.readers for p in cache.tier.pages.values())

            # The middle logical page is already in the destination HBM. A
            # single restore uses SSD for the first page and DDR for the last.
            resident, pin = manager.reserve_group_restore_pages(keys[2:4], 1, headroom=0)
            for (name, value), block in resident.items():
                manager._cache_group_block(manager._group_pools[name], 1, block, value)
            manager.release_group_block_snapshot(pin)

            def no_capacity(*args, **kwargs):
                raise KVCacheCapacityError("targets unavailable")

            with monkeypatch.context() as fault:
                fault.setattr(manager, "reserve_group_restore_pages", no_capacity)
                assert cache.prepare("full", hashes, len(tokens), maximum=384, partition=1) == (True, None)
                assert not cache.loads and not cache.tier.error
            if read_error:
                transfer = lane.file.transfer

                def fail_read(pool, operation, *args):
                    if operation == "read":
                        raise OSError("test read failure")
                    return transfer(pool, operation, *args)

                monkeypatch.setattr(lane.file, "transfer", fail_read)
            for request in ("cancel", "keep"):
                assert cache.prepare(request, hashes, len(tokens), maximum=384, partition=1) == (False, None)
            assert len(cache.loads) == 4
            cache.cancel("cancel")
            assert all(load.block.ref_cnt and load.waiters == {"keep"} for load in cache.loads.values())
            until(cache, lambda: not cache.pending["keep"].remaining)
            assert cache.prepare("keep", hashes, len(tokens), maximum=384, partition=1) == (
                True, None if read_error else 1)
            tables, hit, _ = manager.acquire_group_prefix_blocks("keep", hashes, max_cache_hit_tokens=384,
                                                                  preferred_partition=1)
            assert hit == (0 if read_error else 384)
            if not read_error:
                for group, ids in tables.items():
                    base = 512 * names.index(group)
                    for i in (0, 2):
                        dst = base + 64 * ids[i]
                        assert ranks[1].data[dst:dst + 64] == ranks[0].data[base + 64*i:base + 64*(i + 1)]
            manager.release_all_group_requests("keep")
            assert not cache.loads and all(not entry.readers for entry in archive.entries.values())
            if not read_error:
                added = [("c1a", f"new-{i}") for i in range(3)]
                for i, key in enumerate(added):
                    pin = manager.pin_cached_group_blocks({}, 0)
                    cache.tier.capture(key, ("c1a", 0, i + 4), 64, pin, charge=PAGESIZE)
                until(cache, lambda: all(archive.lookup(key) for key in added))
                assert archive.evictions == 1 and archive.lookup(keys[2]) is None
                assert all(archive.lookup(key) for key in keys[:2])

                # A pure SSD hit must make progress with no other copy in flight.
                assert all(cache.tier.lookup(key) is None for key in keys[:2])
                wake = Event()
                cache.tier.notify = wake.set
                backend.set_notify(wake.set)
                assert cache.prepare("ssd-only", hashes, len(tokens), maximum=128, partition=0) == (False, None)
                while cache.pending["ssd-only"].remaining:
                    assert wake.wait(5), "SSD-only LOAD did not notify"
                    wake.clear()
                    cache.progress()
                assert cache.prepare("ssd-only", hashes, len(tokens), maximum=128, partition=0) == (True, 0)
            cache.begin_close()
            until(cache, cache.close_ready)
        finally:
            archive.close()
            lane.close()
            backend.close()
            owner.parent.close()
        assert not list(tmp_path.iterdir())


def test_window_requires_a_backend_owned_lease_and_holds_on_unknown_completion():
    owner = Owner(failed=True)
    backend = SimplerBackend([owner], dict(tp=1, groups={"g": (("k", 1, 4, 64, 0),)}),
                             8 * PAGESIZE, restore_windows=True)
    window = backend.restore_windows[0]
    try:
        copies = ((1, ("g", 0, 0), "r"),)
        with pytest.raises(ValueError, match="unknown DDR restore window"):
            backend.load_window(SimpleNamespace(**vars(window)), copies)
        loaded, = backend.load_window(window, copies)
        with pytest.raises(RuntimeError, match="native result unknown"):
            loaded.result(2)
    finally:
        with pytest.raises(RuntimeError, match="uncertain"):
            backend.close()
    assert not any(command == "stop" for command, _ in owner.calls)
