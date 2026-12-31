# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optional engine lifecycle seam; ordinary serving imports no copy/runtime backend."""

import asyncio
from dataclasses import replace
from functools import partial
from mmap import PAGESIZE
import logging
import multiprocessing as mp
from pathlib import Path
import threading
import time

from .backend import SimplerBackend, endpoints
from .cache import TieredCache
from .native import build_copy_library
from .pool import allocate_pool
from .trace import OffloadTrace
from pypto_serving.tools.profile import profile_span

logger = logging.getLogger(__name__)


def initialize_loaded(executor):
    extensions = executor.runtime_extensions()
    if len(extensions) != 1:
        raise RuntimeError("cache offload requires one configured model extension")
    extensions[0].model_ready()


class Session:
    def __init__(self, core):
        self.core = core
        config = core.config
        self.a3 = config.executor_cls == "PyptoDeepSeekV41A3Executor"
        self.is_v41 = self.a3 or config.executor_cls == "PyptoDeepSeekV41Executor"
        if ((not self.is_v41 and config.executor_cls != "PyptoDeepSeekV4DSparkExecutor")
                or config.runtime_config.kv_offload_backend != "simpler"
                or not config.enable_prefix_cache):
            raise ValueError("DDR offload requires V4 DSpark or V4.1 prefix caching and the simpler backend")
        from pypto_serving.serving.utils.native_buffers import check_buffer_exports
        check_buffer_exports()
        capacity = config.runtime_config.kv_offload_bytes // PAGESIZE * PAGESIZE
        if capacity <= 0:
            raise ValueError("DDR pool is smaller than one physical page")
        self.ssd_capacity = config.runtime_config.kv_ssd_bytes // PAGESIZE * PAGESIZE
        if config.runtime_config.kv_ssd_bytes and not self.ssd_capacity:
            raise ValueError("SSD pool is smaller than one physical page")
        context = mp.get_context("spawn")
        self.owners = endpoints(context, len(config.worker_device_ids()))
        self.file_owner = None
        self.metadata = context.Queue(maxsize=1)
        self.cache = None
        self._worker_started = False
        self.trace = None
        self._loop = None
        self._failure = None
        self._notify_lock = threading.Lock()
        self._notified = False
        from .simpler import descriptor_wire
        self.offload_groups = tuple(group for group in config.runtime_config.kv_cache_groups
                                    if not self.is_v41 or group.prefix_cacheable)
        self.copy_library, self.batch_bytes = build_copy_library(platform=config.platform, groups=self.offload_groups)
        try:
            self.pool = allocate_pool(capacity)
        except BaseException:
            self.copy_library.cleanup()
            raise
        self.pool_wire = descriptor_wire(self.pool.to_descriptor())
        self.pool_wire["copy_library"] = str(Path(self.copy_library.name) / "libcache_copy.so")
        if self.ssd_capacity:
            self.file_owner, = endpoints(context, 1)
            self.pool_wire["ssd"] = (self.file_owner.child, config.runtime_config.kv_ssd_path, self.ssd_capacity)

    def configure(self, config):
        kwargs = dict(config.executor_kwargs)
        options = dict(endpoints=self.owners, metadata=self.metadata, pool=self.pool_wire)
        if self.a3:
            from pypto_serving.model.deepseek_v41_a3.cache_offload import A3CacheOffload
            kwargs["cache_offload_factory"] = partial(A3CacheOffload, **options)
        elif self.is_v41:
            from pypto_serving.model.deepseek_v41.cache_offload import V41CacheOffload
            kwargs["cache_offload_factory"] = partial(V41CacheOffload, **options)
        else:
            from pypto_serving.model.deepseek_dspark.cache_offload import CacheOffloadExtension
            previous = kwargs.get("runner_extension_factory")
            kwargs["runner_extension_factory"] = partial(CacheOffloadExtension, previous=previous, **options)
        return replace(config, executor_kwargs=kwargs)

    def worker_starting(self):
        self._worker_started = True

    async def start(self):
        for owner in self.owners:
            owner.child.close()
        if self.file_owner is not None:
            self.file_owner.child.close()
        geometry = await asyncio.to_thread(self.metadata.get, timeout=30)
        manager = self.core.kv_cache_manager
        expected = {group.name for group in self.offload_groups} if self.is_v41 else set(manager.group_names)
        if (geometry["ranks"] != len(self.owners) or geometry["tp"] <= 0
                or (self.a3 and geometry["tp"] != self.core.config.executor_kwargs["tp_size"])
                or manager.group_partition_count * geometry["tp"] != len(self.owners)
                or set(geometry["groups"]) != expected):
            raise RuntimeError("offload worker/cache-manager geometry mismatch")
        self.trace = OffloadTrace.from_env()
        backend = SimplerBackend(self.owners, geometry, self.pool.nbytes, trace=self.trace,
                                 batch_bytes=self.batch_bytes, restore_windows=self.file_owner is not None)
        self._loop = asyncio.get_running_loop()
        self._failure = self._loop.create_future()
        self.cache = TieredCache(manager, backend, backend.capacity, trace=self.trace, notify=self._notify)
        if self.file_owner is not None:
            from .archive import SSDArchive

            try:
                self.cache.archive = SSDArchive(self.cache.tier, self.file_owner, self.ssd_capacity,
                                                write_bytes=self.batch_bytes["store"])
            except BaseException:
                await asyncio.to_thread(backend.close)
                self.cache = None
                raise
        backend.set_notify(self._notify)
        manager.tiering = self.cache
        if self.trace is not None:
            self.trace.emit("ready", capacity_bytes=self.pool.nbytes, ranks=geometry["ranks"], fanout=backend.fanout,
                            tp=geometry["tp"], groups=geometry["groups"])
            self.trace.snapshot(self.cache, force=True)
        logger.info("kv_offload_ready backend=simpler capacity_bytes=%d ssd_bytes=%d ranks=%d tp=%d",
                    backend.capacity, self.ssd_capacity, geometry["ranks"], geometry["tp"])

    def _notify(self):
        with self._notify_lock:
            if self._loop is None or self._notified:
                return
            self._notified = True
            self._loop.call_soon_threadsafe(self._consume)

    def _consume(self):
        with self._notify_lock:
            self._notified = False
            if self._loop is None:
                return
        try:
            with profile_span("tiering.progress", cat="tiering", level="verbose"):
                self.cache.progress()
        except Exception as error:
            # Wake clients and remove readiness without claiming native stop.
            self.core._running = False
            if not self._failure.done():
                self._failure.set_result(error)
            for context in self.core._request_contexts.values():
                context.queue.put_nowait(RuntimeError(f"DDR cache progress failed: {error}"))
            logger.exception("DDR cache completion failed; retained allocations require confirmed retirement")

    async def wait_worker_release(self, released):
        waiter = asyncio.create_task(released.wait())
        try:
            await asyncio.wait((waiter, self._failure), return_when=asyncio.FIRST_COMPLETED)
            if self._failure.done():
                error = self._failure.result()
                raise RuntimeError(f"DDR cache progress failed: {error}") from error
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    async def close(self):
        try:
            await self._close()
        finally:
            if self.cache is not None:
                self.cache.backend.set_notify(None)
            with self._notify_lock:
                self._loop = None
            if self.trace is not None:
                if self.cache is not None:
                    self.trace.snapshot(self.cache, force=True)
                self.trace.close()

    async def _close(self):
        if self.cache is None:
            if self._worker_started:
                await asyncio.gather(*(asyncio.to_thread(owner.stop) for owner in self.owners
                                       if owner.started.value and not owner.stopped.value))
            self.release_storage()
            return
        drained = False
        try:
            self.cache.begin_close()
            deadline = time.monotonic() + 120
            previous = None
            while not self.cache.close_ready():
                tier = self.cache.tier
                progress = tier.used, len(tier.inflight), len(tier.retiring), len(self.cache.loads)
                now = time.monotonic()
                if progress != previous:
                    previous, deadline = progress, now + 120
                elif now >= deadline:
                    raise RuntimeError("DDR drain incomplete; owner allocations remain retained")
                await asyncio.sleep(.002)
            drained = True
        finally:
            try:
                if self.cache.archive is not None:
                    await asyncio.to_thread(self.cache.archive.close)
                await asyncio.to_thread(self.cache.backend.close)
            except BaseException as error:
                if drained:
                    self.cache.tier.error = error
                    raise
                logger.exception("DDR backend shutdown also failed; preserving the drain error")
        self.release_storage()
        self.cache.tier.finish_close()
        self.core.kv_cache_manager.tiering = None
        if self.trace is not None:
            self.trace.emit("shutdown", resources_closed=True)
        logger.info("kv_offload_closed counters=%s", self.cache.tier.counters)

    def release_storage(self):
        """Release local backing only after the copy and file owners have exited."""
        if self.file_owner is not None:
            self.file_owner.parent.close()
            self.file_owner.child.close()
        self.pool.close()
        self.copy_library.cleanup()
