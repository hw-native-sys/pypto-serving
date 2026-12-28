# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for POST /reset_prefix_cache across KV cache, server, PD, and router."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from pypto_serving.config.types import GenerateConfig, KVCacheGroupSpec, KVCacheSpec
from pypto_serving.pd.integration import Server as PDServer
from pypto_serving.router.app import ServingRouter
from pypto_serving.router.config import ReplicaSpec, RouterConfig
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.serving.server.server import ServingServer


def test_single_pool_reset_prefix_cache_lifecycle():
    mgr = KvCacheManager(num_blocks=8, block_size=4, enable_prefix_cache=True)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    blocks = mgr.allocate_blocks(2)
    assert blocks is not None
    mgr.request_blocks["req-1"] = blocks
    hashes = [h for _, h in mgr._iter_token_block_hashes(tokens, 4)]
    mgr.cache_block_ids([b.block_id for b in blocks], hashes, 0, 2)

    # Busy while req-1 holds blocks.
    assert mgr.can_reset_prefix_cache() is False
    assert mgr.reset_prefix_cache() is None
    assert len(mgr.hash_to_block) == 2

    mgr.release_request("req-1")
    assert mgr.can_reset_prefix_cache() is True
    cleared = mgr.reset_prefix_cache()
    assert cleared == 2
    assert len(mgr.hash_to_block) == 0
    assert all(b.block_hash is None for b in mgr.blocks)
    assert mgr.get_computed_blocks(tokens) == []
    assert mgr.reset_prefix_cache() == 0

    # Blocks remain allocatable and cacheable again after reset.
    reallocated = mgr.allocate_blocks(2)
    assert reallocated is not None and len(reallocated) == 2
    mgr.request_blocks["req-2"] = reallocated
    mgr.release_request("req-2")


def test_grouped_pool_reset_prefix_cache_and_tiering_guard():
    groups = (
        KVCacheGroupSpec("history", (0,), KVCacheSpec(4, 4, 1), 8, num_partitions=2),
        KVCacheGroupSpec("window", (0,), KVCacheSpec(4, 4, 1), 8, num_partitions=2, sliding_window=8),
    )
    mgr = KvCacheManager(block_size=4, enable_prefix_cache=True)
    mgr.init_groups(groups, max_batch_size=4, primary_num_blocks=8)

    tokens = [10, 11, 12, 13, 14, 15, 16, 17]
    hashes = mgr.compute_group_block_hashes(tokens)
    mgr.ensure_group_blocks("req-1", 8, partition=0)
    mgr.cache_group_blocks("req-1", hashes, 8, {})
    assert mgr.reset_prefix_cache() is None

    mgr.release_all_group_requests("req-1")
    rev_before = list(mgr._group_revisions)
    cleared = mgr.reset_prefix_cache()
    assert cleared is not None and cleared > 0
    assert mgr._group_revisions == [r + 1 for r in rev_before]
    for pool in mgr._group_pools.values():
        assert len(pool.hash_to_block) == 0
        assert all(b.block_hash is None for b in pool.blocks)
    _, hit, _ = mgr.acquire_group_prefix_blocks("q", hashes, max_cache_hit_tokens=7)
    assert hit == 0

    mgr.tiering = object()
    with pytest.raises(RuntimeError, match="tiering"):
        mgr.reset_prefix_cache()


def test_serving_server_reset_prefix_cache_http():
    engine = MagicMock()
    engine.metrics = None
    engine.is_ready.return_value = True
    engine.reset_prefix_cache.return_value = 12
    server = ServingServer(engine, "test-model", GenerateConfig())
    client = TestClient(server.app)

    resp = client.post("/reset_prefix_cache")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "cleared_blocks": 12}

    engine.reset_prefix_cache.return_value = None
    resp = client.post("/reset_prefix_cache")
    assert resp.status_code == 409

    engine.is_ready.return_value = False
    resp = client.post("/reset_prefix_cache")
    assert resp.status_code == 503


def test_pd_server_reset_prefix_cache_guards():
    server = object.__new__(PDServer)
    server.service = SimpleNamespace(
        role="prefill",
        is_ready=lambda: True,
        requests={},
        pins=SimpleNamespace(active={}),
        gated={},
        chunks={},
    )
    server.real_engine = MagicMock()
    server.real_engine.reset_prefix_cache.return_value = 42

    resp = asyncio.run(server._reset_prefix_cache())
    assert resp.status_code == 200
    assert b'"cleared_blocks":42' in resp.body

    server.service.requests["r1"] = object()
    resp = asyncio.run(server._reset_prefix_cache())
    assert resp.status_code == 409

    server.service.requests.clear()
    server.service.is_ready = lambda: False
    resp = asyncio.run(server._reset_prefix_cache())
    assert resp.status_code == 503


def test_router_reset_prefix_cache_fanout():
    calls = []

    class FakeProbeClient:
        def __init__(self, status_code=200):
            self.status_code = status_code

        async def post(self, url, timeout=30.0):
            calls.append(url)
            return SimpleNamespace(
                status_code=self.status_code,
                json=lambda: {"status": "ok", "cleared_blocks": 5},
                text="ok",
            )

        async def aclose(self):
            pass

    cfg = RouterConfig(
        replicas=(
            ReplicaSpec(name="p0", host="127.0.0.1", port=18001, role="prefill"),
            ReplicaSpec(name="d0", host="127.0.0.1", port=18002, role="decode"),
        ),
    )
    probe = FakeProbeClient(200)
    router = ServingRouter(cfg, client_factory=lambda _c: probe)
    router.sessions.pin("sess-1", "p0")
    client = TestClient(router.app)

    resp = client.post("/reset_prefix_cache")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["cleared_sessions"] == 1
    assert len(router.sessions) == 0
    assert set(calls) == {
        "http://127.0.0.1:18001/reset_prefix_cache",
        "http://127.0.0.1:18002/reset_prefix_cache",
    }

    # Reject while in-flight requests exist.
    router.registry.state("p0").outstanding = 1
    resp = client.post("/reset_prefix_cache")
    assert resp.status_code == 409


def test_router_gates_requests_during_reset_and_preserves_error_precedence():
    import asyncio
    from pypto_serving.router.app import ServingRouter
    from pypto_serving.router.config import ReplicaSpec, RouterConfig

    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()

        class SlowResetClient:
            async def post(self, url, timeout=30.0):
                entered.set()
                await release.wait()
                code = 502 if "18001" in url else 409
                return SimpleNamespace(status_code=code, json=lambda: {"status": "err"}, text="err")

            async def aclose(self):
                pass

        cfg = RouterConfig(
            replicas=(
                ReplicaSpec(name="p0", host="127.0.0.1", port=18001, role="prefill"),
                ReplicaSpec(name="d0", host="127.0.0.1", port=18002, role="decode"),
            ),
        )
        router = ServingRouter(cfg, client_factory=lambda _c: SlowResetClient())
        reset_task = asyncio.create_task(router._reset_prefix_cache(SimpleNamespace(headers={})))
        await asyncio.wait_for(entered.wait(), 2)
        assert router._resetting_prefix_cache is True

        # New inference admission is gated with 409 while reset is running.
        handler = router._make_handler("/v1/completions")
        gated_resp = await handler(SimpleNamespace(headers={}))
        assert gated_resp.status_code == 409

        release.set()
        reset_resp = await reset_task
        assert router._resetting_prefix_cache is False
        # 502 takes precedence over 409.
        assert reset_resp.status_code == 502

    asyncio.run(run())
