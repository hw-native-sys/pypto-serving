# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Basic configuration, routing and request lifecycle checks for PD."""

import asyncio
from dataclasses import replace
import json

import httpx
import msgspec
import pytest
from starlette.requests import Request

from pypto_serving.pd.protocol import (DECODE_RESERVATION, LINK_PENDING_HEADER, PREFILL_REPLAY,
                                      PREFILL_REPLAY_UNCERTAIN, Binding, Component, Contract, Node, Topology)
from pypto_serving.pd.reservation_queue import ReservationQueue, ReservationWaiter
from pypto_serving.router.app import ServingRouter
from pypto_serving.router.config import ReplicaSpec, RouterConfig


def config(p=1, d=1):
    return RouterConfig(replicas=tuple(ReplicaSpec(f"{role[0]}{i}", f"{role[0]}{i}", 8000, role=role)
        for role, count in (("prefill", p), ("decode", d)) for i in range(count)),
        pd_options={"capacity": 1, "handoff_timeout": 0.04, "request_timeout": 1},
        observability={"enabled": False}, health_interval_seconds=60)


def request(payload, disconnect=None):
    body = json.dumps(payload).encode()
    async def receive():
        nonlocal body
        if body is not None:
            message, body = {"type": "http.request", "body": body}, None
            return message
        await (disconnect if disconnect is not None else asyncio.Event()).wait()
        return {"type": "http.disconnect"}
    return Request({"type": "http", "method": "POST", "path": "/v1/completions",
                    "headers": [(b"x-session-id", b"conversation")]}, receive)


class Peers:
    def __init__(self, cfg):
        contract = Contract("model", "model", "layout", (Component("kv", "kv", "kv"),))
        self.nodes = {r.name: Node(r.name, r.role, "boot-" + r.name, contract, "registry-" + r.name,
                                  Topology.for_tp(4, 1)) for r in cfg.replicas}
        self.calls, self.requests, self.errors = [], [], {}
        self.timeouts = {}
        self.link_hold = self.p_hold = self.d_stream = self.stream_body = None
        self.abort_status = 200

    async def handle(self, req):
        name, path = req.url.host, req.url.path
        self.calls.append((name, path))
        if name in self.timeouts:
            raise self.timeouts[name]
        if path.endswith("descriptor"):
            return httpx.Response(200, json=msgspec.to_builtins(self.nodes[name]))
        if path.endswith("/link"):
            if self.link_hold is not None:
                await self.link_hold.wait()
            return httpx.Response(200, json={"ready": True})
        if path.endswith("abort"):
            if self.p_hold is not None:
                self.p_hold.set()
            return httpx.Response(self.abort_status, json={"accepted": True})
        self.requests.append(req)
        context = json.loads(req.headers["x-pd-context"])
        binding = msgspec.convert(context["binding"], Binding)
        binding.check(self.nodes[name], self.nodes[name].role)
        if self.nodes[name].role == "prefill" and self.p_hold is not None:
            await self.p_hold.wait()
        if name in self.errors:
            return self.errors[name]
        if self.nodes[name].role == "prefill":
            return httpx.Response(200, json={"request": binding.request, "status": "ready"})
        if json.loads(req.content).get("stream"):
            if self.d_stream is not None:
                return httpx.Response(200, stream=self.d_stream)
            content = self.stream_body or 'data: {"choices":[{"text":"answer"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=content, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"text": "answer"}]})

    def router(self, cfg):
        return ServingRouter(cfg, client_factory=lambda _: httpx.AsyncClient(
            transport=httpx.MockTransport(self.handle), timeout=1))


def assert_idle(router):
    assert not router.proxy.active
    assert all(s.outstanding == 0 for s in router.registry.states)


def test_default_pd_client_reaches_nodes_despite_ambient_proxy(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from pypto_serving.router.app import default_client_factory

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"direct":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    async def run():
        async with default_client_factory(config()) as client:
            response = await client.post(f"http://127.0.0.1:{server.server_port}/v1/completions", json={})
            assert response.status_code == 200 and response.json() == {"direct": True}
    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("outcome", ["release", "cancel", "unconfirmed"])
def test_decode_retry_retires_the_attempt_before_requeue(outcome):
    async def run():
        cfg = config()
        cfg.pd_options.update(reservation_retry_position=1, capacity=4, prefill_inflight_limit=1)
        peers = Peers(cfg)
        peers.errors = {name: httpx.Response(503, json={"code": "capacity_exhausted", "stage": DECODE_RESERVATION})
                        for name in peers.nodes}
        if outcome == "unconfirmed":
            peers.abort_status = 503
        router = peers.router(cfg)
        disconnect = asyncio.Event()
        async with router.app.router.lifespan_context(router.app):
            queue = router.proxy.reservations
            task = asyncio.create_task(router.proxy.forward(request({}, disconnect), "/v1/completions"))
            if outcome in ("release", "cancel"):
                while not queue.pending and not task.done():
                    await asyncio.sleep(0)
                assert queue.pending and all(state.outstanding == 0 for state in router.registry.states)
                if outcome == "release":
                    peers.errors.clear()
                    queue.released()
                else:
                    disconnect.set()
            response = await asyncio.wait_for(task, 3)
            attempts = [json.loads(req.headers["x-pd-context"])["binding"]["request"]
                        for req in peers.requests if req.url.host == "d0"]
            assert sorted(host for host, path in peers.calls if path.endswith("/abort")) == ["d0", "p0"]
            assert len(set(attempts)) == len(attempts) == (2 if outcome == "release" else 1)
            assert response.status_code == {"release": 200, "cancel": 499, "unconfirmed": 503}[outcome]
            if outcome == "unconfirmed":
                assert json.loads(response.body)["code"] == "pd_retirement_unconfirmed"
            assert router.registry.total_routed() == 1
            assert sum(state.routed for state in router.registry.states) == 2 * len(attempts)
            assert not queue
            assert_idle(router)
    asyncio.run(run())


def test_prefill_timeout_precedes_full_queue(monkeypatch):
    from pypto_serving.pd.coordinator import _PrefillAtCapacity

    async def run():
        cfg = config()
        proxy = Peers(cfg).router(cfg).proxy

        async def blocked(request, path, owner, payload, session_id, waiter, deadline, **kwargs):
            proxy.reservations.put(ReservationWaiter())
            monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: deadline)
            raise _PrefillAtCapacity

        monkeypatch.setattr(proxy, "_attempt", blocked)
        response = await proxy.forward(request({}), "/v1/completions")
        assert json.loads(response.body)["message"] == "Timed out waiting for PD admission capacity"
    asyncio.run(run())


def test_retry_priority_advances_to_a_protected_head():
    async def run():
        queue = ReservationQueue(8, 5)
        waiter = ReservationWaiter()
        ahead = [ReservationWaiter() for _ in range(5)]
        for other in ahead:
            queue.put(other)
        for position in range(5, 0, -1):
            queue.put(waiter, rejected=True)
            assert queue.pending[position - 1] is waiter
            if position > 1:
                queue.leave(waiter)
        assert queue.take(waiter) and not queue.take(ahead[0])
        queue.leave(waiter)
        assert queue.take(ahead[0])
    asyncio.run(run())


def test_full_prefill_window_only_blocks_retries_for_its_model():
    async def run():
        full = {"a"}
        queue = ReservationQueue(4, 1, can_start=lambda model: model not in full)
        head, other = ReservationWaiter(model="a"), ReservationWaiter(model="b")
        queue.put(head, rejected=True)
        retry = ReservationWaiter(model="a")
        queue.put(retry, generation=queue.generation, rejected=True)
        queue.put(other)
        assert queue.take(other) and head.queued and retry.queued
        full.clear()
        queue.wake_next()
        assert queue.take(head)
        queue.leave(head)
        queue.put(other)
        assert not queue.take(other)  # The retry now has a free Prefill slot and retains priority.
        queue.released()
        assert queue.take(retry)
    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_json_and_sse_generation(stream):
    async def run():
        cfg = config()
        cfg.pd_options.update(capacity=4, prefill_inflight_limit=1, handoff_timeout=1)
        peers = Peers(cfg)
        if stream:
            peers.p_hold = asyncio.Event()
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"stream": stream}), "/v1/completions")
            assert response.status_code == 200 and response.headers["x-session-id"] == "conversation"
            if stream:
                first = await anext(response.body_iterator)
                assert "answer" in first and not peers.p_hold.is_set()
                pending = asyncio.create_task(router.proxy.forward(request({}), "/v1/completions"))
                while not router.proxy.reservations.pending and not pending.done():
                    await asyncio.sleep(0)
                assert not pending.done() and len(peers.requests) == 2
                peers.p_hold.set()
                assert (await asyncio.wait_for(pending, 2)).status_code == 200
                assert [s.outstanding for s in router.registry.states] == [0, 1]
                body = first + "".join([part async for part in response.body_iterator])
                assert body.endswith("data: [DONE]\n\n")
            else:
                assert json.loads(response.body)["choices"][0]["text"] == "answer"
            assert_idle(router)
            assert not any(path.endswith("abort") for _, path in peers.calls)
    asyncio.run(run())


@pytest.mark.parametrize("timeout", [
    pytest.param(httpx.ReadTimeout("busy with a long-input burst"), id="httpx-read-timeout"),
    pytest.param(asyncio.TimeoutError(), id="probe-deadline"),
])
def test_busy_node_probe_read_timeout_keeps_the_last_good_snapshot(timeout):
    async def run():
        cfg = config()
        peers = Peers(cfg)
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            peers.timeouts["p0"] = timeout
            await router.health.probe_once()
            assert router.proxy.nodes.get("p0") is not None
            assert any(p is not None and p.node_id == "p0" for p, _ in router.proxy.pairs())
            # A refused connection is proof of death, not evidence of load.
            peers.timeouts["p0"] = httpx.ConnectError("gone")
            await router.health.probe_once()
            assert router.proxy.nodes.get("p0") is None
            assert not any(pair is not None for pair in router.proxy.pairs())
    asyncio.run(run())


def test_busy_node_is_evicted_once_the_grace_period_expires(monkeypatch):
    from pypto_serving.pd import coordinator as coordinator_module

    monkeypatch.setattr(coordinator_module, "PROBE_READ_TIMEOUT_GRACE_SECONDS", -1.0)

    async def run():
        cfg = config()
        peers = Peers(cfg)
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            peers.timeouts["p0"] = httpx.ReadTimeout("busy")
            await router.health.probe_once()
            assert router.proxy.nodes.get("p0") is None
    asyncio.run(run())


def test_transient_probe_transport_error_does_not_demote_before_retries_exhaust():
    async def run():
        cfg = config()
        peers = Peers(cfg)
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            original_get = router.proxy.probe_client.get
            attempts = 0
            saw_unready = False

            async def flaky_get(url, **kwargs):
                nonlocal attempts, saw_unready
                if url.startswith("http://p0"):
                    attempts += 1
                    if attempts == 1:
                        raise httpx.RemoteProtocolError("stale keep-alive closed")
                    saw_unready = router.proxy.nodes.get("p0") is None
                    raise httpx.ReadTimeout("busy after reconnect")
                return await original_get(url, **kwargs)

            router.proxy.probe_client.get = flaky_get
            try:
                await router.health.probe_once()
            finally:
                router.proxy.probe_client.get = original_get

            assert attempts == 2
            assert not saw_unready
            assert router.proxy.nodes.get("p0") is not None
            assert router.registry.state("p0").ready
    asyncio.run(run())


def test_health_cycle_is_bounded_when_a_probe_hangs(monkeypatch):
    from pypto_serving.router import routing

    monkeypatch.setattr(routing, "HEALTH_CYCLE_DEADLINE_SECONDS", 0.05)
    cfg = replace(config(), health_interval_seconds=0.01)
    peers = Peers(cfg)
    router = peers.router(cfg)

    async def run():
        async def hang(*_args):
            await asyncio.sleep(3600)

        monkeypatch.setattr(router.health, "_probe", hang)
        started = asyncio.get_event_loop().time()
        await router.health.probe_once()
        assert asyncio.get_event_loop().time() - started < 1.0

    asyncio.run(run())


def test_pending_descriptors_allow_verification_but_not_admission():
    async def run():
        cfg = config()
        peers = Peers(cfg)
        verified = False
        delayed, arrived, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def handle(req):
            if req.url.path.endswith("/link"):
                if verified:
                    await arrived.wait()
                return httpx.Response(200 if verified else 503, json={"ready": verified})
            if delayed.is_set() and req.url.host == "p0":
                arrived.set()
                await resume.wait()
            node = msgspec.structs.replace(peers.nodes[req.url.host], healthy=False)
            return httpx.Response(503, headers={LINK_PENDING_HEADER: "1"}, json=msgspec.to_builtins(node))

        peers.handle = handle
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            await asyncio.gather(*router.proxy.link_checks.values())
            assert not router.proxy.pairs() and not any(s.ready for s in router.registry.states)
            verified = True
            await router.health.probe_once()
            delayed.set()
            late = router.health.probe_node(router.registry.state("p0"))
            await asyncio.gather(*router.proxy.link_checks.values())
            resume.set()
            await late
            assert len(router.proxy.pairs()) == 1 and all(not s.failures for s in router.registry.states)
            verified = False
            await router.health.probe_once()
            assert not router.proxy.pairs()
    asyncio.run(run())


@pytest.mark.parametrize("provider", ("mooncake", "hccs", "fabric_v2"))
def test_pool_rotation_health_and_new_boot(provider):
    async def run():
        cfg = config(2, 2)
        cfg = replace(cfg, pd_options={**cfg.pd_options, "provider": provider})
        peers = Peers(cfg)
        peers.nodes = {name: msgspec.structs.replace(node, provider=provider) for name, node in peers.nodes.items()}
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            assert (await router._health()).status_code == 200
            assert json.loads((await router._list_models()).body)["data"][0]["id"] == "model"
            for _ in range(4):
                assert (await router.proxy.forward(request({}), "/v1/completions")).status_code == 200
            bindings = [json.loads(req.headers["x-pd-context"])["binding"]
                        for req in peers.requests if req.url.host.startswith("p")]
            assert {(b["prefill"][0], b["decode"][0]) for b in bindings} == {
                (p, d) for p in ("p0", "p1") for d in ("d0", "d1")}
            old = Binding.create(peers.nodes["p0"], peers.nodes["d0"], {})
            peers.nodes["p0"] = msgspec.structs.replace(peers.nodes["p0"], boot="restarted")
            peers.link_hold = asyncio.Event()
            await router.health.probe_once()
            with pytest.raises(ValueError):
                old.check(router.proxy.nodes["p0"], "prefill")
            available = {(p.node_id, d.node_id) for p, d in router.proxy.pairs()}
            if provider != "fabric_v2":
                assert available == {("p1", "d0"), ("p1", "d1")}
            else:
                assert len(available) == 4
                assert not any(path.endswith("/link") for _, path in peers.calls)
            peers.link_hold.set()
            while router.proxy.link_checks:
                await asyncio.gather(*router.proxy.link_checks.values())
            assert len(router.proxy.pairs()) == 4
            peers.nodes["d0"] = msgspec.structs.replace(peers.nodes["d0"], healthy=False)
            await router.health.probe_once()
            assert all(d.node_id == "d1" for _, d in router.proxy.pairs())
            assert_idle(router)
    asyncio.run(run())


@pytest.mark.parametrize("case, status", [
    ("drained", 200), ("uncertain", 200), ("abort_failed", 503), ("again", 503),
    ("committed", 200), ("reserved", 502), ("stale", 502),
])
def test_recovery_before_streaming(case, status):
    async def run():
        cfg, attempts = config(p=2), []

        class RecoveryPeers(Peers):
            async def handle(self, req):
                if req.url.path.startswith("/internal/pd/requests/"):
                    node = msgspec.to_builtins(self.nodes["d0"])
                    if case == "stale":
                        node["boot"] = "replacement"
                    return httpx.Response(200, json=dict(
                        request=req.url.path.split("/")[-1], node=node,
                        reservation=dict(state="CONSTRUCTING" if case == "reserved" else "IN_USE"),
                        execution=dict(source_stop_confirmed=True, cancelled=False, error=None)))
                if req.url.path == "/v1/completions" and req.url.host.startswith("p"):
                    binding = json.loads(req.headers["x-pd-context"])["binding"]
                    attempts.append(binding)
                    if case in ("committed", "reserved", "stale"):
                        raise httpx.ReadError("Prefill stopped")
                    if len(attempts) == 1 or case == "again":
                        code = PREFILL_REPLAY_UNCERTAIN if case == "uncertain" else PREFILL_REPLAY
                        return httpx.Response(503, json=dict(code=code, request_id=binding["request"]))
                return await super().handle(req)

        peers = RecoveryPeers(cfg)
        peers.abort_status = 503 if case == "abort_failed" else 200
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"stream": True}), "/v1/completions")
            assert response.status_code == status
            assert len(attempts) == (2 if case in ("drained", "uncertain", "again") else 1)
            if len(attempts) == 2:
                assert attempts[1]["retry_prefill"] and attempts[1]["request"] != attempts[0]["request"]
            if case == "uncertain":
                assert attempts[1]["prefill"] != attempts[0]["prefill"]
            if status == 200:
                assert "".join([part async for part in response.body_iterator]).count("answer") == 1
            assert router.registry.total_routed() == 1
            assert_idle(router)
    asyncio.run(run())


@pytest.mark.parametrize("prefill_error", [False, True, "capacity"])
def test_sse_error_keeps_stream_boundary(prefill_error):
    async def run():
        cfg = config()
        peers = Peers(cfg)
        if prefill_error == "capacity":
            peers.errors["p0"] = httpx.Response(503, json={"code": "capacity_exhausted"})
        elif prefill_error:
            peers.errors["p0"] = httpx.Response(422, json={"detail": "prefill failed"})
        else:
            peers.stream_body = 'data: {"error":{"message":"decode failed"}}\n\ndata: [DONE]\n\n'
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"stream": True}), "/v1/completions")
            if prefill_error:
                assert response.status_code == (503 if prefill_error == "capacity" else 422)
                assert response.headers["x-pypto-error-source"] == "upstream"
            else:
                assert response.status_code == 200
                body = "".join([part async for part in response.body_iterator])
                assert '"message":"decode failed"' in body and body.endswith("data: [DONE]\n\n")
            assert len(peers.requests) == 2
            assert_idle(router)
    asyncio.run(run())


@pytest.mark.parametrize("delta", [{"delta": {"reasoning": "yes"}}, {"delta": {}, "finish_reason": "stop"}])
def test_decode_output_retires_a_lost_prefill_reply(delta):
    async def run():
        cfg = config()
        cfg.pd_options.update(handoff_timeout=3, request_timeout=4)
        peers = Peers(cfg)
        peers.p_hold = asyncio.Event()
        peers.stream_body = ('data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
                             'data: ' + json.dumps({"choices": [delta]}) + '\n\ndata: [DONE]\n\n')
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request({"stream": True}), "/v1/chat/completions")
            assert "".join([s async for s in response.body_iterator]) == peers.stream_body
            assert not peers.p_hold.is_set()
            assert_idle(router)
    asyncio.run(asyncio.wait_for(run(), 2))


def test_capacity_rejection_and_cancel_release():
    async def run():
        cfg = config()
        peers = Peers(cfg)
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            active = await asyncio.create_task(router.proxy.forward(request({"stream": True}), "/v1/completions"))
            assert "answer" in await anext(active.body_iterator)
            count = len(peers.requests)
            rejected = await router.proxy.forward(request({}), "/v1/completions")
            assert rejected.status_code == 503 and json.loads(rejected.body)["code"] == "capacity_exhausted"
            assert rejected.headers["retry-after"] == "1" and len(peers.requests) == count
            await active.body_iterator.aclose()
            assert_idle(router)
            assert sum(path.endswith("abort") for _, path in peers.calls) == 2
            assert (await router.proxy.forward(request({}), "/v1/completions")).status_code == 200
            assert_idle(router)
    asyncio.run(run())


@pytest.mark.parametrize("source", ["header", "config"])
def test_decode_concurrency_queues_locally_without_503_or_abort(source):
    from pypto_serving.pd.protocol import MAX_RUNNING_HEADER

    async def run():
        cfg = config()
        cfg.pd_options["capacity"] = 8
        if source == "config":
            cfg.pd_options["decode_concurrency"] = 2
        peers = Peers(cfg)
        release_first = asyncio.Event()
        release_second = asyncio.Event()
        active_decode = 0
        max_active_decode = 0
        dispatch_order = []

        orig_handle = peers.handle

        async def gated_handle(req):
            nonlocal active_decode, max_active_decode
            name, path = req.url.host, req.url.path
            if path.endswith("descriptor"):
                resp = await orig_handle(req)
                if source == "header" and name == "d0":
                    return httpx.Response(200, content=resp.content,
                                          headers={**dict(resp.headers), MAX_RUNNING_HEADER: "2"})
                return resp
            if name == "d0" and path.endswith("/completions"):
                seq = json.loads(req.content)["seq"]
                dispatch_order.append(seq)
                active_decode += 1
                max_active_decode = max(max_active_decode, active_decode)
                try:
                    if seq in (0, 1):
                        await release_first.wait()
                    else:
                        await release_second.wait()
                    return await orig_handle(req)
                finally:
                    active_decode -= 1
            return await orig_handle(req)

        router = ServingRouter(cfg, client_factory=lambda _: httpx.AsyncClient(
            transport=httpx.MockTransport(gated_handle), timeout=2))
        async with router.app.router.lifespan_context(router.app):
            tasks = [
                asyncio.create_task(router.proxy.forward(request({"seq": i}), "/v1/completions"))
                for i in range(4)
            ]
            while len(dispatch_order) < 2 or router.proxy._slot_waiter_count() < 2:
                await asyncio.sleep(0)
            assert max_active_decode == 2
            assert len(dispatch_order) == 2
            assert not any(path.endswith("abort") for _, path in peers.calls)

            release_first.set()
            while len(dispatch_order) < 4:
                await asyncio.sleep(0)
            assert max_active_decode == 2
            release_second.set()
            responses = await asyncio.gather(*tasks)
            assert [r.status_code for r in responses] == [200, 200, 200, 200]
            assert dispatch_order == [0, 1, 2, 3]
            assert not any(path.endswith("abort") for _, path in peers.calls)
            assert router.proxy._slot_waiter_count() == 0
            assert_idle(router)
    asyncio.run(run())


def test_decode_slot_waiter_disconnect_wakes_next_and_avoids_backend_dispatch():
    async def run():
        cfg = config()
        cfg.pd_options["capacity"] = 4
        cfg.pd_options["decode_concurrency"] = 1
        peers = Peers(cfg)
        hold_d0 = asyncio.Event()
        dispatched = []
        orig_handle = peers.handle

        async def gated_handle(req):
            if req.url.host == "d0" and req.url.path.endswith("/completions"):
                seq = json.loads(req.content)["seq"]
                dispatched.append(seq)
                if seq == 0:
                    await hold_d0.wait()
            return await orig_handle(req)

        router = ServingRouter(cfg, client_factory=lambda _: httpx.AsyncClient(
            transport=httpx.MockTransport(gated_handle), timeout=2))
        async with router.app.router.lifespan_context(router.app):
            disc1 = asyncio.Event()
            t0 = asyncio.create_task(router.proxy.forward(request({"seq": 0}), "/v1/completions"))
            while len(dispatched) < 1:
                await asyncio.sleep(0)
            t1 = asyncio.create_task(router.proxy.forward(request({"seq": 1}, disc1), "/v1/completions"))
            while router.proxy._slot_waiter_count() < 1:
                await asyncio.sleep(0)
            t2 = asyncio.create_task(router.proxy.forward(request({"seq": 2}), "/v1/completions"))
            while router.proxy._slot_waiter_count() < 2:
                await asyncio.sleep(0)

            # Cancel the head waiter before slot 0 frees; t2 must move to head and succeed cleanly.
            disc1.set()
            r1 = await asyncio.wait_for(t1, 2)
            assert r1.status_code == 499
            assert dispatched == [0]

            hold_d0.set()
            r0, r2 = await asyncio.gather(t0, t2)
            assert r0.status_code == 200 and r2.status_code == 200
            assert dispatched == [0, 2]
            assert not any(path.endswith("abort") for _, path in peers.calls)
            assert_idle(router)
    asyncio.run(run())
