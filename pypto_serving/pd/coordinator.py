# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""P/D request coordination inside the common Serving Router."""

import asyncio
from collections import deque
import json
import logging
from time import monotonic

from fastapi import Request
from fastapi.responses import Response, StreamingResponse
import httpx
import msgspec
from pydantic import TypeAdapter
from starlette.requests import ClientDisconnect

from pypto_serving.tools.observe import record
from .protocol import (CLOSING_HEADER, DECODE_RESERVATION, MAX_RUNNING_HEADER, LINK_PENDING_HEADER, LINK_PEERS_HEADER,
                       PREFILL_REPLAY, PREFILL_REPLAY_UNCERTAIN, Binding, MAX_FRAME, Node,
                       RequestCancelled, VERSION, decode, digest)
from .reservation_queue import RETRY_INTERVAL, ReservationQueue, ReservationWaiter
from .link import supports_link_probe
from pypto_serving.router.http import (
    SESSION_HEADER, Retirement, RouterError, close_requests, error_response, failure,
    request_headers, response_headers, resolve_session_id, send, wait_for_disconnect,
)
from pypto_serving.router.routing import RoundRobin

logger = logging.getLogger(__name__)
_STREAM = TypeAdapter(bool)
PROBE_TIMEOUT_SECONDS = 5.0
PROBE_ATTEMPTS = 3
# A probe read timeout does not prove the node is dead. A long-input prefill
# burst can keep a healthy node busy enough to miss the short control timeout
# for minutes while it keeps finishing every admitted request. Evicting it on
# the first miss turns a slow node into a 503 storm, so the last known-good
# snapshot stays routable for this bounded grace period; a process that is
# actually gone refuses the connection (ConnectError) and is evicted at once.
PROBE_READ_TIMEOUT_GRACE_SECONDS = 300.0


class _DecodeAtCapacity(RouterError):
    pass


class _RouterAtCapacity(RouterError):
    pass


class _PrefillAtCapacity(Exception):
    """Wait before binding either peer, without advancing Decode retry priority."""


class _DecodeSlotFull(Exception):
    pass


class _PrefillReplay(RouterError):
    def __init__(self, code, response):
        super().__init__(503, code, response.text, response)
        self.uncertain = code == PREFILL_REPLAY_UNCERTAIN


def _has_output(line):
    if not line or len(line) > MAX_FRAME or not line.startswith("data: "):
        return False
    try:
        data = json.loads(line[6:])
    except ValueError:
        return False
    if not isinstance(data, dict) or data.get("error") or not isinstance(data.get("choices"), list):
        return False
    for choice in data["choices"]:
        if isinstance(choice, dict):
            delta = choice.get("delta")
            if choice.get("finish_reason") is not None or choice.get("text") or (isinstance(delta, dict) and any(
                    delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls"))):
                return True
    return False


async def _read_until_output(lines, buffered, prefill):
    """Read past role-only deltas without consuming unbounded SSE input."""
    remaining = MAX_FRAME
    async for line in lines:
        buffered.append(line)
        if prefill.done() or line == "data: [DONE]":
            break
        if _has_output(line):
            return True
        remaining -= len(line)
        if remaining <= 0 or len(buffered) >= 64:
            break  # Fall back to the normal Prefill acknowledgement.
    return False


def _reservation_timeout():
    return RouterError(503, "capacity_exhausted", "Timed out waiting for PD admission capacity")


def _upstream_error(response, *, before_placement, request_id):
    if response.status_code == 499:
        return RouterError(499, RequestCancelled.code, response.text, response)
    if response.status_code == 503:
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            if before_placement and body.get("code") == "capacity_exhausted" and body.get("stage") == DECODE_RESERVATION:
                return _DecodeAtCapacity(503, "capacity_exhausted", response.text, response)
            code = body.get("code")
            if code in (PREFILL_REPLAY, PREFILL_REPLAY_UNCERTAIN) and body.get("request_id") == request_id:
                return _PrefillReplay(code, response)
    return RouterError(response.status_code, "upstream_error", response.text, response)


def _decode_payload(payload):
    """D uses P's tokenized continuation. Keep image bytes and URLs on P only."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload
    redacted = None
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            if redacted is None:
                redacted = list(messages)
            text = "".join(
                part["text"] for part in content
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            )
            redacted[index] = dict(message, content=text)
    return payload if redacted is None else dict(payload, messages=redacted)


class PDCoordinator:
    """Coordinate a request; the common router owns HTTP and node liveness."""

    def __init__(self, config, registry, client, probe_client, probe_node):
        self.config, self.registry, self.client = config, registry, client
        self.probe_client = probe_client
        self.probe_node = probe_node
        self.nodes = {}
        self._unresponsive_since = {}
        self.models, self.discovered = set(), set()
        self.policy = RoundRobin()
        self.pair_ids = tuple((p.node_id, config.decode[(i + offset) % len(config.decode)].node_id)
                              for offset in range(len(config.decode)) for i, p in enumerate(config.prefill))
        self.verified_links, self.link_checks = {}, {}
        self._link_epoch = {}
        self.link_probe_enabled = supports_link_probe(config.provider)
        self.link_cursor = 0
        self.active = {}
        self._decode_limits = {}
        self._slot_waiters: dict[str | None, deque[asyncio.Event]] = {}
        self.reservations = ReservationQueue(config.capacity, config.reservation_retry_position,
            can_start=self._prefill_ready if config.prefill_inflight_limit is not None else None)
        self.closing = False

    def _timeout(self, read, *, control=False):
        values = self.client.timeout.as_dict()
        if control:
            values = {k: min(v, read) if v is not None else read for k, v in values.items()}
        return httpx.Timeout(**{**values, "read": read})

    def _forget_links(self, name):
        for pair in tuple(self.verified_links):
            if name in pair:
                del self.verified_links[pair]

    def _unready(self, name):
        self._forget_links(name)
        previous = self.nodes.pop(name, None)
        self._decode_limits.pop(name, None)
        self.registry.set_ready(name, False)
        if previous is not None and self.config.prefill_inflight_limit is not None:
            self.reservations.wake_next()
        self._wake_slot_waiter()
        return False

    def _decode_limit(self, node_id):
        configured = getattr(self.config, "decode_concurrency", None)
        reported = self._decode_limits.get(node_id)
        if configured is not None and reported is not None:
            return min(configured, reported)
        return configured if configured is not None else reported

    def _slot_queue(self, model: str | None) -> deque[asyncio.Event]:
        queue = self._slot_waiters.get(model)
        if queue is None:
            queue = deque()
            self._slot_waiters[model] = queue
        return queue

    def _slot_waiter_count(self) -> int:
        return sum(len(q) for q in self._slot_waiters.values())

    def _wake_slot_waiter(self, model: str | None = None):
        if self.closing:
            for queue in self._slot_waiters.values():
                for waiter in queue:
                    waiter.set()
            return
        if model is not None:
            queue = self._slot_waiters.get(model)
            if queue:
                queue[0].set()
            return
        for queue in self._slot_waiters.values():
            if queue:
                queue[0].set()

    def _probe_read_timed_out(self, name):
        """Return whether a timed-out probe read leaves the node routable.

        A read timeout is evidence of load, not proof of death: a long-input
        prefill burst can hold a healthy node past the short control timeout
        while it keeps finishing every admitted request. A known node keeps
        its last good snapshot for the bounded grace; a node with no snapshot
        has nothing to keep, and an expired grace demotes it.
        """
        now = monotonic()
        since = self._unresponsive_since.setdefault(name, now)
        if name in self.nodes and self.registry.state(name).ready and now - since <= PROBE_READ_TIMEOUT_GRACE_SECONDS:
            logger.debug("descriptor probe of %s timed out; keeping the busy node routable", name)
            return True
        self._unresponsive_since.pop(name, None)
        self.registry.set_draining(name, False)
        self._unready(name)
        return False

    async def probe(self, spec):
        url = spec.base_url + "/internal/pd/descriptor"
        timeout = self._timeout(PROBE_TIMEOUT_SECONDS, control=True)
        attempts = 1 if self.registry.state(spec.name).draining else PROBE_ATTEMPTS
        for attempt in range(attempts):
            checked_at = self._link_epoch.get(spec.name)
            try:
                response = await asyncio.wait_for(
                    self.probe_client.get(url, timeout=timeout), PROBE_TIMEOUT_SECONDS)
            except httpx.PoolTimeout:
                if attempt == attempts - 1:
                    raise  # Local connection pressure does not demote a node.
            except (asyncio.TimeoutError, httpx.ReadTimeout):
                if self._probe_read_timed_out(spec.name):
                    return True
            except (httpx.TransportError, OSError):
                self._unready(spec.name)
            else:
                break
        else:
            return False
        if response.headers.get(CLOSING_HEADER) == "1":
            self.registry.set_draining(spec.name, True)
            return self._unready(spec.name)

        try:
            pending = (self.link_probe_enabled and response.status_code == 503
                       and response.headers.get(LINK_PENDING_HEADER) == "1")
            if not pending:
                response.raise_for_status()
            node = decode(response.json(), Node)
            if (node.node_id != spec.name or node.role != spec.role
                    or node.provider != self.config.provider or node.version != VERSION
                    or not node.contract.model):
                raise ValueError("descriptor differs from configured PD node")
            self._unresponsive_since.pop(spec.name, None)
            self.models.add(node.contract.model)
            self.discovered.add(spec.name)
            self.registry.set_draining(spec.name, False)
            # A link can finish while this GET is in flight. Ignore only
            # older link state for this boot, never a later real disconnect.
            current = self.nodes.get(spec.name)
            newer = (current is not None and current.key == node.key
                     and checked_at != self._link_epoch.get(spec.name))
            if pending and newer:
                return self.registry.state(spec.name).ready
            if pending:
                # A live engine can handshake. Keep it out of admission until the probe succeeds.
                self.registry.set_ready(spec.name, False)
                self._forget_links(spec.name)
                node = msgspec.structs.replace(node, healthy=True)
            elif not node.healthy:
                return self._unready(spec.name)
            elif not newer and LINK_PEERS_HEADER in response.headers:
                peers = set(decode(json.loads(response.headers[LINK_PEERS_HEADER]), list[str]))
                for pair in tuple(self.verified_links):
                    if spec.name in pair and peers.isdisjoint(pair):
                        del self.verified_links[pair]
            self.nodes[spec.name] = node
            if self.reservations and self.config.prefill_inflight_limit is not None:
                # HealthMonitor records readiness immediately after this probe returns.
                asyncio.get_running_loop().call_soon(self.reservations.wake_next)
            if spec.role == "decode":
                raw_limit = response.headers.get(MAX_RUNNING_HEADER)
                if raw_limit is not None:
                    try:
                        parsed = int(raw_limit)
                    except ValueError:
                        parsed = 0
                    if parsed > 0:
                        self._decode_limits[spec.name] = parsed
                    else:
                        self._decode_limits.pop(spec.name, None)
                else:
                    self._decode_limits.pop(spec.name, None)
                self._wake_slot_waiter()
            self._verify_links()
            return not pending
        except httpx.PoolTimeout:
            raise  # The shared HealthMonitor classifies local pool pressure.
        except httpx.ReadTimeout:
            return self._probe_read_timed_out(spec.name)
        except (httpx.HTTPError, ValueError):
            self._unresponsive_since.pop(spec.name, None)
            return self._unready(spec.name)

    def _verify_links(self):
        if self.closing or not self.link_probe_enabled:
            return
        serialize = self.config.provider == "mooncake"
        busy = {node for pair in self.link_checks for node in pair} if serialize else set()
        start = self.link_cursor
        started = False
        for pair in self.pair_ids[start:] + self.pair_ids[:start]:
            p, d = (self.nodes.get(node) for node in pair)
            if (p is None or d is None or not p.compatible(d) or pair in self.link_checks
                    or busy.intersection(pair)
                    or self.verified_links.get(pair) == (p.key, d.key)):
                continue
            task = asyncio.create_task(self._verify_link(pair, p, d))
            self.link_checks[pair] = task
            if serialize:
                busy.update(pair)
            started = True
        if started:
            self.link_cursor = (start + 1) % len(self.pair_ids)

    async def _verify_link(self, pair, p, d):
        verified = False
        try:
            url = self.registry.state(p.node_id).spec.base_url + "/internal/pd/link"
            reply = await self.probe_client.post(url, json=dict(prefill=p.key, decode=msgspec.to_builtins(d)),
                                                 timeout=self._timeout(self.config.handoff_timeout, control=True))
            reply.raise_for_status()
            if reply.json() != {"ready": True}:
                raise ValueError("invalid PD link verification reply")
            if not self.closing and self.nodes.get(p.node_id) == p and self.nodes.get(d.node_id) == d:
                self.verified_links[pair] = p.key, d.key
                for name in pair:
                    self._link_epoch[name] = self._link_epoch.get(name, 0) + 1
                    self.registry.state(name).failures = 0
                    self.registry.set_ready(name, True)
                self._wake_slot_waiter()
                self.reservations.wake_next()
                logger.info("PD link verified prefill=%s decode=%s", p.key, d.key)
                verified = True
        except (ValueError, OSError, httpx.HTTPError, asyncio.TimeoutError) as exc:
            logger.warning("PD link verification failed prefill=%s decode=%s: %s", p.key, d.key, exc)
        finally:
            self.link_checks.pop(pair)
            if verified:
                self._verify_links()

    def _candidates(self, model):
        result = []
        for p_id, d_id in self.pair_ids:
            p, d = self.nodes.get(p_id), self.nodes.get(d_id)
            valid = (p is not None and d is not None and p.compatible(d)
                     and p.role == "prefill" and d.role == "decode"
                     and all(self.registry.state(n).routable for n in (p_id, d_id))
                     and (not self.link_probe_enabled or self.verified_links.get((p_id, d_id)) == (p.key, d.key))
                     and (model is None or p.contract.model == model))
            result.append((p, d) if valid else None)
        return result

    def pairs(self, model=None):
        return [pair for pair in self._candidates(model) if pair is not None]

    def _available(self, candidates):
        """Preserve RoundRobin indices and distinguish hard capacity from a full Prefill window."""
        available = [pair if pair and all(self.registry.state(n.node_id).outstanding < self.config.capacity
                                          for n in pair) else None for pair in candidates]
        limit = self.config.prefill_inflight_limit
        if limit is None or not any(available):
            return available, False
        available = [pair if pair and self.registry.state(pair[0].node_id).outstanding < limit
                     else None for pair in available]
        return available, not any(available)

    def _prefill_ready(self, model):
        # Health and hard capacity errors still belong to _admit.
        _, blocked = self._available(self._candidates(model))
        return not blocked

    def _admit(self, payload, *, from_slot_queue=False):
        """Select current immutable node snapshots and reserve counts without yielding."""
        if self.closing:
            raise RouterError(503, "router_closing", "Router is closing")
        model = payload.get("model")
        candidates = self._candidates(model or None)
        if not any(candidates):
            if model and model not in self.models and len(self.discovered) == len(self.registry.states):
                raise RouterError(404, "model_not_found", f"Unknown model: {model}")
            return None
        under_capacity, blocked = self._available(candidates)
        if blocked:
            raise _PrefillAtCapacity
        if not any(under_capacity):
            raise _RouterAtCapacity(503, "capacity_exhausted", "All compatible P/D pairs are at capacity. Retry later.")
        has_decode_limit = any(
            pair is not None and self._decode_limit(pair[1].node_id) is not None
            for pair in under_capacity
        )
        if has_decode_limit:
            model_queue = self._slot_waiters.get(model or None)
            if model_queue and not from_slot_queue:
                raise _DecodeSlotFull()
            available = [
                pair if (
                    pair is not None
                    and ((limit := self._decode_limit(pair[1].node_id)) is None
                         or self.registry.state(pair[1].node_id).outstanding < limit)
                ) else None
                for pair in under_capacity
            ]
            if not any(available):
                raise _DecodeSlotFull()
        else:
            available = under_capacity
        pair, reason = self.policy.select(available)
        if not any(pair is candidate for candidate in available):
            raise RuntimeError("policy selected an ineligible P/D pair")
        p, d = pair
        binding = Binding.create(p, d, payload)
        endpoints = tuple(self.registry.state(n.node_id).spec for n in (p, d))
        release = self.registry.acquire(*(endpoint.name for endpoint in endpoints))
        record(logger, "route", request=binding.request, prefill=p.node_id, decode=d.node_id,
               policy=self.config.policy, reason=reason, prefill_identity=p.key, decode_identity=d.key)
        return p, d, binding, endpoints, release

    async def _wait_for_admission(self, request, payload, *, expires, from_slot_queue=False):
        """Wait on health only; no binding or counts are held while waiting."""
        loop = asyncio.get_running_loop()
        deadline = min(expires, loop.time() + PROBE_TIMEOUT_SECONDS * PROBE_ATTEMPTS)
        probes = {}
        while True:
            remaining = deadline - loop.time()
            eligible = tuple(state for state in self.registry.states if not state.draining)
            if remaining <= 0 or len({state.spec.role for state in eligible}) < 2:
                break
            for state in eligible:
                if not state.ready and state.name not in probes:
                    probes[state.name] = self.probe_node(state)
            pending = {probe for probe in probes.values() if not probe.done()}
            pending.update(self.link_checks.values())
            if not pending:
                break
            disconnected = asyncio.create_task(wait_for_disconnect(request))
            try:
                done, _ = await asyncio.wait(pending | {disconnected}, timeout=remaining,
                                             return_when=asyncio.FIRST_COMPLETED)
            finally:
                disconnected.cancel()
                await asyncio.gather(disconnected, return_exceptions=True)
            if not disconnected.cancelled():
                disconnected.result()
                raise ClientDisconnect()
            # Check for a queued close after releasing the listener and before binding.
            if await request.is_disconnected():
                raise ClientDisconnect()
            if not done or loop.time() >= expires:
                break
            admission = self._admit(payload, from_slot_queue=from_slot_queue)
            if admission is not None:
                return admission
        if loop.time() >= expires:
            raise _reservation_timeout()
        raise RouterError(503, "no_available_backend", "No compatible healthy P/D pair is available")

    async def close(self):
        self.closing = True
        self._wake_slot_waiter()
        checks = tuple(self.link_checks.values())
        for task in checks:
            task.cancel()
        await asyncio.gather(*checks, return_exceptions=True)
        self.link_checks.clear()
        await close_requests(self.active, self.config.handoff_timeout)

    async def forward(self, request: Request, path: str):
        owner = asyncio.current_task()
        self.active[owner] = None
        session_id = resolve_session_id(request.headers, b"")
        try:
            if self.closing:
                raise RouterError(503, "router_closing", "Router is closing")
            body = await request.body()
            session_id = resolve_session_id(request.headers, body)
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            payload["stream"] = _STREAM.validate_python(payload.get("stream", False))
            return await self._forward(request, path, owner, payload, session_id)
        except ClientDisconnect:
            return Response(status_code=499)
        except (RouterError, ValueError, RuntimeError, asyncio.TimeoutError, OSError, httpx.HTTPError) as exc:
            error = failure(exc, timeout_code="pd_operation_timeout", protocol_code="pd_protocol_error")
            record(logger, "route.reject", session=session_id, reason=error.code, status=error.status,
                   node_snapshots=tuple((s.name, self.nodes[s.name].key if s.name in self.nodes else None,
                                         s.ready, s.draining, s.outstanding) for s in self.registry.states))
            if error.code in {"invalid_request", "model_not_found", "no_available_backend",
                              "capacity_exhausted", "router_closing"}:
                self.registry.rejected += 1
            return error_response(error, session_id)
        finally:
            if self.active.get(owner) is None:
                self.active.pop(owner, None)

    async def abort(self, binding, endpoints):
        results = await asyncio.gather(*(self.client.post(e.base_url + "/internal/pd/abort",
            json=msgspec.to_builtins(binding), timeout=self._timeout(5, control=True))
            for e in endpoints), return_exceptions=True)
        clean = True
        for endpoint, result in zip(endpoints, results):
            if isinstance(result, BaseException) or result.status_code != 200:
                logger.warning("HTTP abort not confirmed node=%s result=%s", endpoint.name, result)
                clean = False
        return clean

    async def _forward(self, request, path, owner, payload, session_id):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.request_timeout
        queue = self.reservations
        waiter = None
        model = payload.get("model")
        if model is not None and not isinstance(model, str):
            raise ValueError("model must be a string")
        replay = False
        routed = False

        def record_dispatch(endpoints):
            nonlocal routed
            self.registry.record_route(*(endpoint.name for endpoint in endpoints), new_request=not routed)
            routed = True

        try:
            if queue:
                waiter = ReservationWaiter(model=model or None)
                queue.put(waiter)
            while True:
                if waiter is not None:
                    self.active[owner] = None
                    await self._wait_for_reservation(request, waiter, deadline)
                generation = queue.generation
                try:
                    return await self._attempt(request, path, owner, payload, session_id, waiter, deadline,
                                               replay=replay, record_dispatch=record_dispatch)
                except _PrefillAtCapacity:
                    if loop.time() >= deadline:
                        raise _reservation_timeout() from None
                    if waiter is None:
                        waiter = ReservationWaiter(model=model or None)
                    queue.put(waiter)
                except _PrefillReplay as exc:
                    if not exc.uncertain:
                        queue.released()  # Prefill confirmed the old Decode lease was retired.
                    if replay or self.closing or loop.time() >= deadline:
                        raise
                    self.active[owner] = None
                    if await request.is_disconnected():
                        raise ClientDisconnect()
                    if waiter is not None:
                        queue.leave(waiter)
                    if queue:
                        waiter = ReservationWaiter(model=model or None)
                        queue.put(waiter)
                    else:
                        waiter = None
                    replay = True
                except _DecodeAtCapacity:
                    if loop.time() >= deadline:
                        raise _reservation_timeout() from None
                    if waiter is None:
                        waiter = ReservationWaiter(model=model or None)
                    queue.put(waiter, generation=generation, rejected=True)
                except _RouterAtCapacity:
                    if waiter is None or not waiter.position:
                        raise
                    queue.put(waiter, generation=generation)
        finally:
            if waiter is not None:
                queue.leave(waiter)

    async def _wait_for_reservation(self, request, waiter, deadline):
        loop = asyncio.get_running_loop()
        while loop.time() < deadline:
            if waiter.ready.is_set():
                if await request.is_disconnected():
                    raise ClientDisconnect()
                if loop.time() >= deadline:
                    break
                if self.reservations.take(waiter):
                    return
                waiter.ready.clear()
            available = asyncio.create_task(waiter.ready.wait())
            disconnected = asyncio.create_task(wait_for_disconnect(request))
            try:
                done, _ = await asyncio.wait((available, disconnected), timeout=max(0, deadline - loop.time()),
                                             return_when=asyncio.FIRST_COMPLETED)
                if disconnected in done:
                    disconnected.result()
                    raise ClientDisconnect()
            finally:
                for task in (available, disconnected):
                    task.cancel()
                await asyncio.gather(available, disconnected, return_exceptions=True)
        raise _reservation_timeout()

    async def _decode_status(self, endpoint, binding, budget):
        url = endpoint.base_url + "/internal/pd/requests/" + binding.request
        probe = asyncio.create_task(self.probe_client.get(url, timeout=self._timeout(budget, control=True)))
        try:
            done, _ = await asyncio.wait((probe,), timeout=budget)
            reply = probe.result() if done else None
            value = reply.json() if reply is not None and reply.is_success else None
        except (ValueError, OSError, httpx.HTTPError, asyncio.TimeoutError):
            return None
        finally:
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        if isinstance(value, dict) and value.get("request") == binding.request:
            node = value.get("node")
            if (isinstance(node, dict)
                    and tuple(node.get(field) for field in ("node_id", "boot", "registry")) == binding.decode):
                return value
        return None

    async def _watch_reservation(self, endpoint, binding, waiter, deadline):
        # Non-streaming responses have no response headers at reservation time.
        # Probe a protected head periodically, or make a final observation
        # before expiry. An inconclusive status cannot retire a dispatched POST.
        loop = asyncio.get_running_loop()
        delay = (RETRY_INTERVAL if self.reservations.protected is waiter
                 else max(0, deadline - loop.time() - RETRY_INTERVAL))
        while (remaining := deadline - loop.time()) > 0:
            await asyncio.sleep(min(delay, remaining))
            budget = min(RETRY_INTERVAL, deadline - loop.time())
            if budget <= 0:
                break
            value = await self._decode_status(endpoint, binding, budget)
            if loop.time() >= deadline:
                break
            if value is not None:
                lease, worker = value.get("reservation"), value.get("worker")
                if (isinstance(lease, dict) and isinstance(worker, dict)
                        and lease.get("state") in ("CONSTRUCTING", "READY", "IN_USE")
                        and worker.get("state_reservation_confirmed") is True):
                    self.reservations.leave(waiter)
                    return True
            delay = RETRY_INTERVAL
        self.reservations.leave(waiter)
        return False

    async def _admit_with_slot_wait(self, request, payload, deadline):
        """Admit a P/D pair or wait locally in FIFO order when Decode slots are full."""
        loop = asyncio.get_running_loop()
        model_key = payload.get("model") or None
        slot_waiter = None
        try:
            while True:
                try:
                    model_queue = self._slot_waiters.get(model_key)
                    is_head = (
                        slot_waiter is not None
                        and bool(model_queue)
                        and model_queue[0] is slot_waiter
                    )
                    admission = self._admit(payload, from_slot_queue=is_head)
                    if admission is None:
                        admission = await self._wait_for_admission(
                            request, payload,
                            expires=deadline,
                            from_slot_queue=is_head,
                        )
                    return admission
                except _DecodeSlotFull:
                    if loop.time() >= deadline:
                        raise _reservation_timeout() from None
                    if slot_waiter is None:
                        if self._slot_waiter_count() >= self.config.capacity:
                            raise RouterError(
                                503, "capacity_exhausted", "Decode admission wait queue is full",
                            ) from None
                        slot_waiter = asyncio.Event()
                        self._slot_queue(model_key).append(slot_waiter)
                    else:
                        slot_waiter.clear()
                    while True:
                        if slot_waiter.is_set():
                            if await request.is_disconnected():
                                raise ClientDisconnect()
                            if self.closing:
                                raise RouterError(503, "router_closing", "Router is closing")
                            if loop.time() >= deadline:
                                raise _reservation_timeout() from None
                            model_queue = self._slot_waiters.get(model_key)
                            if model_queue and model_queue[0] is slot_waiter:
                                break
                            slot_waiter.clear()
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise _reservation_timeout() from None
                        ready_task = asyncio.create_task(slot_waiter.wait())
                        disconnected = asyncio.create_task(wait_for_disconnect(request))
                        try:
                            done, _ = await asyncio.wait(
                                (ready_task, disconnected),
                                timeout=remaining,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if disconnected in done:
                                disconnected.result()
                                raise ClientDisconnect()
                            if not done:
                                raise _reservation_timeout() from None
                        finally:
                            for task in (ready_task, disconnected):
                                task.cancel()
                            await asyncio.gather(ready_task, disconnected, return_exceptions=True)
        finally:
            if slot_waiter is not None:
                model_queue = self._slot_waiters.get(model_key)
                if model_queue is not None:
                    try:
                        model_queue.remove(slot_waiter)
                    except ValueError:
                        pass
                    if not model_queue:
                        self._slot_waiters.pop(model_key, None)
                self._wake_slot_waiter(model_key)

    async def _attempt(self, request, path, owner, payload, session_id, waiter, admission_deadline, *,
                       replay, record_dispatch):
        p, d, binding, endpoints, release = await self._admit_with_slot_wait(request, payload, admission_deadline)
        if replay:
            binding = msgspec.structs.replace(binding, retry_prefill=True)
        p_task = d_task = response = watch = preamble = None
        buffered = []
        finished = False
        retired = False
        placed = False

        async def before_close():
            nonlocal retired
            clean = True
            if watch is not None:
                watch.cancel()
            if preamble is not None:
                preamble.cancel()
            if finished and p_task is not None and not p_task.done():
                # Decode retired the request before emitting its terminal event.
                p_task.cancel()
            if not finished:
                # Abort wakes D's rendezvous before its HTTP task is joined.
                clean = await self.abort(binding, endpoints)
            tasks = tuple(t for t in (p_task, d_task, watch, preamble) if t is not None)
            if tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True),
                                           self.config.handoff_timeout)
                except asyncio.TimeoutError:
                    clean = False
                    logger.warning("PD HTTP task retirement timed out request=%s; native leases stay guarded",
                                   binding.request)
            if retirement.response is None and d_task is not None and d_task.done() and not d_task.cancelled():
                if d_task.exception() is None:
                    retirement.response = d_task.result()
            retired = clean

        def release_all():
            release()
            self._wake_slot_waiter()
            if finished:
                self.reservations.released()
            elif self.config.prefill_inflight_limit is not None:
                self.reservations.wake_next()
            record(logger, "http.retire", request=binding.request, finished=finished,
                   status=response.status_code if response is not None else "unknown")

        def release_prefill(_):
            release(endpoints[0].name)
            # Opening a Prefill slot does not mean a failed D reservation can retry.
            if self.config.prefill_inflight_limit is not None:
                self.reservations.wake_next()

        retirement = Retirement(self.active, owner, release_all, before_close)

        async def decode_committed():
            # Successful JSON headers already require Decode to have generated its result.
            def completed_json():
                return (not payload["stream"] and d_task.done() and not d_task.cancelled()
                        and d_task.exception() is None and d_task.result().status_code == 200)

            if completed_json():
                return True
            budget = min(PROBE_TIMEOUT_SECONDS, admission_deadline - loop.time())
            if budget <= 0:
                return False
            status = await self._decode_status(endpoints[1], binding, budget)
            if completed_json():
                return True
            if status is None:
                return False
            lease, execution = status.get("reservation"), status.get("execution")
            return (isinstance(lease, dict) and isinstance(execution, dict)
                    and lease.get("state") in ("READY", "IN_USE")
                    and execution.get("source_stop_confirmed") is True
                    and execution.get("cancelled") is False and execution.get("error", True) is None)

        async def ready():
            if not p_task.done() and (self.config.provider == "mooncake" or not payload["stream"]):
                disconnected = asyncio.create_task(wait_for_disconnect(request))
                try:
                    signals = [p_task, disconnected]
                    if preamble is not None:
                        signals.append(preamble)
                    while not p_task.done():
                        done, _ = await asyncio.wait(signals, return_when=asyncio.FIRST_COMPLETED,
                                                     timeout=max(0, admission_deadline - loop.time()))
                        if disconnected in done:
                            disconnected.result()
                            raise ClientDisconnect()
                        if not done:
                            raise RouterError(503, "pd_operation_timeout", "PD handoff confirmation timed out")
                        if preamble in done and not p_task.done():
                            if preamble.result():
                                return  # D is generating. No replay after client output.
                            signals.remove(preamble)
                finally:
                    disconnected.cancel()
                    await asyncio.gather(disconnected, return_exceptions=True)
            try:
                result = await p_task
            except (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError):
                if not await decode_committed():
                    raise
            else:
                if result.status_code != 200:
                    error = _upstream_error(result, before_placement=not placed, request_id=binding.request)
                    if isinstance(error, _PrefillReplay) and error.uncertain and self.nodes.get(p.node_id) == p:
                        self._unready(p.node_id)  # The current Prefill owner has gated itself.
                    raise error
                try:
                    valid = result.json() == {"request": binding.request, "status": "ready"}
                except ValueError:
                    valid = False
                if not valid:
                    raise RouterError(503, "pd_protocol_error", "Prefill returned an invalid handoff confirmation")
            if waiter is not None:
                self.reservations.leave(waiter)

        try:
            decode_payload = _decode_payload(payload)
            if decode_payload is not payload:
                binding = msgspec.structs.replace(binding, decode_input_digest=digest(decode_payload))

            def headers(peer):
                return request_headers(request.headers, drop=("content-encoding", "content-type", "x-pd-context"),
                    extra={SESSION_HEADER: session_id,
                           "x-pd-context": msgspec.json.encode(dict(binding=binding, peer=peer)).decode()})
            loop = asyncio.get_running_loop()
            remaining = admission_deadline - loop.time()
            if remaining <= 0:
                raise _reservation_timeout()
            # Bound retries by the original deadline. A normal dispatched
            # request retains the configured generation read-idle timeout.
            read_timeout = self._timeout(remaining if replay else self.config.request_timeout)
            record_dispatch(endpoints)
            p_task = asyncio.create_task(send(self.client, self.registry, endpoints[0], path,
                json=payload, headers=headers(d), timeout=read_timeout, stream=False))
            p_task.add_done_callback(release_prefill)
            d_task = asyncio.create_task(send(self.client, self.registry, endpoints[1], path,
                json=decode_payload, headers=headers(p), timeout=read_timeout))
            # JSON headers follow generation; SSE headers only acknowledge setup.
            streaming = payload["stream"]
            retrying = waiter is not None and waiter.position
            header_deadline = loop.time() + (self.config.handoff_timeout if streaming else self.config.request_timeout)
            pending = {p_task, d_task}
            if retrying and not streaming:
                watch = asyncio.create_task(self._watch_reservation(endpoints[1], binding, waiter, admission_deadline))
                pending.add(watch)
            while response is None:
                bound_reservation = streaming and retrying and not placed and admission_deadline <= header_deadline
                expires = min(admission_deadline, header_deadline) if replay or bound_reservation else header_deadline
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED,
                                                   timeout=max(0, expires - loop.time()))
                if not done:
                    if bound_reservation:
                        raise _reservation_timeout()
                    raise RouterError(503, "pd_operation_timeout", "PD response header wait timed out")
                if d_task in done and not d_task.cancelled() and d_task.exception() is None:
                    response = retirement.response = d_task.result()
                    placed = placed or response.status_code == 200
                if watch in done and watch.result():
                    placed = True
                if p_task in done:
                    await ready()
                    placed = True
                    if watch in pending:
                        pending.remove(watch)
                        watch.cancel()
                if d_task in done and response is None:
                    d_task.result()  # Preserve the Prefill error when both peers failed.
            if response.status_code != 200:
                await response.aread()
                error = _upstream_error(response, before_placement=not placed, request_id=binding.request)
                if isinstance(error, _PrefillReplay):
                    if p_task in pending:  # Decode can report the failure before Prefill confirms retirement.
                        await ready()
                    raise RouterError(503, "pd_protocol_error", "Decode reported a failed handoff after Prefill succeeded")
                raise error
            if waiter is not None:
                self.reservations.leave(waiter)
            lines = response.aiter_lines() if streaming else None
            if p_task in pending and (not streaming or self.config.provider == "mooncake"):
                # HTTP headers alone only confirm placement. Keep recovery possible
                # until P confirms handoff or D actually produces output.
                if streaming and not p_task.done():
                    preamble = asyncio.create_task(_read_until_output(lines, buffered, p_task))
                await ready()
            if not streaming:
                body = await response.aread()
                finished = True
                result = Response(body, headers=response_headers(response, session_id, decoded=True))
                await retirement.wait()
                return result

            async def read_lines():
                if preamble is not None:
                    await preamble
                    for line in buffered:
                        yield line
                async for line in lines:
                    yield line

            async def stream():
                nonlocal finished
                frame = []
                size = 0
                upstream_failed = False
                try:
                    retirement.begin()
                    async for line in read_lines():
                        size += len(line)
                        if size > MAX_FRAME:
                            raise ValueError("SSE frame exceeds control limit")
                        if line:
                            frame.append(line)
                            continue
                        text = "\n".join(frame)
                        frame, size = [], 0
                        if text.startswith("data: "):
                            data = text[6:]
                            terminal = data == "[DONE]"
                            value = None if terminal else json.loads(data)
                            if not terminal and not isinstance(value, dict):
                                raise ValueError("Decode SSE data must be a JSON object")
                            if value and value.get("error") is not None:
                                upstream_failed = True
                            if (not upstream_failed and self.config.provider != "mooncake" and
                                    (terminal or any(c.get("finish_reason") for c in value.get("choices", ())))):
                                await ready()
                            if terminal:
                                finished = not upstream_failed
                            yield text + "\n\n"
                            if terminal:
                                return
                    if upstream_failed:
                        yield "data: [DONE]\n\n"
                        return
                    if not finished:
                        raise RuntimeError("Decode stream ended without terminal event")
                except Exception as exc:
                    error = (RouterError(503, "pd_protocol_error", str(exc))
                             if isinstance(exc, ValueError) else failure(exc,
                                 timeout_code="pd_operation_timeout", protocol_code="pd_protocol_error"))
                    yield "data: " + json.dumps({"error": {"message": str(error), "type": "pd_execution_error",
                        "code": error.code, "source": error.source}}) + "\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    await retirement.wait()
            # An async generator's finally cannot retire a body that never starts.
            retirement.arm(self.config.handoff_timeout)
            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers=response_headers(response, session_id, decoded=True))
        except BaseException as exc:
            await retirement.wait()
            if isinstance(exc, (_DecodeAtCapacity, _PrefillReplay)) and not retired:
                raise RouterError(503, "pd_retirement_unconfirmed", "Previous PD attempt could not be cancelled") from exc
            raise
