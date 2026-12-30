# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Image isolation across P/D admission and prefix reuse."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest

from pypto_serving.config.types import GenerateConfig
from pypto_serving.model.tokenizer import MultimodalPrompt
from pypto_serving.pd.adapter import cache_prefix
from pypto_serving.pd.integration import Server
from pypto_serving.pd.protocol import Binding, Continuation, decode, digest
from pypto_serving.serving.sched.scheduler import Request, Scheduler, SchedulerConfig
from tests.unit.pd.test_coordination import Peers, config, request
from tests.unit.pd.test_service import service


def test_router_sends_image_only_to_prefill():
    async def run():
        cfg = config()
        cfg.pd_options.update(handoff_timeout=1)
        peers = Peers(cfg)
        router = peers.router(cfg)
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        text = {"type": "text", "text": "describe"}
        body = {"messages": [{"role": "user", "content": [image, text]}], "stream": False}
        async with router.app.router.lifespan_context(router.app):
            response = await router.proxy.forward(request(body), "/v1/chat/completions")
            assert response.status_code == 200
        sent = {peers.nodes[r.url.host].role: r for r in peers.requests}
        assert json.loads(sent["prefill"].content) == body
        assert json.loads(sent["decode"].content)["messages"] == [{"role": "user", "content": "describe"}]
        binding = json.loads(sent["decode"].headers["x-pd-context"])["binding"]
        assert binding["input_digest"] == digest(body)
        assert binding["decode_input_digest"] == digest(json.loads(sent["decode"].content))
        assert binding == json.loads(sent["prefill"].headers["x-pd-context"])["binding"]

    asyncio.run(run())


def test_prefill_keeps_images_out_of_continuation(monkeypatch):
    from pypto_serving.model.deepseek_v41 import vision

    monkeypatch.delenv("PYPTO_V41_VISION", raising=False)
    image = dict(start=2, length=4, data=b"private image bytes")
    prompt = MultimodalPrompt("prompt", tuple(range(10)), (image,), b"a" * 32)
    server = Server.__new__(Server)
    server.service = SimpleNamespace(adapter=Mock(), prefill=AsyncMock())
    server.prepare_chat = AsyncMock(return_value=(prompt, GenerateConfig(max_new_tokens=3), None, None))
    server.real_engine = SimpleNamespace(config=SimpleNamespace(), _tokenize_prompt=lambda p: p.token_ids)
    server._tokenizer_pool = None
    public = SimpleNamespace(max_completion_tokens=3)
    with pytest.raises(ValueError, match="PYPTO_V41_VISION"):
        asyncio.run(server._prefill(None, public, "chat", None))
    server.service.prefill.assert_not_called()
    monkeypatch.setenv("PYPTO_V41_VISION", "1")
    packed = dict(start=2, length=4, aligned=b"encoded")
    monkeypatch.setattr(vision, "encode_images", lambda images: (packed,))
    server._vision_pool = None  # Use the event loop's default executor.
    server.real_engine.config = SimpleNamespace(model_dir=".", device_id=0)
    monkeypatch.setattr(vision, "vision_pool", lambda *_: None)
    asyncio.run(server._prefill(None, public, "chat", None))
    args, kwargs = server.service.prefill.call_args
    continuation = args[1]
    assert kwargs["multimodal_inputs"] == (packed,)
    assert continuation.image_end == 6 and continuation.cache_salt == prompt.cache_salt
    encoded = msgspec.msgpack.encode(continuation)
    assert image["data"] not in encoded
    assert digest(decode(msgspec.msgpack.decode(encoded), Continuation)) == digest(continuation)
    assert digest(continuation) == digest(msgspec.to_builtins(continuation))
    assert digest(continuation) != digest(msgspec.structs.replace(continuation, cache_salt=b"b" * 32))
    with pytest.raises(ValueError, match="image identity"):
        msgspec.structs.replace(continuation, image_end=11)


@pytest.mark.parametrize("salt, hit", [(b"a" * 32, 64), (b"b" * 32, 0), (b"", 0)])
def test_decode_reservation_uses_prefill_image_identity(salt, hit):
    async def run():
        destination, p, d = service()
        cache = destination.cache
        destination.core.config = SimpleNamespace(max_num_running_reqs=4)
        destination.adapter = SimpleNamespace(
            prefix_spec=cache_prefix, needs_prompt_history=False, partial_pages=False,
        )
        destination.worker = AsyncMock(return_value={"state": 0})
        tokens = list(range(65))
        scheduler = Scheduler(SchedulerConfig(), cache)
        first = Request("img", tokens, 1, multimodal_inputs=[{}], cache_salt=b"a" * 32)
        scheduler.add_request(first)
        cache.ensure_group_blocks(first.request_id, 64, partition=0)
        cache.cache_group_blocks(first.request_id, first.group_block_hashes, 64, {})
        cache.release_all_group_requests(first.request_id)
        entry = destination.register_http(Binding.create(p, d, {}), {})
        entry.continuation = Continuation(tuple(tokens), {}, None, None, salt, 60 if salt else 0)
        reservation = await destination._reserve_decode(entry, len(tokens), 1)
        assert reservation.prefix_hit_tokens == hit
        assert (reservation.prefix_block_hashes["kv"] == tuple(first.group_block_hashes["kv"])) == bool(hit)

    asyncio.run(run())


def test_text_can_enter_prefill_while_vision_is_busy(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from pypto_serving.model.deepseek_v41 import vision

    monkeypatch.setenv("PYPTO_V41_VISION", "1")
    started, resume = Event(), Event()

    def encode(records):
        started.set()
        assert resume.wait(5)
        return (dict(aligned=b"vector"),)

    monkeypatch.setattr(vision, "encode_images", encode)
    monkeypatch.setattr(vision, "vision_pool", lambda *_: ThreadPoolExecutor(max_workers=1))

    async def run():
        server = Server.__new__(Server)
        server._vision_pool = server._tokenizer_pool = None
        server.service = SimpleNamespace(adapter=Mock(), prefill=AsyncMock())
        server.real_engine = SimpleNamespace(
            config=SimpleNamespace(model_dir=".", device_id=0), _tokenize_prompt=lambda p: tuple(range(10)),
        )
        photo = MultimodalPrompt("photo", tuple(range(10)), (dict(start=2, length=4),), b"a" * 32)
        cfg = GenerateConfig(max_new_tokens=3)
        server.prepare_chat = AsyncMock(side_effect=[(photo, cfg, None, None), ("text", cfg, None, None)])
        public = SimpleNamespace(max_completion_tokens=3)
        pending = asyncio.create_task(server._prefill("image", public, "chat", None))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            await asyncio.wait_for(server._prefill("text", public, "chat", None), 2)
            assert server.service.prefill.call_args.args[0] == "text"
            assert not pending.done()
        finally:
            resume.set()
            await server.close_inputs()
        await pending
        assert server.service.prefill.call_args.kwargs["multimodal_inputs"] == (dict(aligned=b"vector"),)

    asyncio.run(run())
