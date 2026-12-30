# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""P-side vision encoder and compact mixed text/image prefill inputs."""

import importlib
import json
import logging
import math
import os
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch

from .vision_inputs import image_patches, image_span_length

logger = logging.getLogger(__name__)


def vision_ring_heaps(cfg, height, width):
    """Size the lib vision program's outer and per-layer allocation scopes."""
    rows = height * width
    aligned = math.ceil(height / cfg.downsample) * math.ceil(width / cfg.downsample)
    # make_vision_program keeps two feature buffers and three aligner buffers
    # in scope 1. Scope 2 holds the layer intermediates and tiled attention scratch.
    # The onboard executor opens the implicit scope 0 before entering the program.
    outer = 2 * (2 * rows * cfg.dim + aligned * (cfg.dim * cfg.downsample ** 2 + 2 * cfg.language_dim))
    layer = 2 * rows * (12 * cfg.dim + 3 * cfg.intermediate)
    layer += cfg.attention_scratch_bytes(rows)
    # Layer allocations overlap while the previous layer's tasks retire. Keep
    # two layers plus alignment/metadata room before rounding to runtime powers of two.
    return tuple(max(16 << 20, 1 << (size + (1 << 20) - 1).bit_length())
                 for size in (0, outer, 2 * layer, 0))


def _load_encoder(model_dir, config, dim, device_id):
    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode, RunConfig

    module = importlib.import_module("models.deepseek_v4_1_flash.vision")
    cfg = module.VisionConfig(
        dim=config["hidden_size"], layers=config["num_hidden_layers"],
        heads=config["num_attention_heads"], intermediate=config["intermediate_size"],
        patch_size=config["patch_size"], language_dim=dim,
        downsample=config["downsample_ratio"], rope_theta=config["rope_theta"])
    weights = module.load_vision_weights(model_dir, cfg)
    encoder = module.VisionEncoder(cfg, run_config=RunConfig(
        backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD,
        device_id=device_id))
    return encoder, weights


class VisionSession:
    """Own one persistent L2 context on the P node's dedicated vision process."""

    def __init__(self, model_dir, device_id):
        self.root = Path(model_dir)
        self.device_id = device_id
        self.encoder = self.heaps = None
        self.stack = ExitStack()

    def close(self):
        self.heaps = None
        self.stack.close()

    def encode(self, records):
        from pypto.runtime import ChipWorker

        if self.encoder is None:
            raw = json.loads((self.root / "config.json").read_text())
            self.config = raw["vision_config"]
            self.encoder, self.weights = _load_encoder(
                self.root, self.config, raw["text_config"]["hidden_size"], self.device_id,
            )
        result = []
        for record in records:
            h, w = record["grid_h"], record["grid_w"]
            patches = image_patches(record["data"], self.config, (h, w))
            override = os.environ.get("PYPTO_V41_VISION_RING_HEAP")
            required = vision_ring_heaps(self.encoder.cfg, h, w)
            # Reserve enough space for common image grids to share a worker.
            minimum = (16 << 20, 32 << 20, 512 << 20, 16 << 20)
            previous = self.heaps or minimum
            heaps = int(override) if override else tuple(map(max, required, previous))
            if heaps != self.heaps:
                self.close()
                cfg = replace(self.encoder.run_config, ring_heap=heaps)
                self.encoder.run_config = cfg
                worker = ChipWorker(config=cfg, runtime="tensormap_and_ringbuffer")
                self.stack.enter_context(worker)
                # RunConfig normalizes tuples to lists. Compare the original capacity keys.
                self.heaps = heaps
                logger.info("ViT worker ready device=%s heaps=%s", self.device_id, heaps)
            started = time.perf_counter()
            _, aligned = self.encoder(patches, self.weights, h, w)
            logger.info("ViT grid=%sx%s encoded in %.3fs", h, w, time.perf_counter() - started)
            # Only the local P worker receives these BF16 rows, never the D node.
            result.append(dict(start=record["start"], length=record["length"], grid_h=h, grid_w=w,
                               aligned=aligned.contiguous().view(torch.uint8).numpy().tobytes()))
        return tuple(result)


_session = None


def _initialize_session(model_dir, device_id):
    from multiprocessing.util import Finalize

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    global _session
    _session = VisionSession(model_dir, device_id)
    Finalize(None, _session.close, exitpriority=10)


def vision_pool(model_dir, device_id):
    # Avoid loading the Fabric and single-chip runtimes into the same process.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_session, initargs=(model_dir, device_id),
    )


def encode_images(records):
    return _session.encode(records)


class V41VisionResources:
    """Request-owned image embeddings and pre-fork routing-bias storage."""

    def __init__(self, raw, topology, loader, program, lookup):
        if topology.tp != 1 or loader.tp_size != 1:
            raise ValueError("V4.1 vision prefill requires TP1")
        self.program, self.lookup = program, lookup
        self.config = raw["vision_config"]
        self.topology = topology
        self.image_token_id = raw["image_token_id"]
        text = raw["text_config"]
        self.layers, self.experts = text["num_hidden_layers"], text["n_routed_experts"]
        self.dim = text["hidden_size"]
        self.loader = loader
        self.text_bias = self.vision_bias = self.special = None
        shape = (topology.world, self.layers * topology.capacity * self.experts)
        self.routing_bias = torch.empty(shape, dtype=torch.float32).share_memory_()
        self.embedding_weight = torch.empty(
            topology.world, topology.capacity, self.dim, dtype=torch.bfloat16,
        ).share_memory_()
        self.requests = {}

    @property
    def inherited_host_tensors(self):
        return (self.routing_bias, self.embedding_weight)

    def register(self, request_id, records, prompt_length):
        if request_id in self.requests:
            if self.requests[request_id][0] != records:
                raise ValueError("image inputs changed during an active request")
            return
        if self.special is None:
            self.text_bias = torch.stack([self.loader.store.load_tensor(f"layers.{i}.ffn.gate.bias")
                                          for i in range(self.layers)]).float()
            self.vision_bias = torch.stack([self.loader.store.load_tensor(f"layers.{i}.ffn.gate.bias_vl")
                                            for i in range(self.layers)]).float()
            self.special = {name: self.loader.store.load_tensor(name).bfloat16()
                            for name in ("image_start", "image_end", "image_newline")}
        spans, previous_end = [], 0
        for record in records:
            h, w = record["grid_h"], record["grid_w"]
            count = image_span_length(h, w, self.config["downsample_ratio"])
            start = record["start"]
            if record["length"] != count or not previous_end <= start < start + count <= prompt_length:
                raise ValueError("image spans must be ordered, disjoint and contained in the prompt")
            lh, lw = math.ceil(h / self.config["downsample_ratio"]), math.ceil(w / self.config["downsample_ratio"])
            data = record.get("aligned")
            if not isinstance(data, bytes) or len(data) != lh * lw * self.dim * 2:
                raise ValueError("PD prefill requires packed BF16 image embeddings")
            aligned = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view(lh * lw, self.dim)
            if not bool(torch.isfinite(aligned).all()):
                raise ValueError("lib vision output contains non-finite embeddings")
            span = torch.empty(count, self.dim, dtype=torch.bfloat16)
            span[0], span[-1] = self.special["image_start"], self.special["image_end"]
            grid = span[1:-1].view(lh, lw + 1, self.dim)
            grid[:, :lw] = aligned.view(lh, lw, self.dim)
            grid[:, lw] = self.special["image_newline"]
            spans.append((start, span))
            logger.info("V4.1 vision request %s grid=%sx%s aligned=%s span=[%s,%s) dtype=%s",
                        request_id, h, w, tuple(aligned.shape), start, start + count, aligned.dtype)
            previous_end = start + count
        self.requests[request_id] = (records, spans)

    def release_request(self, request_id):
        self.requests.pop(request_id, None)

    def overlaps(self, step):
        return any(
            request.start < start + len(span) and request.end > start
            for request in step.requests
            for start, span in self.requests.get(request.request_id, (None, ()))[1]
        )

    def stage(self, step, host, engram):
        """Pack all ranks, including text-only neighbours of image requests."""
        world, capacity = self.topology.world, self.topology.capacity
        masks = torch.zeros((world, capacity), dtype=torch.bool)
        offsets = [0] * world
        masked = []
        self.embedding_weight.zero_()
        for request in step.requests:
            rank = request.partition
            start = offsets[rank]
            stop = start + len(request.token_ids)
            if stop > capacity:
                raise ValueError("image prefill exceeds per-rank capacity")
            rows = self.embedding_weight[rank, start:stop]
            mask = masks[rank, start:stop]
            ids = torch.tensor(request.token_ids, dtype=torch.int64)
            for position, span in self.requests.get(request.request_id, (None, ()))[1]:
                begin, end = max(request.start, position), min(request.end, position + len(span))
                if begin < end:
                    dest = slice(begin - request.start, end - request.start)
                    rows[dest] = span[begin - position:end - position]
                    mask[dest] = True
            if bool((ids[mask] != self.image_token_id).any()):
                raise ValueError("image embedding rows must correspond to image placeholder IDs")
            if not bool(mask.all()):
                rows[~mask] = self.lookup([self.loader], ids[~mask])
            if engram is not None and bool(mask.any()):
                # Images interrupt the text n-gram, including across chunk boundaries.
                ids[mask] = engram.host.pad_token_id
                request = replace(request, token_ids=tuple(ids.tolist()))
            masked.append(request)
            offsets[rank] = stop

        counts = host.stage_full(replace(step, requests=tuple(masked)), None, engram)
        # The companion graph indexes the compact per-rank table, never the resident vocabulary.
        host.fields["full_embedding_ids"].copy_(torch.arange(capacity))
        if engram is not None:
            ids = host.fields["engram_ids"].view(world, 2, capacity, -1)
            ids.masked_fill_(masks[:, None, :, None], -1)

        # CED reorders/omits rows for the decoder. Use its actual replay map.
        replay = host.fields["full_replay_rows"].long()
        decoder = masks.gather(1, replay.clamp_min(0)) & (replay >= 0)
        target = self.routing_bias.view(world, self.layers, capacity, self.experts)
        middle = self.layers // 2
        for layers, mask in ((slice(None, middle), masks), (slice(middle, None), decoder)):
            torch.where(mask[:, None, :, None], self.vision_bias[None, layers, None, :],
                        self.text_bias[None, layers, None, :], out=target[:, layers])
        return counts
