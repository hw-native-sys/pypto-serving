# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 A3 executor backed by the native packed runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from pypto_serving.config.types import (
    DecodeBatch,
    DecodeResult,
    LoadedModel,
    ModelConfig,
    PrefillBatch,
    PrefillResult,
    RuntimeConfig,
    RuntimeModel,
)
from pypto_serving.model.common.executor.executor import ModelExecutor
from pypto_serving.model.model_family import is_deepseek_v41_config, read_model_config
from pypto_serving.model.model_loader import SafetensorsDirectoryLoader, _build_layer_specs
from pypto_serving.model.tokenizer import load_tokenizer
from .packed_inputs import InputRow, prepare_inputs


def _pypto_lib_root() -> Path:
    configured = os.environ.get("PYPTO_LIB_ROOT")
    root = Path(configured) if configured else Path.cwd() / "pypto-lib"
    package = root / "models" / "deepseek_v4_1_flash_a3"
    if not package.is_dir():
        raise FileNotFoundError(f"A3 kernel package is missing: {package}")
    return root


class DeepSeekV41A3DirectoryLoader(SafetensorsDirectoryLoader):
    """Load A3 metadata without applying the A5 weight layout rules."""

    format_names = ("deepseek_v41_a3", "deepseek-v41-a3", "dsv41-a3")

    def _recognises(self, model_path: Path) -> bool:
        config = read_model_config(model_path)
        if not is_deepseek_v41_config(config):
            return False
        quant = config.get("quantization_config", {})
        kind = quant.get("model_quant_type")
        if kind is None and quant.get("quant_method") == "ascend":
            description = model_path / "quant_model_description.json"
            if description.is_file():
                kind = json.loads(description.read_text(encoding="utf-8")).get("model_quant_type")
        return kind == "W8A8_DYNAMIC"

    def load(self, request) -> LoadedModel:
        model_path = Path(request.model_dir).resolve()
        raw = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        text = raw["text_config"]
        tokenizer = load_tokenizer(
            model_path, trust_remote_code=bool(request.loader_options.get("trust_remote_code", False)),
        )
        config = ModelConfig(
            model_id=request.model_id,
            architecture="DeepseekV41ForCausalLM",
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["moe_intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text.get("num_key_value_heads", 1)),
            head_dim=int(text["head_dim"]),
            max_position_embeddings=int(text["max_position_embeddings"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
            rope_theta=float(text["rope_theta"]),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 2)),
            torch_dtype="bfloat16",
        )
        runtime = request.runtime_config or RuntimeConfig(page_size=128, max_seq_len=256)
        if runtime.page_size != 128:
            raise ValueError("DeepSeek V4.1 A3 serving requires --block-size 128")
        if runtime.max_seq_len > config.max_position_embeddings:
            raise ValueError("A3 max_seq_len exceeds the checkpoint position capacity")
        model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=torch.empty((0, config.hidden_size), dtype=torch.bfloat16),
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=torch.empty((0, config.hidden_size), dtype=torch.bfloat16),
            extra={
                "family": "deepseek_v41",
                "backend": "a3",
                "checkpoint_format": "a3-w8a8-dynamic",
                "config_data": raw,
                "model_dir": str(model_path),
            },
        )
        return LoadedModel(
            model_id=request.model_id,
            model_dir=str(model_path),
            config=config,
            tokenizer=tokenizer,
            layer_specs=_build_layer_specs(config),
            runtime_model=model,
        )


class _NoopMemory:
    phase = "ready"

    def sample(self):
        return None


@dataclass(frozen=True)
class _PrefillPlan:
    chunks: tuple
    page_spans: dict
    graph_inputs: dict | None = None


@dataclass(frozen=True)
class _DecodeRow:
    request_id: str
    position: int
    partition: int | None


@dataclass(frozen=True)
class _DecodePlan:
    rows: tuple[_DecodeRow, ...]
    graph_inputs: dict | None = None


class _A3Session:
    """Own one native packed session and map Serving batches to its handles."""

    def __init__(self, model_dir, device_ids, runtime, vocab_size, max_requests, execution_role):
        if len(device_ids) != 16 or len(set(device_ids)) != 16:
            raise ValueError("DeepSeek V4.1 A3 serving requires exactly 16 devices")
        if not 1 <= max_requests <= 48:
            raise ValueError("DeepSeek V4.1 A3 supports at most 48 live requests")
        request_slots = min(12, (max_requests + 3) // 4)
        self.request_slots = request_slots
        root = _pypto_lib_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from models.deepseek_v4_1_flash_a3.checkpoint_format import configure
        configure(model_dir)

        from tokenizers import Tokenizer
        from models.deepseek_v4_1_flash_a3.driver import load_manifest
        from models.deepseek_v4_1_flash_a3.engram import HostEngram
        from models.deepseek_v4_1_flash_a3.packed import open_packed_session
        from models.deepseek_v4_1_flash_a3.weights import Checkpoint, ResidentWeights

        model_path = Path(model_dir).resolve()
        graph_root = Path(os.environ.get("PYPTO_DSV41_A3_GRAPH_DIR", "build_output/v41-a3/graphs"))
        if "PYPTO_DSV41_A3_GRAPH_DIR" not in os.environ and request_slots > 1:
            graph_root = graph_root.with_name(f"{graph_root.name}-slots{request_slots}")
        graph_root = graph_root.resolve()
        prefill_capacity = min(max(16, runtime.max_num_batched_tokens), 8192)
        prefill_capacity = (prefill_capacity + 15) // 16 * 16
        context_capacity = runtime.max_seq_len
        phases = ("prefill", "decode") if execution_role == "mixed" else (execution_role,)
        for phase in phases:
            directory = graph_root / phase
            capacity = prefill_capacity if phase == "prefill" else 16
            if not (directory / "a3_manifest.json").is_file():
                graph_root.mkdir(parents=True, exist_ok=True)
                script = root / "models" / "deepseek_v4_1_flash_a3" / f"{phase}_fwd.py"
                options = (["--capacity", str(capacity), "--prefill-moe-slab-rows", "64"]
                           if phase == "prefill" else ["--decode-capacity", str(capacity)])
                subprocess.run([sys.executable, str(script), "--compile-only", "--prepare-windows",
                                "--output", str(directory), "--devices", ",".join(map(str, device_ids)),
                                "--context-capacity", str(context_capacity), "--request-slots-per-dp",
                                str(request_slots), "--checkpoint", str(model_path), *options], check=True)
            manifest = load_manifest(directory, mode=phase, capacity=capacity, request_slots=request_slots)
            if manifest["history_capacity"] != context_capacity:
                raise ValueError(f"A3 {phase} graph history capacity does not match --max-model-len")

        checkpoint = Checkpoint(model_path)
        native_tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        native_tokenizer.no_padding()
        weights = ResidentWeights(checkpoint)
        engram = HostEngram(checkpoint, native_tokenizer)
        args = SimpleNamespace(
            runtime_dir=graph_root / "prefill",
            decode_runtime_dir=graph_root / "decode",
            capacity=prefill_capacity,
            decode_capacity=16,
            context_capacity=context_capacity,
            max_new_tokens=256,
            profile_all_steps=None,
        )
        if execution_role == "mixed":
            context = open_packed_session(args, list(device_ids), weights, engram, _NoopMemory(), {},
                                          request_slots=request_slots)
        else:
            from .role_session import open_role_session
            context = open_role_session(execution_role, args, list(device_ids), weights, engram, request_slots)
        self._stack = ExitStack()
        self._session = self._stack.enter_context(context)
        self._handles = {}
        self._request_dp = {}
        self._vocab_size = vocab_size
        self.groups = {g.name: g for g in runtime.kv_cache_groups}
        self.extension = None

    @staticmethod
    def _rows(result, handles, width, *, intermediate=()):
        rows = []
        for handle in handles:
            value = result.get(handle)
            if value is None:
                if handle not in intermediate:
                    raise ValueError(f"A3 graph returned no logits for sampled request {handle!r}")
                rows.append(torch.zeros(width, dtype=torch.float32))
            else:
                if value.numel() != width:
                    raise ValueError(f"A3 graph returned {value.numel()} logits, expected {width}")
                rows.append(value.float().view(-1))
        return torch.stack(rows)

    def prepare_prefill(self, batch, *, pack_graph=False):
        chunks = tuple(tuple(tokens.tolist()) for tokens in batch.token_ids.split(batch.chunk_lens))
        spans = {}
        if self.extension is not None:
            for rid, tables, start, end, length in zip(batch.request_ids, batch.block_ids_by_group,
                    batch.chunk_starts, batch.seq_lens, batch.prompt_lens, strict=True):
                spans[rid] = self.extension.page_spans(tables, start, end, final=end == length)
        groups = None
        if pack_graph and batch.cache_partitions and None not in batch.cache_partitions:
            rows = (InputRow(rid, dp, start, len(chunk), start + len(chunk) == length, chunk)
                    for rid, dp, start, chunk, length in zip(batch.request_ids, batch.cache_partitions,
                        batch.chunk_starts, chunks, batch.prompt_lens, strict=True))
            groups = prepare_inputs(self._session, rows, False)
        return _PrefillPlan(chunks, spans, groups)

    def prefill(self, batch: PrefillBatch, prepared=None) -> PrefillResult:
        prepared = prepared if prepared is not None else self.prepare_prefill(batch)
        queries = []
        handles = []
        intermediate = set()
        for row, (request_id, tokens, start, prompt_len) in enumerate(zip(
            batch.request_ids, prepared.chunks, batch.chunk_starts, batch.prompt_lens, strict=True,
        )):
            prefix = batch.prefix_token_ids.get(request_id)
            if start == 0 or prefix is not None:
                dp = batch.cache_partitions[row] if batch.cache_partitions else None
                if dp is None:
                    counts = [sum(owner == dp for owner in self._request_dp.values()) for dp in range(4)]
                    dp = min(range(4), key=counts.__getitem__)
                self._handles[request_id] = self._session.admit(request_id, dp, prompt_len)
                self._request_dp[request_id] = dp
                if prefix is not None:
                    self.extension.restore_prefix(self._handles[request_id], prefix, batch.block_ids_by_group[row])
            handle = self._handles[request_id]
            if start + len(tokens) < prompt_len:
                intermediate.add(handle)
            handles.append(handle)
            queries.append((handle, tokens))
        result = (self._session.advance_batch("prefill", queries) if prepared.graph_inputs is None
                  else self._session.advance_prepared("prefill", queries, prepared.graph_inputs))
        logits = self._rows(result, handles, self._vocab_size, intermediate=intermediate)
        if self.extension is not None:
            self.extension.publish(batch, prepared.page_spans)
        return PrefillResult(last_hidden=None, logits=logits)

    def prepare_decode(self, batch, *, pack_graph=False):
        partitions = batch.cache_partitions or [None] * len(batch.request_ids)
        rows = tuple(_DecodeRow(rid, end - 1, dp) for rid, end, dp in
                     zip(batch.request_ids, batch.seq_lens.tolist(), partitions, strict=True))
        groups = None
        if pack_graph and None not in partitions:
            groups = prepare_inputs(self._session, (
                InputRow(row.request_id, row.partition, row.position, 1, True) for row in rows
            ), True)
        return _DecodePlan(rows, groups)

    def decode(self, batch: DecodeBatch, prepared=None) -> DecodeResult:
        if self.extension is not None:
            self.extension.restore(batch)
        plan = prepared if prepared is not None else self.prepare_decode(batch)
        handles = []
        queries = []
        for row, token in zip(plan.rows, batch.token_ids.view(-1).tolist(), strict=True):
            handle = self._handles[row.request_id]
            record = self._session._lookup(handle)
            if record.committed != row.position or (row.partition is not None and handle.dp != row.partition):
                raise ValueError(f"A3 Decode position or partition differs for {row.request_id!r}")
            handles.append(handle)
            queries.append((handle, [int(token)]))
        result = (self._session.advance_batch("decode", queries) if plan.graph_inputs is None
                  else self._session.advance_prepared("decode", queries, plan.graph_inputs))
        return DecodeResult(hidden_states=None, logits=self._rows(result, handles, self._vocab_size))

    def release(self, request_ids):
        for request_id in request_ids:
            if self.extension is not None:
                self.extension.ready_states.pop(request_id, None)
                self.extension.pending.pop(request_id, None)
            handle = self._handles.pop(request_id, None)
            if handle is not None:
                self._session.release(handle)
                self._request_dp.pop(request_id, None)

    def close(self):
        if self.extension is not None:
            self.extension.transfer.close()
        self._stack.close()


class DeepSeekV41A3PyptoExecutor(ModelExecutor):
    """Run A3 Prefill and Decode through the native packed ABI."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform="a3",
        device_ids=tuple(range(16)),
        pypto_build_dir=None,
        execution_role="mixed",
        runner_extension_factory=None,
        num_speculative_tokens=0,
        prefill_prefix_cache=False,
    ):
        super().__init__(kv_cache_manager)
        if platform != "a3":
            raise ValueError("DeepSeek V4.1 A3 requires --platform a3")
        if execution_role not in ("prefill", "decode", "mixed") or num_speculative_tokens:
            raise ValueError("A3 requires a target-only execution role")
        self.execution_role = execution_role
        self.requires_prefill_prefix_tokens = execution_role == "prefill" and prefill_prefix_cache
        self._extension_factory = runner_extension_factory
        self.device_ids = tuple(device_ids)
        self._sessions = {}
        # The packed ABI owns a single set of mutable graph bindings. Submit all
        # prepared invocations to one lane and retain per-step output in its future.
        self._dispatch = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="a3-packed")
                          if execution_role != "mixed" else None)

    def register_model(self, model_id, record):
        if model_id in self._sessions:
            raise ValueError("model already registered")
        self._sessions[model_id] = _A3Session(
            record.runtime_model.extra["model_dir"],
            self.device_ids,
            record.runtime,
            record.config.vocab_size,
            record.runtime.max_batch_size,
            self.execution_role,
        )
        session = self._sessions[model_id]
        if self._extension_factory is not None:
            session.extension = self._extension_factory(runner=session)
            session.extension.cache_prefix = self.requires_prefill_prefix_tokens
            session.extension.worker_ready()
        return self.cache_group_sizes(model_id)["window"]

    def runtime_extensions(self):
        return tuple(s.extension for s in self._sessions.values() if s.extension is not None)

    @property
    def supports_device_embedding(self):
        return True

    @property
    def max_prefill_batch_size(self):
        return 48

    @property
    def max_prefill_tokens(self):
        if not self._sessions:
            return 128
        capacity = next(iter(self._sessions.values()))._session.capacities[0]
        return min(8192, max(16, capacity))

    @property
    def max_prefill_requests_per_partition(self):
        return 12

    @property
    def max_prefill_tokens_per_partition(self):
        return self.max_prefill_tokens

    @property
    def supports_async_prefill_reclaim(self):
        return self.execution_role == "prefill"

    @property
    def supports_async_decode_prepare(self):
        return self.execution_role == "decode"

    @property
    def supports_async_decode_reclaim(self):
        return self.supports_async_decode_prepare

    def prepare_prefill(self, model, batch, *, buffer_slot):
        return self._sessions[model.config.model_id].prepare_prefill(batch, pack_graph=True)

    def dispatch_prepared_prefill(self, model, batch, prepared):
        return self._dispatch.submit(self._sessions[model.config.model_id].prefill, batch, prepared)

    def reclaim_prepared_prefill(self, pending):
        return pending.result()

    def run_prefill_in_slot(self, model, batch, *, buffer_slot, prepared=None):
        return self.reclaim_prepared_prefill(self.dispatch_prepared_prefill(model, batch, prepared))

    def prepare_decode(self, model, batch, *, buffer_slot):
        return self._sessions[model.config.model_id].prepare_decode(batch, pack_graph=True)

    def dispatch_prepared_decode(self, model, batch, prepared):
        return self._dispatch.submit(self._sessions[model.config.model_id].decode, batch, prepared)

    def reclaim_prepared_decode(self, pending):
        return pending.result()

    def run_prepared_decode(self, model, batch, prepared):
        return self.reclaim_prepared_decode(self.dispatch_prepared_decode(model, batch, prepared))

    def run_prefill(self, model, batch):
        if self.execution_role == "decode":
            raise RuntimeError("Decode node received a Prefill batch")
        return self._sessions[model.config.model_id].prefill(batch)

    def run_decode(self, model, batch):
        if self.execution_role == "prefill":
            raise RuntimeError("Prefill node received a Decode batch")
        return self._sessions[model.config.model_id].decode(batch)

    def release_finished_requests(self, request_ids):
        for session in self._sessions.values():
            if self._dispatch is None:
                session.release(request_ids)
            else:
                self._dispatch.submit(session.release, request_ids).result()

    def cache_group_sizes(self, model_id):
        session = self._sessions[model_id]
        pages = session.request_slots * ((session._session.context + 127) // 128)
        return {"window": pages, "c2a": pages, "c1a": pages}

    def close(self):
        if self._dispatch is not None:
            self._dispatch.shutdown(wait=True)
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
