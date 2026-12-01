# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for the specific language governing permissions and
# limitations under the License.

"""Single-node DeepSeek V4.1 A3 executor backed by the native packed runner."""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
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
        if not is_deepseek_v41_config(read_model_config(model_path)):
            return False
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        return config.get("quantization_config", {}).get("model_quant_type") == "W8A8_DYNAMIC"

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


class _A3Session:
    """Own one native packed session and map Serving batches to its handles."""

    def __init__(self, model_dir, device_ids, runtime, vocab_size, max_requests):
        if len(device_ids) != 16:
            raise ValueError("DeepSeek V4.1 A3 serving requires exactly 16 devices")
        if not 1 <= max_requests <= 48:
            raise ValueError("DeepSeek V4.1 A3 supports at most 48 live requests")
        request_slots = min(12, (max_requests + 3) // 4)
        self.request_slots = request_slots
        root = _pypto_lib_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from tokenizers import Tokenizer
        from models.deepseek_v4_1_flash_a3.driver import compile_generation_graphs, load_manifest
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
        if not (graph_root / "prefill" / "a3_manifest.json").exists():
            graph_root.mkdir(parents=True, exist_ok=True)
            compile_generation_graphs(
                graph_root / "prefill", graph_root / "decode",
                devices=",".join(map(str, device_ids)), context=context_capacity,
                prefill_capacity=prefill_capacity,
                prefill_slab_rows=64,
                decode_capacity=16,
                request_slots=request_slots,
            )
        prefill = load_manifest(
            graph_root / "prefill", mode="prefill", capacity=prefill_capacity, request_slots=request_slots,
        )
        decode = load_manifest(graph_root / "decode", mode="decode", capacity=16, request_slots=request_slots)
        if prefill["history_capacity"] != context_capacity or decode["history_capacity"] != context_capacity:
            raise ValueError("A3 graph history capacity does not match --max-model-len")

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
        self._stack = ExitStack()
        self._session = self._stack.enter_context(
            open_packed_session(
                args, list(device_ids), weights, engram, _NoopMemory(), {}, request_slots=request_slots,
            )
        )
        self._handles = {}
        self._request_dp = {}
        self._vocab_size = vocab_size

    @staticmethod
    def _rows(result, handles, width):
        rows = []
        for handle in handles:
            value = result.get(handle)
            if value is None:
                rows.append(torch.zeros(width, dtype=torch.float32))
            else:
                rows.append(value.float().view(-1))
        return torch.stack(rows)

    def prefill(self, batch: PrefillBatch) -> PrefillResult:
        queries = []
        handles = []
        for request_id, tokens, start, prompt_len in zip(
            batch.request_ids,
            batch.token_ids.split(batch.chunk_lens),
            batch.chunk_starts,
            batch.prompt_lens,
            strict=True,
        ):
            if start == 0:
                counts = [sum(owner == dp for owner in self._request_dp.values()) for dp in range(4)]
                dp = min(range(4), key=counts.__getitem__)
                self._request_dp[request_id] = dp
                self._handles[request_id] = self._session.admit(request_id, dp, prompt_len)
            handle = self._handles[request_id]
            handles.append(handle)
            queries.append((handle, [int(token) for token in tokens.tolist()]))
        result = self._session.advance_batch("prefill", queries)
        return PrefillResult(last_hidden=None, logits=self._rows(result, handles, self._vocab_size))

    def decode(self, batch: DecodeBatch) -> DecodeResult:
        handles = [self._handles[request_id] for request_id in batch.request_ids]
        queries = [
            (handle, [int(token)])
            for handle, token in zip(handles, batch.token_ids.view(-1).tolist(), strict=True)
        ]
        result = self._session.advance_batch("decode", queries)
        return DecodeResult(hidden_states=None, logits=self._rows(result, handles, self._vocab_size))

    def release(self, request_ids):
        for request_id in request_ids:
            handle = self._handles.pop(request_id, None)
            if handle is not None:
                self._session.release(handle)
                self._request_dp.pop(request_id, None)

    def close(self):
        self._stack.close()


class DeepSeekV41A3PyptoExecutor(ModelExecutor):
    """Run single-node A3 Prefill and Decode through the native packed ABI."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform="a3",
        device_ids=tuple(range(16)),
        pypto_build_dir=None,
    ):
        super().__init__(kv_cache_manager)
        if platform != "a3":
            raise ValueError("DeepSeek V4.1 A3 requires --platform a3")
        self.device_ids = tuple(device_ids)
        self._sessions = {}

    def register_model(self, model_id, record):
        if model_id in self._sessions:
            raise ValueError("model already registered")
        self._sessions[model_id] = _A3Session(
            record.runtime_model.extra["model_dir"],
            self.device_ids,
            record.runtime,
            record.config.vocab_size,
            record.runtime.max_batch_size,
        )
        return max(1, (record.runtime.max_seq_len + 127) // 128)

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

    def run_prefill(self, model, batch):
        return self._sessions[model.config.model_id].prefill(batch)

    def run_decode(self, model, batch):
        return self._sessions[model.config.model_id].decode(batch)

    def release_finished_requests(self, request_ids):
        for session in self._sessions.values():
            session.release(request_ids)

    def cache_group_sizes(self, model_id):
        session = self._sessions[model_id]
        pages = max(1, (session._session.context + 127) // 128)
        return {"window": pages, "c2a": pages, "c1a": pages}

    def close(self):
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
