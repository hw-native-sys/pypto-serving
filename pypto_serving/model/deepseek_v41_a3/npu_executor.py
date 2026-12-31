# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 A3 executor backed by the native pypto-lib w8a8 runner."""

from __future__ import annotations

import json
from pathlib import Path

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

from .dspark import DSPARK_SPEC_TOKENS
from .lib_loader import supports_fused_dspark
from .npu_runner import A3ModelRunner, PREFILL_CAPACITY, PreparedFusedDSparkSlot
from .weights import AttentionFormat


class DeepSeekV41A3DirectoryLoader(SafetensorsDirectoryLoader):
    """Load A3 metadata without applying the A5 weight layout rules."""

    format_names = ("deepseek_v41_a3", "deepseek-v41-a3", "dsv41-a3")

    @staticmethod
    def _detect_quant_type(model_path: Path, config: dict) -> str | None:
        quant = config.get("quantization_config", {})
        kind = quant.get("model_quant_type")
        if kind is None and quant.get("quant_method") == "ascend":
            description = model_path / "quant_model_description.json"
            if description.is_file():
                kind = json.loads(description.read_text(encoding="utf-8")).get("model_quant_type")
        return kind

    def _recognises(self, model_path: Path) -> bool:
        config = read_model_config(model_path)
        if not is_deepseek_v41_config(config):
            return False
        return self._detect_quant_type(model_path, config) in ("W8A8_DYNAMIC", "W4A8_DYNAMIC")

    def load(self, request) -> LoadedModel:
        model_path = Path(request.model_dir).resolve()
        raw = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        text = raw["text_config"]
        tokenizer = load_tokenizer(
            model_path,
            trust_remote_code=bool(request.loader_options.get("trust_remote_code", False)),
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
        desc_path = model_path / "quant_model_description.json"
        if desc_path.is_file():
            attn_fmt = AttentionFormat.from_metadata(
                raw,
                json.loads(desc_path.read_text(encoding="utf-8")),
            )
            is_w4a8 = attn_fmt.routed_weight_dtype == "I4"
        else:
            is_w4a8 = self._detect_quant_type(model_path, raw) == "W4A8_DYNAMIC"
        checkpoint_format = "a3-w4a8-dynamic" if is_w4a8 else "a3-w8a8-dynamic"
        model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=torch.empty((0, config.hidden_size), dtype=torch.bfloat16),
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=torch.empty((0, config.hidden_size), dtype=torch.bfloat16),
            extra={
                "family": "deepseek_v41",
                "backend": "a3",
                "checkpoint_format": checkpoint_format,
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


class DeepSeekV41A3PyptoExecutor(ModelExecutor):
    """Run DeepSeek V4.1 A3 Prefill and Decode with 2-slot ping-pong async execution."""

    def __init__(
        self,
        kv_cache_manager=None,
        *,
        platform: str = "a3",
        device_ids=tuple(range(16)),
        pypto_build_dir: str | None = None,
        execution_role: str = "mixed",
        runner_extension_factory=None,
        cache_offload_factory=None,
        num_speculative_tokens: int = 0,
        capture_prefill_tail: bool = False,
        engram_storage: str = "host",
        prefill_prefix_cache: bool = False,
        tp_size: int = 4,
        dp_size: int = 4,
        ep_size: int = 16,
    ):
        super().__init__(kv_cache_manager)
        if platform not in ("a3", "a2a3"):
            raise ValueError("DeepSeek V4.1 A3 requires --platform a3 or a2a3")
        if execution_role not in ("prefill", "decode", "mixed"):
            raise ValueError("A3 requires execution_role in ('prefill', 'decode', 'mixed')")
        if num_speculative_tokens not in (0, DSPARK_SPEC_TOKENS):
            raise ValueError(
                f"A3 supports num_speculative_tokens in (0, {DSPARK_SPEC_TOKENS}), "
                f"got {num_speculative_tokens}"
            )
        if execution_role == "prefill" and num_speculative_tokens:
            raise ValueError("A3 Prefill role must use capture_prefill_tail=True with num_speculative_tokens=0")
        self.platform = platform
        self.execution_role = execution_role
        self.num_speculative_tokens = num_speculative_tokens
        self.capture_prefill_tail = bool(capture_prefill_tail)
        if engram_storage not in ("host", "device"):
            raise ValueError("engram_storage must be 'host' or 'device'")
        self.engram_storage = engram_storage
        self.requires_prefill_prefix_tokens = execution_role in ("prefill", "mixed") and prefill_prefix_cache
        self._extension_factory = runner_extension_factory
        self._offload_factory = cache_offload_factory
        self.device_ids = tuple(device_ids)
        self.pypto_build_dir = pypto_build_dir
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.ep_size = ep_size
        self._runners: dict[str, A3ModelRunner] = {}

    def register_model(self, model_id: str, record) -> int:
        if self._offload_factory is not None and self._runners:
            raise ValueError("DDR offload requires a single A3 runner")
        if model_id in self._runners:
            raise ValueError("model already registered")
        runtime = record.runtime
        runner = A3ModelRunner(
            model_dir=record.runtime_model.extra["model_dir"],
            device_ids=self.device_ids,
            runtime=runtime,
            vocab_size=record.config.vocab_size,
            execution_role=self.execution_role,
            num_speculative_tokens=self.num_speculative_tokens,
            capture_prefill_tail=self.capture_prefill_tail,
            engram_storage=self.engram_storage,
            tp_size=self.tp_size,
            dp_size=self.dp_size,
            ep_size=self.ep_size,
            pypto_build_dir=self.pypto_build_dir,
            ring_heap=runtime.ring_heap,
            ring_dep_pool=runtime.ring_dep_pool,
            ring_task_window=runtime.ring_task_window,
        )
        self._runners[model_id] = runner
        if self._offload_factory is not None:
            runner.cache_offload = self._offload_factory(runner=runner)
        if self._extension_factory is not None:
            runner.extension = self._extension_factory(runner=runner)
            runner.extension.worker_ready()
        return self.cache_group_sizes(model_id)["window"]

    def runtime_extensions(self):
        # PD delegates the single model-ready notification to the local tier.
        return tuple(ext for r in self._runners.values()
                     if (ext := r.extension or r.cache_offload) is not None)

    @property
    def supports_device_embedding(self) -> bool:
        return True

    @property
    def supports_device_sampling(self) -> bool:
        return True

    @property
    def max_prefill_batch_size(self) -> int:
        if not self._runners:
            return self.dp_size * 12
        runner = next(iter(self._runners.values()))
        return runner.dp_size * runner.request_slots

    @property
    def max_prefill_tokens(self) -> int:
        if not self._runners:
            return self.dp_size * PREFILL_CAPACITY
        runner = next(iter(self._runners.values()))
        return min(runner.dp_size * PREFILL_CAPACITY, runner.runtime_config.max_num_batched_tokens)

    @property
    def max_prefill_requests_per_partition(self) -> int:
        if not self._runners:
            return 12
        return next(iter(self._runners.values())).request_slots

    @property
    def max_prefill_tokens_per_partition(self) -> int:
        if not self._runners:
            return PREFILL_CAPACITY
        runner = next(iter(self._runners.values()))
        per_partition = runner.runtime_config.max_num_batched_tokens_per_partition
        if per_partition is None:
            per_partition = runner.runtime_config.max_num_batched_tokens
        return min(PREFILL_CAPACITY, per_partition)

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return self.execution_role in ("prefill", "mixed")

    @property
    def supports_async_decode_prepare(self) -> bool:
        if self.execution_role not in ("decode", "mixed"):
            return False
        if self.num_speculative_tokens == 0:
            return True
        return supports_fused_dspark(
            speculative=self.num_speculative_tokens == DSPARK_SPEC_TOKENS,
            tp_size=self.tp_size,
            engram_storage=self.engram_storage,
        )

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return self.supports_async_decode_prepare

    @property
    def supports_async_finished_release(self) -> bool:
        return self.supports_async_decode_reclaim

    def can_defer_finished_release(
        self,
        finished_request_ids,
        batch: DecodeBatch,
    ) -> bool:
        if not self.supports_async_finished_release:
            return False
        return all(
            runner.can_defer_finished_release(finished_request_ids, batch)
            for runner in self._runners.values()
        )

    def can_overlap_decode_join(self, prepared, batch, registrations) -> bool:
        # Only a dedicated Decode runner can consume an imported seed on dispatch.
        if self.execution_role != "decode" or len(self._runners) != 1:
            return False
        runner, = self._runners.values()
        if (not runner.fused_dspark or runner.extension is None
                or not isinstance(prepared, PreparedFusedDSparkSlot)
                or prepared.requires_host_token or batch.constraint_states or batch.stop_token_masks):
            return False
        handoffs = dict(batch.prefill_first_tokens)
        return all(
            item.initialize_from_cache and item.constraint_spec is None and not item.min_tokens
            and item.initial_output_token_ids == (handoffs.get(item.request_id),)
            and item.request_id in batch.request_ids
            for item in registrations
        )

    def prepared_decode_requires_token(self, prepared) -> bool:
        if prepared is None:
            return True
        return bool(getattr(prepared, "requires_host_token", True))

    def finalize_prefill(self, model, request_ids, token_ids, sampling_params=None) -> None:
        runner = self._runners.get(model.config.model_id)
        if runner is not None:
            runner.finalize_prefill(request_ids, token_ids)

    def prepare_prefill(self, model, batch: PrefillBatch, *, buffer_slot: int):
        return self._runners[model.config.model_id].prepare_prefill(batch, buffer_slot=buffer_slot)

    def dispatch_prepared_prefill(self, model, batch: PrefillBatch, prepared):
        return self._runners[model.config.model_id].dispatch_prepared_prefill(batch, prepared)

    def reclaim_prepared_prefill(self, pending) -> PrefillResult:
        runner = self._runners[pending.batch.model_id] if hasattr(pending.batch, "model_id") else next(
            iter(self._runners.values())
        )
        return runner.reclaim_prepared_prefill(pending)

    def run_prefill_in_slot(self, model, batch: PrefillBatch, *, buffer_slot: int, prepared=None) -> PrefillResult:
        return self._runners[model.config.model_id].run_prefill_in_slot(
            batch, buffer_slot=buffer_slot, prepared=prepared
        )

    def prepare_decode(self, model, batch: DecodeBatch, *, buffer_slot: int):
        return self._runners[model.config.model_id].prepare_decode(batch, buffer_slot=buffer_slot)

    def dispatch_prepared_decode(self, model, batch: DecodeBatch, prepared):
        return self._runners[model.config.model_id].dispatch_prepared_decode(batch, prepared)

    def reclaim_prepared_decode(self, pending) -> DecodeResult:
        runner = next(iter(self._runners.values()))
        return runner.reclaim_prepared_decode(pending)

    def run_prepared_decode(self, model, batch: DecodeBatch, prepared) -> DecodeResult:
        return self._runners[model.config.model_id].run_prepared_decode(
            batch, prepared, buffer_slot=prepared.buffer_slot if prepared is not None else 0
        )

    def run_prefill(self, model, batch: PrefillBatch) -> PrefillResult:
        if self.execution_role == "decode":
            raise RuntimeError("Decode node received a Prefill batch")
        return self._runners[model.config.model_id].run_prefill_in_slot(batch, buffer_slot=0)

    def run_decode(self, model, batch: DecodeBatch) -> DecodeResult:
        if self.execution_role == "prefill":
            raise RuntimeError("Prefill node received a Decode batch")
        runner = self._runners[model.config.model_id]
        if self.num_speculative_tokens > 0:
            if getattr(runner, "fused_dspark", False):
                return runner.run_prepared_decode(batch, buffer_slot=0)
            return runner.run_speculative_decode(batch)
        return runner.run_prepared_decode(batch, buffer_slot=0)

    def release_finished_requests(self, request_ids) -> None:
        for runner in self._runners.values():
            runner.release(request_ids)

    def cache_group_sizes(self, model_id: str) -> dict[str, int]:
        return self._runners[model_id].cache_group_sizes()

    def close(self) -> None:
        for runner in self._runners.values():
            runner.close()
        self._runners.clear()
