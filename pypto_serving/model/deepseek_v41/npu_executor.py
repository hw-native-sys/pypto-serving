# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 npu executor."""

from __future__ import annotations

import json
import os
from dataclasses import replace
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

from .npu_runner import (
    MAX_PREFILL_TOKENS_PER_DP,
    BuildOptions,
    MissingCompositeInterface,
    V41ModelRunner,
    V41PreparedDecode,
    load_composite_bindings,
)
from .task_args import build_cache_groups, validate_cache_groups
from .dspark_runtime import DSparkLoweringProvider, draft_profile
from .weight_loader import RankPlacement, V41ExecutionPlan, V41WeightLoader, plan_layers


# model_loader
class DeepSeekV41DirectoryLoader(SafetensorsDirectoryLoader):
    """Validate text metadata and the index without opening weight payloads."""

    format_names = ("deepseek_v41", "deepseek-v41", "dsv41")

    def _recognises(self, model_path: Path) -> bool:
        return is_deepseek_v41_config(read_model_config(model_path))

    def load(self, request) -> LoadedModel:
        model_path = Path(request.model_dir).resolve()
        weights = V41WeightLoader(model_path)
        text = weights.config
        raw = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        values = raw["text_config"]
        tokenizer = load_tokenizer(
            model_path, trust_remote_code=bool(request.loader_options.get("trust_remote_code", False)),
        )
        config = ModelConfig(
            model_id=request.model_id,
            architecture="DeepseekV41ForCausalLM",
            vocab_size=text.vocab_size,
            hidden_size=text.hidden_size,
            intermediate_size=int(values["moe_intermediate_size"]),
            num_hidden_layers=text.num_hidden_layers,
            num_attention_heads=text.num_attention_heads,
            num_key_value_heads=int(values.get("num_key_value_heads", 1)),
            head_dim=text.head_dim,
            max_position_embeddings=text.max_position_embeddings,
            rms_norm_eps=text.rms_norm_eps,
            rope_theta=float(values["rope_theta"]),
            bos_token_id=text.bos_token_id,
            eos_token_id=text.eos_token_id,
            pad_token_id=text.pad_token_id,
            torch_dtype="bfloat16",
        )
        runtime = request.runtime_config or RuntimeConfig(
            page_size=128, max_seq_len=min(text.max_position_embeddings, 8192 + 128),
            chip_runtime="host_build_graph", ring_heap=[4 << 30, 0, 0, 0],
        )
        if runtime.chip_runtime != "host_build_graph":
            raise ValueError("V4.1 requires chip_runtime='host_build_graph'")
        if runtime.device != "cpu":
            raise ValueError("V4.1 metadata and checkpoint preparation require runtime.device='cpu'")
        if not 0 < runtime.max_seq_len <= text.max_position_embeddings:
            raise ValueError("V4.1 max_seq_len must fit the checkpoint position capacity")
        if runtime.page_size != 128:
            raise ValueError("V4.1 cache pages require 128 physical rows")
        layers = plan_layers(raw)
        if runtime.kv_cache_groups:
            dp_size = runtime.kv_cache_groups[0].num_partitions
            validate_cache_groups(
                layers, runtime.kv_cache_groups, runtime.max_seq_len, dp_size=dp_size,
            )
        elif len(layers) == 40:
            # Direct executor users may omit grouped cache specs. Keep that
            # path consistent with the CLI-selected DP topology instead of
            # silently constructing an eight-partition runtime for DP4.
            configured_dp = os.environ.get("PYPTO_DSV41_DP_SIZE", "8")
            try:
                dp_size = int(configured_dp)
            except ValueError as exc:
                raise ValueError("PYPTO_DSV41_DP_SIZE must be 4 or 8") from exc
            if dp_size not in (4, 8):
                raise ValueError("PYPTO_DSV41_DP_SIZE must be 4 or 8")
            runtime = replace(
                runtime,
                kv_cache_groups=build_cache_groups(
                    layers, runtime.max_seq_len, dp_size=dp_size,
                    request_slots=(runtime.max_batch_size + dp_size - 1) // dp_size,
                ),
            )
        if len(layers) == 40:
            partitions = runtime.kv_cache_groups[0].num_partitions if runtime.kv_cache_groups else 1
            per_partition = min(
                runtime.max_num_batched_tokens_per_partition
                if runtime.max_num_batched_tokens_per_partition is not None
                else min(runtime.max_num_batched_tokens, MAX_PREFILL_TOKENS_PER_DP),
                MAX_PREFILL_TOKENS_PER_DP,
            )
            runtime = replace(
                runtime,
                max_num_batched_tokens=min(
                    runtime.max_num_batched_tokens, per_partition * partitions,
                ),
                max_num_batched_tokens_per_partition=per_partition,
                max_prefill_tokens_per_request=min(
                    runtime.max_prefill_tokens_per_request or per_partition, per_partition),
                requires_homogeneous_prefill_decode=True,
            )
        placeholder = torch.empty((0, text.hidden_size), dtype=torch.bfloat16)
        model = RuntimeModel(
            config=config,
            runtime=runtime,
            embed_tokens=placeholder,
            final_norm_weight=torch.empty(0, dtype=torch.bfloat16),
            lm_head=placeholder,
            extra={
                "family": "deepseek_v41",
                "checkpoint_format": "fp8-ue8m0-packed-fp4",
                "config_data": raw,
                "model_dir": str(model_path),
                "compress_ratios": text.compress_ratios,
            },
        )
        return LoadedModel(
            model_id=request.model_id, model_dir=str(model_path), config=config,
            tokenizer=tokenizer, layer_specs=_build_layer_specs(config), runtime_model=model,
        )


# npu_executor
class DeepSeekV41PyptoExecutor(ModelExecutor):
    """Shared worker interface with a synchronous, collective V4.1 runner."""
    def __init__(self, kv_cache_manager=None, *, platform="a5", device_ids=tuple(range(8)),
                 pypto_build_dir=None, bindings=None,
                 lm_head_tp_size: int | None = None,
                 dspark_lowering_provider: DSparkLoweringProvider | None = None,
                 cache_offload_factory=None, runner_extension_factory=None):
        super().__init__(kv_cache_manager)
        if platform != "a5":
            raise ValueError("V4.1 M0 currently requires the A5 platform")
        self.device_ids = tuple(device_ids)
        self.bindings = bindings
        self.lm_head_tp_size = lm_head_tp_size
        self.runners = {}
        self._failed_runners = []
        self.platform = platform
        self.pypto_build_dir = pypto_build_dir
        self.dspark_lowering_provider = dspark_lowering_provider
        self.cache_offload_factory = cache_offload_factory
        self._cache_offload = None
        self.runner_extension_factory = runner_extension_factory
        self._pd_extensions = {}

    def register_model(self, model_id, record):
        if model_id in self.runners:
            raise ValueError("model already registered")
        if self._cache_offload is not None:
            raise ValueError("V4.1 DDR offload supports one model per worker")
        if self.cache_offload_factory is not None and self._failed_runners:
            raise RuntimeError("failed V4.1 runners must be closed before DDR registration")
        dp_size = (record.runtime.kv_cache_groups[0].num_partitions
                   if record.runtime.kv_cache_groups else len(self.device_ids))
        request_slots = (record.runtime.kv_cache_groups[0].max_requests_per_partition
                         if record.runtime.kv_cache_groups else
                         (record.runtime.max_batch_size + dp_size - 1) // dp_size)
        if request_slots * dp_size < record.runtime.max_batch_size:
            raise ValueError("V4.1 cache request slots cannot cover max_batch_size")
        tokens = getattr(record.runtime, "num_speculative_tokens", 0)
        with draft_profile(tokens):
            return self._register_model(model_id, record, dp_size, request_slots, tokens)

    def _register_model(self, model_id, record, dp_size, request_slots, tokens):
        bindings = self.bindings
        if bindings is None:
            binding_kwargs = dict(
                tokenizer=record.tokenizer, dp_size=dp_size,
                lm_head_tp=self.lm_head_tp_size,
                dspark_lowering_provider=self.dspark_lowering_provider,
                request_slots=request_slots,
            )
            if record.runtime.max_decode_requests_per_partition is not None:
                binding_kwargs["decode_batch"] = record.runtime.max_decode_requests_per_partition
            bindings = load_composite_bindings(
                record.runtime_model.extra["model_dir"], record.runtime.max_seq_len,
                **binding_kwargs)
        if not bindings.cache_groups:
            raise MissingCompositeInterface("V4.1 requires explicit grouped cache layouts and capacities")
        if record.runtime.kv_cache_groups != bindings.cache_groups:
            raise ValueError("scheduler and composite cache group contracts differ")
        rank_count = len(self.device_ids)
        if rank_count not in (4, 8):
            raise ValueError("V4.1 DSpark serving requires 4 or 8 devices")
        if bindings.segment_topology is None:
            raise MissingCompositeInterface("V4.1 bindings must declare the selected lib decode capacity")
        bindings.segment_topology.validate_decode_width(tokens)
        if bindings.segment_topology.dp != rank_count:
            raise ValueError(
                "V4.1 DSpark topology mismatch: set PYPTO_DSV41_DP_SIZE "
                f"to {rank_count} before creating bindings"
            )
        if (self.lm_head_tp_size is not None
                and bindings.segment_topology.lm_head_tp != self.lm_head_tp_size):
            raise ValueError(
                f"V4.1 LM-head TP mismatch: expected {self.lm_head_tp_size}, "
                f"got {bindings.segment_topology.lm_head_tp}"
            )
        plan = V41ExecutionPlan(
            record.runtime_model.extra["model_dir"],
            RankPlacement(0, tp_size=1, dp_size=rank_count, ep_size=rank_count),
        )
        build_options = BuildOptions(self.platform, self.pypto_build_dir)
        if self.cache_offload_factory is not None:
            from .cache_pools import HISTORY_BACKINGS

            build_options = replace(build_options, exportable_cache_fields=frozenset(HISTORY_BACKINGS))
        runner = V41ModelRunner(
            plan, bindings, device_ids=self.device_ids, runtime=record.runtime, build_options=build_options,
        )
        extension = None
        try:
            if self.runner_extension_factory is not None:
                extension = self.runner_extension_factory(runner=runner)
                self._pd_extensions[model_id] = extension
                runner.build_options = replace(
                    build_options,
                    exportable_cache_fields=extension.exportable_cache_fields,
                    chip_service_factories=extension.chip_service_factories(),
                )
            pages = runner.preflight()
            if extension is not None:
                extension.transfer.worker_ready()
            if self.cache_offload_factory is not None:
                if extension is None:
                    self._cache_offload = self.cache_offload_factory(runner=runner)
                else:
                    owners = extension.transfer.owners
                    fabric_owners = (
                        ()
                        if owners and all(getattr(o, "native_export", False) is True for o in owners)
                        else owners
                    )
                    self._cache_offload = self.cache_offload_factory(runner=runner, fabric_owners=fabric_owners)
                    extension.cache_offload = self._cache_offload
        except Exception:
            if not runner.closed:
                self._failed_runners.append(runner)
            raise
        if self.dspark_lowering_provider is not None:
            # Custom bindings may have been supplied by a test or deployment;
            # attach the same provider after resident resources are created.
            runner.resources.dspark_lowering_provider = self.dspark_lowering_provider
        self.runners[model_id] = runner
        return pages

    def runtime_extensions(self):
        if self._pd_extensions:
            return tuple(self._pd_extensions.values())
        return () if self._cache_offload is None else (self._cache_offload,)

    def lookup_embeddings(self, model, token_ids):
        return self.runners[model.config.model_id].lookup_embeddings(token_ids)

    def run_prefill(self, model, batch):
        return self.runners[model.config.model_id].run_prefill(model, batch)

    @property
    def supports_device_sampling(self) -> bool:
        return True

    @property
    def supports_device_embedding(self) -> bool:
        return bool(self.runners) and all(
            runner.supports_device_embedding for runner in self.runners.values()
        )

    @property
    def supports_async_prefill_reclaim(self) -> bool:
        return bool(self.runners) and all(
            runner.supports_async_prefill_reclaim for runner in self.runners.values()
        )

    @property
    def supports_async_terminal_prefill(self) -> bool:
        return bool(self.runners) and all(
            getattr(runner, "supports_async_terminal_prefill", False)
            for runner in self.runners.values()
        )

    @property
    def supports_deferred_prefill_finalize(self) -> bool:
        if not self.runners:
            return False
        if self._pd_extensions:
            return True
        return all(
            getattr(runner, "supports_deferred_prefill_finalize", False)
            for runner in self.runners.values()
        )

    def prepare_prefill(self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int = 0):
        return self.runners[model.config.model_id].prepare_prefill(
            model, batch, buffer_slot=buffer_slot,
        )

    def dispatch_prepared_prefill(self, model: RuntimeModel, batch: PrefillBatch, prepared):
        return self.runners[model.config.model_id].dispatch_prepared_prefill(model, batch, prepared)

    def reclaim_prepared_prefill(self, pending) -> PrefillResult:
        if not self.runners:
            raise RuntimeError("V4.1 runner is not registered")
        model_id = getattr(pending, "model_id", None)
        if model_id is not None and model_id in self.runners:
            return self.runners[model_id].reclaim_prepared_prefill(pending)
        if len(self.runners) != 1:
            raise RuntimeError(
                "V4.1 prefill reclaim requires one registered model or a model-tagged pending handle"
            )
        return next(iter(self.runners.values())).reclaim_prepared_prefill(pending)

    def run_prefill_in_slot(
        self, model: RuntimeModel, batch: PrefillBatch, *, buffer_slot: int = 0, prepared=None,
    ) -> PrefillResult:
        return self.runners[model.config.model_id].run_prefill_in_slot(
            model, batch, buffer_slot=buffer_slot, prepared=prepared,
        )

    @property
    def supports_device_decode_embedding(self) -> bool:
        return bool(self.runners) and all(
            runner.supports_device_decode_embedding for runner in self.runners.values()
        )

    @property
    def supports_async_decode_prepare(self) -> bool:
        return bool(self.runners) and all(
            runner.supports_async_decode_prepare for runner in self.runners.values()
        )

    @property
    def supports_async_decode_reclaim(self) -> bool:
        return bool(self.runners) and all(
            runner.supports_async_decode_reclaim for runner in self.runners.values()
        )

    @property
    def supports_async_finished_release(self) -> bool:
        return self.supports_async_decode_reclaim

    def can_defer_finished_release(self, finished_request_ids, batch: DecodeBatch) -> bool:
        if not self.supports_async_finished_release:
            return False
        return all(
            runner.can_defer_finished_release(finished_request_ids, batch)
            for runner in self.runners.values()
        )

    def can_overlap_decode_join(self, prepared, batch, registrations) -> bool:
        """Allow dedicated PD Decode to keep imported-seed joins on the split path."""
        if len(self.runners) != 1 or len(self._pd_extensions) != 1:
            return False
        (model_id, runner), = self.runners.items()
        extension = self._pd_extensions.get(model_id)
        settings = getattr(getattr(extension, "transfer", None), "settings", None)
        if settings is None or settings.role != "decode":
            return False
        if (
            not isinstance(prepared, V41PreparedDecode)
            or runner.prepared_decode_requires_token(prepared)
            or batch.constraint_states
            or batch.stop_token_masks
        ):
            return False
        ledger = runner.ledger
        if ledger is None:
            return False
        handoffs = dict(batch.prefill_first_tokens)
        batch_ids = set(batch.request_ids)
        with runner._lock:
            for item in registrations:
                expected_token = handoffs.get(item.request_id)
                if not (
                    item.initialize_from_cache
                    and item.constraint_spec is None
                    and not item.min_tokens
                    and item.initial_output_token_ids == (expected_token,)
                    and item.request_id in batch_ids
                ):
                    return False
                owner = ledger.owners.get(item.request_id)
                if (
                    owner is None
                    or owner.length < owner.prompt_length
                    or owner.anchor_token != expected_token
                ):
                    return False
        return True

    def prepared_decode_requires_token(self, prepared) -> bool:
        if not self.runners:
            return True
        if len(self.runners) == 1:
            return next(iter(self.runners.values())).prepared_decode_requires_token(prepared)
        return any(runner.prepared_decode_requires_token(prepared) for runner in self.runners.values())

    def prepare_decode(self, model: RuntimeModel, batch: DecodeBatch, *, buffer_slot: int = 0):
        return self.runners[model.config.model_id].prepare_decode(
            model, batch, buffer_slot=buffer_slot,
        )

    def run_prepared_decode(self, model: RuntimeModel, batch: DecodeBatch, prepared) -> DecodeResult:
        return self.runners[model.config.model_id].run_prepared_decode(model, batch, prepared)

    def dispatch_prepared_decode(self, model: RuntimeModel, batch: DecodeBatch, prepared):
        return self.runners[model.config.model_id].dispatch_prepared_decode(model, batch, prepared)

    def reclaim_prepared_decode(self, pending) -> DecodeResult:
        if not self.runners:
            raise RuntimeError("V4.1 DSpark runner is not registered")
        model_id = getattr(pending, "model_id", None)
        if model_id is not None and model_id in self.runners:
            return self.runners[model_id].reclaim_prepared_decode(pending)
        if len(self.runners) != 1:
            raise RuntimeError(
                "V4.1 DSpark reclaim requires one registered model or a model-tagged pending handle"
            )
        return next(iter(self.runners.values())).reclaim_prepared_decode(pending)

    @property
    def max_prefill_batch_size(self) -> int | None:
        if not self.runners:
            return None
        return min(runner.runtime.max_batch_size for runner in self.runners.values())

    def cache_group_sizes(self, model_id: str) -> dict[str, int]:
        runner = self.runners.get(model_id)
        if runner is None or runner.resources is None or getattr(runner.resources, "cache", None) is None:
            return {}
        return dict(runner.resources.cache.plan.group_blocks)

    @property
    def max_prefill_requests_per_partition(self) -> int:
        caps = [
            runner.bindings.segment_topology.decode_batch
            for runner in self.runners.values()
            if getattr(getattr(runner, "bindings", None), "segment_topology", None) is not None
        ]
        return min(caps) if caps else 16

    @staticmethod
    def _runner_per_partition_tokens(runner) -> int:
        per_partition = runner.runtime.max_num_batched_tokens_per_partition
        if per_partition is None:
            per_partition = runner.runtime.max_num_batched_tokens
        return min(per_partition, MAX_PREFILL_TOKENS_PER_DP)

    @staticmethod
    def _runner_dp_size(runner) -> int:
        groups = runner.runtime.kv_cache_groups
        return groups[0].num_partitions if groups else 1

    @property
    def max_prefill_tokens(self) -> int:
        if not self.runners:
            return MAX_PREFILL_TOKENS_PER_DP
        return min(
            min(
                runner.runtime.max_num_batched_tokens,
                self._runner_per_partition_tokens(runner) * self._runner_dp_size(runner),
            )
            for runner in self.runners.values()
        )

    @property
    def max_prefill_tokens_per_partition(self) -> int:
        if not self.runners:
            return MAX_PREFILL_TOKENS_PER_DP
        return min(
            self._runner_per_partition_tokens(runner)
            for runner in self.runners.values()
        )

    def finalize_prefill(
        self,
        model: RuntimeModel,
        request_ids,
        sampled_token_ids,
        sampling_params=None,
        *,
        defer_device_copy: bool = True,
    ) -> None:
        del defer_device_copy
        model_id = model.config.model_id
        extension = self._pd_extensions.get(model_id)
        if extension is not None:
            extension.prefill_complete(request_ids)
        else:
            self.runners[model_id].finalize_prefill(request_ids, sampled_token_ids, sampling_params)

    def run_decode(self, model, batch):
        runner = self.runners[model.config.model_id]
        if runner.runtime.num_speculative_tokens > 0:
            return runner.run_dspark_decode_batch(model, batch)
        return runner.run_decode(model, batch)

    def release_finished_requests(self, request_ids):
        if self._pd_extensions:
            request_ids = tuple(request_ids)
            for extension in self._pd_extensions.values():
                extension.retire(request_ids)
        for runner in self.runners.values():
            runner.release_finished_requests(request_ids)

    def close(self):
        if self._cache_offload is not None:
            self._cache_offload.close()
            self._cache_offload = None
        for extension in self._pd_extensions.values():
            extension.transfer.close()
        for runner in (*self.runners.values(), *self._failed_runners):
            runner.close()
        self._pd_extensions.clear()
        self.runners.clear()
        self._failed_runners.clear()
