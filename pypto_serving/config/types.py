# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
from typing import Literal

import torch

from pypto_serving.model.tokenizer import TokenizerAdapter


PREFILL_CHUNK_SIZE_CHOICES = (1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class EplbConfig:
    """Engine-wide DSpark expert placement and maintenance limits."""

    enabled: bool = False
    num_redundant_experts: int = 0
    window_size: int = 128
    step_interval: int = 1024
    # Select one load sample per N eligible phase dispatches. Window and
    # planning intervals count selected samples, not skipped dispatches.
    sample_stride: int = 1
    # None preserves the distinction between an omitted phase and an explicit one.
    load_collection_phase: str | None = None
    policy: str = "temporal_greedy"
    min_relative_gain: float = 0.05
    # None lets each plan cover every layer that passes the gain and byte
    # budgets. An integer limits the number of complete layers in one plan.
    max_layers_per_rebalance: int | None = None
    # Layer budget for the first rebalance only (generation 0). Zero leaves
    # the regular layer budget in effect.
    first_rebalance_layers: int = 0
    # Skip a layer for this many subsequent rebalance opportunities after it
    # moved. Sampling noise can otherwise report a fresh gain every window and
    # re-migrate the same layers indefinitely; zero disables the cooldown.
    layer_cooldown_rebalances: int = 2
    max_migration_bytes: int = 0
    transfer_backend: str = "device_maintenance"
    balance_drafter: bool = False
    maintenance_timeout_seconds: float = 1.0
    cooldown_seconds: float = 30.0
    max_sample_age_seconds: float = 60.0
    amortization_steps: int = 1024
    maintenance_cost_margin: float = 1.25
    max_rebalances: int = 0
    # Per-rank HBM set aside for the transfer program's static gm_sm workspace.
    # The arena is allocated on the first real migration, after the KV cache
    # exists, so without a reserve the first migration can OOM at high memory
    # utilization. Only counted when migrations are enabled (max_migration_bytes
    # > 0). Measured need is ~2.5 GiB (decode) to >4.4 GiB (prefill) per rank.
    maintenance_workspace_bytes: int = 5 << 30
    # Hard safety ceiling on applied migrations per rank per minute, independent
    # of the policy's cooldown. High-frequency maintenance has been observed to
    # wedge the PD peer link after ~770-1000 migrations; 0 disables the ceiling.
    max_maintenances_per_minute: int = 12

    def __post_init__(self) -> None:
        for name in ("enabled", "balance_drafter"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"EPLB {name} must be a boolean")
        for name, minimum in (
            ("num_redundant_experts", 0), ("window_size", 1), ("step_interval", 1),
            ("sample_stride", 1),
            ("first_rebalance_layers", 0), ("max_migration_bytes", 0),
            ("layer_cooldown_rebalances", 0),
            ("amortization_steps", 1),
            ("max_rebalances", 0),
            ("maintenance_workspace_bytes", 0), ("max_maintenances_per_minute", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"EPLB {name} must be an integer >= {minimum}")
        if (self.max_layers_per_rebalance is not None
                and (isinstance(self.max_layers_per_rebalance, bool)
                     or not isinstance(self.max_layers_per_rebalance, int)
                     or self.max_layers_per_rebalance < 1)):
            raise ValueError("EPLB max_layers_per_rebalance must be None or an integer >= 1")
        if self.step_interval < self.window_size:
            raise ValueError("EPLB step_interval must be >= window_size")
        for name, minimum in (("maintenance_timeout_seconds", 0), ("cooldown_seconds", 0),
                              ("max_sample_age_seconds", 0), ("maintenance_cost_margin", 1)):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < minimum):
                raise ValueError(f"EPLB {name} must be finite and >= {minimum}")
        if self.max_sample_age_seconds == 0:
            raise ValueError("EPLB max_sample_age_seconds must be positive")
        if self.load_collection_phase not in (None, "prefill", "decode"):
            raise ValueError("EPLB load_collection_phase must be prefill or decode")
        if self.policy not in ("temporal_greedy", "cumulative_greedy"):
            raise ValueError("Unsupported EPLB policy")
        if (
            isinstance(self.min_relative_gain, bool)
            or not isinstance(self.min_relative_gain, (int, float))
            or not math.isfinite(self.min_relative_gain)
            or not 0 <= self.min_relative_gain < 1
        ):
            raise ValueError("EPLB min_relative_gain must be finite and in [0, 1)")
        if self.transfer_backend != "device_maintenance":
            raise ValueError("EPLB only implements the device_maintenance backend")
        if self.balance_drafter:
            raise ValueError("EPLB drafter balancing is not supported")
        if self.enabled and self.max_migration_bytes == 0:
            raise ValueError("Enabled EPLB requires an explicit positive max_migration_bytes")

    def phase_for_role(self, execution_role: str) -> str:
        """Resolve a collection phase without sharing P/D controller state."""
        if execution_role not in ("mixed", "prefill", "decode"):
            raise ValueError("Unsupported EPLB execution role")
        expected = None if execution_role == "mixed" else execution_role
        phase = self.load_collection_phase or expected or "decode"
        if expected is not None and phase != expected:
            raise ValueError("EPLB collection phase conflicts with the execution role")
        return phase

    def validate_topology(self, *, logical_experts: int, ranks: int, tp_size: int,
                          execution_role: str) -> int:
        """Freeze physical capacity before compilation or device allocation."""
        self.phase_for_role(execution_role)
        supported_tp = (1, 4) if execution_role == "decode" else (4,)
        if tp_size not in supported_tp or ranks not in (8, 16):
            raise ValueError("EPLB requires EP8/EP16 with TP4, or TP1 on a PD Decode node")
        physical = logical_experts + self.num_redundant_experts
        if logical_experts <= 0 or physical % ranks or physical // ranks > logical_experts:
            raise ValueError("Invalid EPLB physical expert capacity")
        return physical // ranks


# Operator-facing EPLB JSON fields. The remaining EplbConfig fields are internal
# maintenance tuning with validated defaults: validation harnesses opt in with
# --eplb-tuning, while tests and experiments construct EplbConfig directly.
EPLB_PUBLIC_FIELDS = frozenset({
    "load_collection_phase",
    "max_migration_bytes",
    "min_relative_gain",
    "num_redundant_experts",
    "policy",
    "step_interval",
    "window_size",
})
EPLB_INTERNAL_FIELDS = frozenset(f.name for f in fields(EplbConfig)) - {"enabled"} - EPLB_PUBLIC_FIELDS


@dataclass(frozen=True)
class GenerateConfig:
    """User-facing options that control text generation."""

    max_new_tokens: int = 256
    min_tokens: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None
    stop: tuple[str, ...] = ()
    stream: bool = False
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_new_tokens, int)
            or isinstance(self.max_new_tokens, bool)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        if (
            not isinstance(self.min_tokens, int)
            or isinstance(self.min_tokens, bool)
            or self.min_tokens < 0
        ):
            raise ValueError("min_tokens must be a non-negative integer")
        if self.min_tokens > self.max_new_tokens:
            raise ValueError(f"min_tokens {self.min_tokens} exceeds max_tokens {self.max_new_tokens}")


@dataclass(frozen=True)
class ModelConfig:
    """Static architecture metadata parsed from model config."""

    model_id: str
    architecture: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    bos_token_id: int | None
    eos_token_id: int | None
    pad_token_id: int | None
    torch_dtype: str


@dataclass(frozen=True)
class KVCacheSpec:
    """Source-token and physical-storage layout of one cache block."""

    block_size: int
    page_size_bytes: int
    compress_ratio: int = 1

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("KV cache block_size must be positive")
        if self.page_size_bytes <= 0:
            raise ValueError("KV cache page_size_bytes must be positive")
        if self.compress_ratio <= 0:
            raise ValueError("KV cache compress_ratio must be positive")
        if self.block_size % self.compress_ratio:
            raise ValueError("KV cache block_size must be divisible by compress_ratio")

    @property
    def token_capacity(self) -> int:
        """Return the number of source tokens represented by one block."""
        return self.block_size

    @property
    def storage_block_size(self) -> int:
        """Return the number of physical rows stored for one source-token block."""
        return self.block_size // self.compress_ratio


@dataclass(frozen=True)
class KVCacheGroupSpec:
    """Describe one independently allocated model-specific cache family."""

    name: str
    layer_indices: tuple[int, ...]
    spec: KVCacheSpec
    max_blocks_per_seq: int
    # Fixed kernel layouts may expose a physical pool smaller than the serving
    # configuration's generic max batch size. In that case this is the source
    # of truth for scheduler-visible block IDs in one cache partition.
    num_blocks: int | None = None
    # Some distributed kernels combine rank-local data parallelism with expert
    # parallelism. Each rank then owns an independent cache namespace whose
    # physical block IDs start at zero. ``num_partitions`` describes those
    # namespaces without flattening them into one conflicting block-ID space.
    num_partitions: int = 1
    # Source-token tail needed to resume a rolling cache group. ``None``
    # denotes a full-history group whose pages are append-only. Physical ring
    # capacity remains bounded independently by ``max_blocks_per_seq``.
    sliding_window: int | None = None
    # EAGLE/MTP cache groups are shifted by one token: the last KV row in a
    # matched page depends on the first token after that page. Its cache hash
    # includes that boundary token, and publication waits until it is known.
    is_eagle_group: bool = False
    # Some MTP prefills materialize only this many trailing source-token
    # states, including the final pending row. Earlier rows in a large chunk
    # must not be published as complete prefix-cache pages.
    prefill_tail_tokens: int | None = None
    # Some kernels have request state for fewer sequences than their KV pages
    # could fit. Limit active owners per partition before assigning pages.
    max_requests_per_partition: int | None = None
    # Recurrent state is immutable only at an explicitly materialized Prefill
    # checkpoint, not at every position covered by the scheduled token count.
    is_checkpoint_state: bool = False
    # Prefill reads entry history through a retained view while a compact ring
    # is rebound for the current chunk's writes.
    preserve_prefill_history: bool = False
    # Private rolling scratch is rebuilt by replay instead of prefix restoration.
    prefix_cacheable: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("KV cache group name must not be empty")
        if self.max_blocks_per_seq <= 0:
            raise ValueError("KV cache max_blocks_per_seq must be positive")
        if self.num_blocks is not None and self.num_blocks <= 0:
            raise ValueError("KV cache num_blocks must be positive when specified")
        if self.num_partitions <= 0:
            raise ValueError("KV cache num_partitions must be positive")
        if self.max_requests_per_partition is not None and self.max_requests_per_partition <= 0:
            raise ValueError("KV cache max_requests_per_partition must be positive")
        if self.is_checkpoint_state and self.sliding_window is None:
            raise ValueError("Checkpoint state requires a rolling history window")
        if self.preserve_prefill_history and not self.is_checkpoint_state:
            raise ValueError("Preserved Prefill history requires checkpoint state")
        if self.prefill_tail_tokens is not None:
            if self.prefill_tail_tokens <= 0 or not self.is_eagle_group:
                raise ValueError("KV cache prefill_tail_tokens requires a positive EAGLE tail extent")
        if self.sliding_window is not None:
            if self.sliding_window <= 0:
                raise ValueError("KV cache sliding_window must be positive")
            if self.sliding_window % self.spec.token_capacity:
                raise ValueError(
                    "KV cache sliding_window must be a multiple of the block token capacity"
                )
            if self.sliding_window // self.spec.token_capacity > self.max_blocks_per_seq:
                raise ValueError(
                    "KV cache sliding_window requires more blocks than max_blocks_per_seq"
                )


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime limits and device placement for one loaded model."""

    page_size: int = 64
    max_batch_size: int = 1
    max_seq_len: int = 4096
    # Host-side tensor placement.  NPU executors manage device memory through
    # the DistributedWorker internally — keep this as ``"cpu"``.
    device: str = "cpu"
    kv_dtype: str = "bfloat16"
    weight_dtype: str = "bfloat16"
    total_kv_pages: int | None = None
    # Fraction of total NPU HBM the server is allowed to use (weights + activations + KV).
    npu_memory_utilization: float = 0.90
    kv_offload_bytes: int = 0
    kv_offload_backend: str = "simpler"
    kv_ssd_bytes: int = 0
    kv_ssd_path: str | None = None
    # Max tokens processed per scheduling step (chunked-prefill granularity).
    max_num_batched_tokens: int = 4096
    # Optional per-DP-partition token cap per scheduling step. Used by
    # overlapped DP/EP executors whose resident prefill graph is sized per DP
    # rank while the scheduler coordinates all partitions in one step.
    max_num_batched_tokens_per_partition: int | None = None
    # Optional model/kernel limit for one request's active prefill tokens in a
    # single dispatch. ``None`` means the model has no stricter per-request
    # limit than ``max_num_batched_tokens``.
    max_prefill_tokens_per_request: int | None = None
    # Unfinished prompt chunks preserve this kernel recurrence boundary. The
    # final prompt tail can have any length. Other models use token granularity.
    prefill_chunk_alignment: int = 1
    # User-selectable scheduler chunk sizes supported by this model. Empty
    # means that the shared scheduler imposes no model-specific allowlist.
    prefill_chunk_size_choices: tuple[int, ...] = ()
    # V4.1: run Decoder Prefill only over the bounded final SWA replay interval.
    bounded_decoder_replay: bool = True
    # Keep full prefill chunks intact when another request leaves a smaller
    # step budget. Short final spans can still share a step.
    preserve_prefill_chunks: bool = False
    # Whether speculative decoding can safely consume a prompt produced by
    # more than one prefill dispatch.
    supports_chunked_prefill_with_speculation: bool = True
    # A nonzero window opts into grouped prefix caching with private draft
    # caches rebuilt from this many freshly prefilled suffix tokens.
    speculative_prefix_cache_replay_tokens: int = 0
    prefix_cache_replay_before_hit: bool = False
    # Source-token cadence for sparse grouped state checkpoints; zero keeps
    # only replay/shared boundaries. Independent of the Prefill chunk size.
    prefix_cache_retention_interval: int = 8192
    # Whether the kernel requires each scheduler step to contain prefill or
    # decode work, never both.
    requires_homogeneous_prefill_decode: bool = False
    # Compile-time generation limit used by model-specific runners.
    max_new_tokens: int = 256
    # Extra cache positions and execution tokens reserved for speculative decode.
    num_speculative_tokens: int = 0
    # Model-specific cache families. Empty means the generic single KV pool.
    kv_cache_groups: tuple[KVCacheGroupSpec, ...] = ()
    # Simpler ring sizing forwarded per-dispatch through pypto's RunConfig
    # (CallConfig.runtime_env) on every l3_worker.run/submit — replacing the
    # process-wide PTO2_RING_* envs, which sized rings for every worker in the
    # process, not just L3 dispatches. Each field takes a scalar (broadcast to
    # all scope-depth rings) or a list of exactly 4 ints sizing rings 0..3;
    # ``None`` leaves the field unset so the pypto runtime's own default
    # applies.
    ring_dep_pool: int | list[int] | None = None
    ring_task_window: int | list[int] | None = None
    ring_heap: int | list[int] | None = None
    # Chip scheduler policy, independent of backend and onboard/simulation mode.
    chip_runtime: Literal["tensormap_and_ringbuffer", "host_build_graph"] = "tensormap_and_ringbuffer"
    # Per-step Decode width, independent of resident KV slots and the token budget.
    max_decode_requests_per_partition: int | None = None
    # Policy when resident decode requests exceed max_decode_requests_per_partition:
    # "round_robin" rotates dispatched requests to share step width across all resident
    # requests; "fifo" keeps the oldest active requests pinned every step for low TPOT
    # while extra resident slots stage incoming PD transfers and fill tail-held bubbles.
    decode_scheduling_policy: Literal["round_robin", "fifo"] = "round_robin"

    def __post_init__(self) -> None:
        if type(self.bounded_decoder_replay) is not bool:
            raise ValueError("bounded_decoder_replay must be boolean")
        if self.max_num_batched_tokens_per_partition is not None and (
            type(self.max_num_batched_tokens_per_partition) is not int
            or self.max_num_batched_tokens_per_partition <= 0
        ):
            raise ValueError("max_num_batched_tokens_per_partition must be a positive integer")
        if self.max_decode_requests_per_partition is not None and (
            type(self.max_decode_requests_per_partition) is not int
            or self.max_decode_requests_per_partition <= 0
        ):
            raise ValueError("max_decode_requests_per_partition must be a positive integer")
        if self.decode_scheduling_policy not in ("round_robin", "fifo"):
            raise ValueError(
                "decode_scheduling_policy must be 'round_robin' or 'fifo', "
                f"got {self.decode_scheduling_policy!r}"
            )
        if self.chip_runtime not in ("tensormap_and_ringbuffer", "host_build_graph"):
            raise ValueError(f"Unsupported chip runtime: {self.chip_runtime}")
        if type(self.prefix_cache_retention_interval) is not int or self.prefix_cache_retention_interval < 0:
            raise ValueError("prefix_cache_retention_interval must be a nonnegative integer")


@dataclass(frozen=True)
class LayerSpec:
    """Shape metadata for one transformer layer."""

    layer_idx: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int


@dataclass
class RuntimeModel:
    """Loaded model tensors plus runtime and architecture metadata."""

    config: ModelConfig
    runtime: RuntimeConfig
    embed_tokens: torch.Tensor
    final_norm_weight: torch.Tensor
    lm_head: torch.Tensor
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class ModelRecord:
    """Engine registry entry for one initialized model."""

    config: ModelConfig
    runtime: RuntimeConfig
    tokenizer: TokenizerAdapter
    layer_specs: list[LayerSpec]
    runtime_model: RuntimeModel


@dataclass
class LoadedModel:
    """Model-loader result before registration with the engine."""

    model_id: str
    model_dir: str
    config: ModelConfig
    tokenizer: TokenizerAdapter
    layer_specs: list[LayerSpec]
    runtime_model: RuntimeModel


@dataclass
class SamplingParams:
    """Internal sampling parameters derived from generation config."""

    temperature: float
    top_p: float
    top_k: int | None = None
    seed: int | None = None
    forbidden_token_ids: tuple[int, ...] = ()


@dataclass
class SamplingCandidates:
    """Device-selected sampling candidates for host-side final sampling."""

    values: torch.Tensor
    token_ids: torch.Tensor


@dataclass
class RequestState:
    """Mutable per-request state tracked during generation."""

    request_id: str
    model_id: str
    prompt: str
    prompt_token_ids: list[int]
    generated_token_ids: list[int] = field(default_factory=list)
    sampling_params: SamplingParams | None = None
    status: Literal["waiting", "prefill", "decode", "finished", "aborted", "error"] = "waiting"
    max_new_tokens: int = 0
    stop_strings: tuple[str, ...] = ()
    eos_token_id: int | None = None
    seq_len: int = 0
    num_prompt_tokens: int = 0
    kv_allocation: "KvAllocation | None" = None
    output_text: str = ""


@dataclass
class KvAllocation:
    """Paged KV-cache allocation assigned to one request."""

    request_id: str
    model_id: str
    page_ids: list[int]
    tokens_capacity: int
    tokens_used: int = 0


@dataclass(frozen=True)
class StopTokenMask:
    """Immutable dispatch-time stop constraint for device sampling."""

    stop_token_ids: tuple[int, ...]
    remaining_tokens: int


@dataclass
class PrefillBatch:
    """Packed inputs for a batched prompt prefill call."""

    request_ids: list[str]
    token_ids: torch.Tensor
    input_embeddings: torch.Tensor | None
    seq_lens: list[int]
    chunk_lens: list[int]
    chunk_offsets: list[int]
    chunk_starts: list[int]
    # Stable full prompt lengths. Unlike seq_lens, these do not change between
    # chunked-prefill steps and let device prepare identify the terminal chunk.
    prompt_lens: list[int] = field(default_factory=list)
    # Immutable prefix pages may extend beyond the first replayed token.
    prefix_cache_hit_tokens: list[int] = field(default_factory=list)
    allow_device_greedy_sampling: bool = False
    allow_device_topk_sampling: bool = False
    kv_allocations: list[KvAllocation] = field(default_factory=list)
    block_ids: list[list[int]] = field(default_factory=list)
    block_ids_by_group: list[dict[str, list[int]]] = field(default_factory=list)
    read_block_ids_by_group: list[dict[str, dict[int, int]]] = field(default_factory=list)
    checkpoint_ends: list[tuple[int, ...]] = field(default_factory=list)
    state_write_block_ids_by_group: list[dict[str, list[int]]] = field(default_factory=list)
    checkpoint_block_ids_by_group: list[dict[str, dict[int, int]]] = field(default_factory=list)
    cache_partitions: list[int | None] = field(default_factory=list)
    # Opaque request-local generation constraints, interpreted only by capable runners.
    constraint_states: dict[str, object] = field(default_factory=dict)
    stop_token_masks: dict[str, StopTokenMask] = field(default_factory=dict)
    sampling_params: dict[str, SamplingParams] = field(default_factory=dict)

    # Exact token history for runners restoring a request-private prefix checkpoint.
    prefix_token_ids: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def has_terminal_chunk(self) -> bool:
        return not self.prompt_lens or any(
            end >= prompt for end, prompt in zip(self.seq_lens, self.prompt_lens, strict=True)
        )


@dataclass
class PrefillResult:
    """Outputs from prompt prefill."""

    last_hidden: torch.Tensor | None
    logits: torch.Tensor
    sampled_token_ids: torch.Tensor | None = None
    sampling_candidates: SamplingCandidates | None = None
    next_hidden_states: torch.Tensor | None = None


@dataclass
class DecodeBatch:
    """Inputs for one batched decode step."""

    request_ids: list[str]
    token_ids: torch.Tensor
    # Host-embedding executors (for example DeepSeek) consume hidden_states.
    # Device-embedding executors (for example Qwen) gather embeddings from
    # token_ids inside the decode kernel and leave this as None.
    hidden_states: torch.Tensor | None
    seq_lens: torch.Tensor
    allow_device_greedy_sampling: bool = False
    allow_device_topk_sampling: bool = False
    sampling_params: list[SamplingParams] = field(default_factory=list)
    kv_allocations: list[KvAllocation] = field(default_factory=list)
    block_ids: list[list[int]] = field(default_factory=list)
    block_ids_by_group: list[dict[str, list[int]]] = field(default_factory=list)
    cache_partitions: list[int | None] = field(default_factory=list)
    constraint_states: dict[str, object] = field(default_factory=dict)
    stop_token_masks: dict[str, StopTokenMask] = field(default_factory=dict)
    # Committed first tokens from prefill handoffs, independent of later Decode output.
    prefill_first_tokens: tuple[tuple[str, int], ...] = ()
    # Optional MTP context for models (e.g. DeepSeek V4) that decode two real
    # trailing tokens per step. ``prev_token_ids`` holds the token id at absolute
    # position ``seq_len-2`` per request (shape ``[B]``) and ``prev_hidden_states``
    # its embedding (shape ``[B, hidden]``). Left ``None`` for single-token decoders.
    prev_token_ids: torch.Tensor | None = None
    prev_hidden_states: torch.Tensor | None = None
    # Optional serving-owned DSpark stage arguments for one complete target ->
    # accept -> drafter -> Markov -> commit round.
    dspark_stages: object | None = None
    # Opaque registration identities retained by prepared execution. Holding the
    # objects prevents identity reuse when a request ID is registered again.
    request_generations: tuple[object, ...] = ()
    prepared_step_id: int | None = None
    token_ids_from_predecessor: bool = False


class ExecutorFatalError(RuntimeError):
    """The executor cannot safely accept new work before it is retired."""


class StaleDecodeMetadata(ValueError):
    """The current decode batch differs from its prepared metadata."""


@dataclass
class DecodeResult:
    """Outputs from one decode step."""

    hidden_states: torch.Tensor | None
    # None on an integrated device-sampling path: the host consumes sampled_token_ids and
    # the logits buffer stays device-resident (never copied back).
    logits: torch.Tensor | None
    sampled_token_ids: torch.Tensor | None = None
    sampling_candidates: SamplingCandidates | None = None
    next_hidden_states: torch.Tensor | None = None
    accepted_token_ids: list[list[int]] | None = None
    # Actual verified drafts per request, before scheduler output truncation.
    # None disables speculation metrics; zero denotes a target-only fallback.
    num_draft_tokens: list[int] | None = None


@dataclass
class GenerateResult:
    """Final text, generated IDs, and stop reason for one request."""

    text: str
    token_ids: list[int]
    finish_reason: str
