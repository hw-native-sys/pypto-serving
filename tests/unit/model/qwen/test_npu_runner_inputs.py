# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
import torch
from simpler.task_interface import DataType

from pypto_serving.config.types import (
    DecodeBatch,
    ModelConfig,
    PrefillBatch,
    RuntimeConfig,
    RuntimeModel,
    SamplingParams,
)
from pypto_serving.model.qwen.npu_runner import (
    _CompiledKernels,
    _L3Callable,
    Qwen314BModelRunner as ModelRunner,
    QwenLayout,
)
from pypto_serving.serving.memory.kv_cache import KvCacheManager
from pypto_serving.worker.worker import WorkerTensor


ROOT = Path(__file__).resolve().parents[1]
QWEN3_KERNEL_DIR = ROOT / "pypto-lib" / "models" / "qwen3" / "14b"


# Kernel-side names are independent of the runner's TaskArgs aliases.
_QWEN_WEIGHTS = ("input_rms_weight", "wq", "wk", "wv", "q_norm_weight", "k_norm_weight")
_QWEN_TAIL_WEIGHTS = (
    "wo", "w_gate", "w_up", "w_down", "post_rms_weight", "final_norm_weight", "lm_head_weight",
)
_QWEN_PREFILL = (
    "input_ids", "seq_lens", "chunk_lens", "chunk_offsets", *_QWEN_WEIGHTS,
    "rope_cos", "rope_sin", "block_table", "slot_mapping", "k_cache", "v_cache",
    *_QWEN_TAIL_WEIGHTS, "embed_weight", "out",
)
_QWEN_DECODE = (
    *_QWEN_WEIGHTS, "seq_lens", "block_table", "slot_mapping", "rope_cos", "rope_sin",
    "k_cache", "v_cache", *_QWEN_TAIL_WEIGHTS, "out", "embed_weight", "sampled_ids_in",
    "sampled_ids", "next_hidden",
)


def _qwen_decode_signature(kernel_signature, feedback):
    outputs = ("out", "sampled_ids", "next_hidden")
    extra = ("host_ids",) if feedback else ()
    return kernel_signature((*_QWEN_DECODE, *extra), inout=("k_cache", "v_cache"), outputs=(*outputs, *extra))


def _model(
    max_batch_size: int,
    max_seq_len: int = 128,
    page_size: int = 64,
    eos_token_id: int | None = None,
    max_num_batched_tokens: int = 4096,
) -> RuntimeModel:
    config = ModelConfig(
        model_id="test-model",
        architecture="qwen3",
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        bos_token_id=None,
        eos_token_id=eos_token_id,
        pad_token_id=None,
        torch_dtype="bfloat16",
    )
    runtime = RuntimeConfig(
        page_size=page_size,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        device="cpu",
        max_num_batched_tokens=max_num_batched_tokens,
    )
    return RuntimeModel(
        config=config,
        runtime=runtime,
        embed_tokens=torch.zeros(config.vocab_size, config.hidden_size),
        final_norm_weight=torch.ones(config.hidden_size),
        lm_head=torch.zeros(config.vocab_size, config.hidden_size),
    )


def _compiled_kernels(
    model: RuntimeModel,
    *,
    callable_: _L3Callable | None = None,
    decode_weights: dict[str, torch.Tensor] | None = None,
) -> _CompiledKernels:
    kernel_batch = model.runtime.max_batch_size
    sampled_ids_width = 8
    max_seq = model.runtime.max_seq_len
    hidden_size = model.config.hidden_size
    intermediate_size = model.config.intermediate_size
    head_dim = model.config.head_dim
    kv_hidden = model.config.num_key_value_heads * head_dim
    max_blocks = (max_seq + model.runtime.page_size - 1) // model.runtime.page_size
    if callable_ is None:
        callable_ = _L3Callable(
            compiled=object(),
            name="fake",
            aicpu_thread_num=1,
        )
    if decode_weights is None:
        decode_weights = {
            "decode_input_rms_weight": torch.ones(1, hidden_size),
            "decode_wq": torch.zeros(hidden_size, hidden_size),
            "decode_wk": torch.zeros(hidden_size, kv_hidden),
            "decode_wv": torch.zeros(hidden_size, kv_hidden),
            "decode_q_norm_weight": torch.ones(1, head_dim),
            "decode_k_norm_weight": torch.ones(1, head_dim),
            "decode_wo": torch.zeros(hidden_size, hidden_size),
            "decode_post_rms_weight": torch.ones(1, hidden_size),
            "decode_w_gate": torch.zeros(hidden_size, intermediate_size),
            "decode_w_up": torch.zeros(hidden_size, intermediate_size),
            "decode_w_down": torch.zeros(intermediate_size, hidden_size),
        }
    return _CompiledKernels(
        prefill=callable_,
        decode=callable_,
        topk_select=callable_,
        final_norm_weight=torch.ones(1, hidden_size),
        rope_cos=torch.zeros(max_seq, head_dim),
        rope_sin=torch.zeros(max_seq, head_dim),
        padded_vocab=model.config.vocab_size,
        padded_lm_head_weight=torch.zeros(model.config.vocab_size, hidden_size),
        padded_embed_weight=torch.zeros(model.config.vocab_size, hidden_size),
        decode_weights=decode_weights,
        layout=QwenLayout(
            kernel_batch=kernel_batch,
            max_seq_len=max_seq,
            page_size=model.runtime.page_size,
            max_blocks_per_seq=max_blocks,
            padded_vocab=model.config.vocab_size,
            hidden_size=hidden_size,
            sampled_ids_width=sampled_ids_width,
            topk_width=4,
        ),
    )


@pytest.mark.parametrize("window", [None, 262144, [65536, 131072, 262144, 262144]])
def test_shared_worker_uses_dispatch_ring_capacities(monkeypatch, window):
    import pypto.runtime

    model = _model(max_batch_size=1)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    runner._configure_l3_rings(SimpleNamespace(ring_task_window=window, ring_heap=None, ring_dep_pool=None))
    initialized = []

    def create_worker(programs, config=None):
        initialized.append(config)
        return object()

    monkeypatch.setattr(pypto.runtime, "DistributedWorker", create_worker)
    worker = runner._shared_l3_worker()
    assert runner._shared_l3_worker() is worker
    assert initialized == [runner._l3_run_config]
    if window is not None:
        assert initialized[0].ring_task_window == window


def test_kv_cache_capacity_uses_actual_runtime_batch_size():
    model = _model(max_batch_size=1, max_seq_len=128, page_size=64)
    manager = KvCacheManager()
    manager.register_model(model.config.model_id, model.config, model.runtime)

    k_cache, _ = manager.materialize_single_layer_cache(model.config.model_id, 0)
    assert k_cache.shape[0] == 1 * 2 * model.config.num_key_value_heads * model.runtime.page_size


def test_prefill_inputs_pack_actual_tokens_into_fixed_kernel_buffers():
    model = _model(max_batch_size=15)
    manager = KvCacheManager()
    manager.register_model(model.config.model_id, model.config, model.runtime)
    compiled = _compiled_kernels(model)
    runner = ModelRunner(
        compiled=compiled,
    )
    allocations = [
        manager.allocate_for_prompt(model.config.model_id, f"req-{idx}", idx + 1) for idx in range(2)
    ]
    seq_lens = [idx + 1 for idx in range(len(allocations))]
    prepared = runner._prepare_prefill_inputs(
        model,
        PrefillBatch(
            request_ids=[alloc.request_id for alloc in allocations],
            token_ids=torch.tensor([1, 2, 3], dtype=torch.long),
            input_embeddings=None,
            seq_lens=seq_lens,
            chunk_lens=[1, 2],
            chunk_offsets=[0, 1],
            chunk_starts=[0, 0],
            kv_allocations=allocations,
        ),
    )

    prefill = runner._prefill_task_args.tensors
    assert prepared.actual_batch == 2
    assert prepared.token_ids.shape == (3,)
    assert prepared.token_ids.tolist() == [1, 2, 3]
    assert prefill["seq_lens"].shape == (model.runtime.max_batch_size,)
    assert prefill["seq_lens"][:2].tolist() == [1, 2]
    assert prefill["seq_lens"][2:].tolist() == [0] * (model.runtime.max_batch_size - 2)
    assert prefill["chunk_lens"][:2].tolist() == [1, 2]
    assert prefill["chunk_lens"][2:].tolist() == [0] * (model.runtime.max_batch_size - 2)
    assert prefill["chunk_offsets"][:2].tolist() == [0, 1]
    assert prefill["chunk_offsets"][2:].tolist() == [0] * (model.runtime.max_batch_size - 2)
    assert prefill["block_table"].shape == (model.runtime.max_batch_size * 2,)
    assert prefill["block_table"][0].item() == allocations[0].page_ids[0]
    assert prefill["block_table"][4:].tolist() == [-1] * (prefill["block_table"].numel() - 4)
    assert prepared.slot_mapping.shape == (3,)
    assert prepared.slot_mapping.data_ptr() == prefill["slot_mapping"].data_ptr()
    assert prepared.slot_mapping[2].item() == manager.slot_mapping_for_request(allocations[1], 1)


def test_prefill_inputs_pack_resumed_chunk_metadata():
    model = _model(max_batch_size=1, max_seq_len=8, page_size=2)
    manager = KvCacheManager()
    manager.register_model(model.config.model_id, model.config, model.runtime)
    runner = ModelRunner(
        compiled=_compiled_kernels(model),
    )
    alloc = manager.allocate_for_prompt(model.config.model_id, "req-0", 4)

    prepared = runner._prepare_prefill_inputs(
        model,
        PrefillBatch(
            request_ids=[alloc.request_id],
            token_ids=torch.tensor([5, 6], dtype=torch.long),
            input_embeddings=None,
            seq_lens=[4],
            chunk_lens=[2],
            chunk_offsets=[0],
            chunk_starts=[2],
            kv_allocations=[alloc],
        ),
    )

    prefill = runner._prefill_task_args.tensors
    assert prepared.token_ids.tolist() == [5, 6]
    assert prefill["seq_lens"].tolist() == [4]
    assert prefill["chunk_lens"].tolist() == [2]
    assert prefill["chunk_offsets"].tolist() == [0]
    assert prepared.slot_mapping.tolist() == [
        manager.slot_mapping_for_request(alloc, 2),
        manager.slot_mapping_for_request(alloc, 3),
    ]


def test_write_slot_mapping_rejects_insufficient_pages():
    target = torch.empty(2, dtype=torch.int32).numpy()
    with pytest.raises(ValueError, match="too small"):
        ModelRunner._write_slot_mapping(target, [0], 2, 2, start_pos=1)


def test_write_slot_mapping_fills_target_slice_across_physical_pages():
    target = torch.full((6,), -1, dtype=torch.int32).numpy()

    ModelRunner._write_slot_mapping(target[1:5], [7, 3], 4, 2)

    assert target.tolist() == [-1, 14, 15, 6, 7, -1]


def test_prepare_decode_inputs_writes_compiled_buffers_and_replicates_padding():
    model = _model(max_batch_size=2)
    manager = KvCacheManager()
    manager.register_model(model.config.model_id, model.config, model.runtime)
    compiled = _compiled_kernels(model)
    runner = ModelRunner(compiled=compiled)
    alloc = manager.allocate_for_prompt(model.config.model_id, "req-0", 1)
    prepared = runner._prepare_decode_inputs(
        model,
        DecodeBatch(
            request_ids=[alloc.request_id],
            token_ids=torch.tensor([[7]], dtype=torch.long),
            hidden_states=None,
            seq_lens=torch.tensor([1], dtype=torch.int32),
            kv_allocations=[alloc],
        ),
    )

    decode = runner._decode_task_args.tensors
    assert prepared.actual_batch == 1
    assert prepared.logits is decode["logits"]
    assert decode["token_ids"][:, :1].tolist() == [[7], [7]]
    assert torch.count_nonzero(decode["token_ids"][:, 1:]).item() == 0
    assert decode["seq_lens"].tolist() == [1, 1]
    assert decode["block_table"].reshape(2, 2).tolist() == [
        [alloc.page_ids[0], -1],
        [alloc.page_ids[0], -1],
    ]
    expected_slot = manager.slot_mapping_for_request(alloc)
    assert decode["slot_mapping"].tolist() == [expected_slot, expected_slot]


def test_prepare_decode_inputs_caches_block_table_until_pages_change():
    model = _model(max_batch_size=1)
    manager = KvCacheManager()
    manager.register_model(model.config.model_id, model.config, model.runtime)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    alloc = manager.allocate_for_prompt(model.config.model_id, "req-0", 1)

    def prepare(seq_len: int):
        return runner._prepare_decode_inputs(
            model,
            DecodeBatch(
                request_ids=[alloc.request_id],
                token_ids=torch.tensor([[7]], dtype=torch.long),
                hidden_states=None,
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                kv_allocations=[alloc],
            ),
        )

    prepared = prepare(1)
    cached_pages = runner._decode_block_table_row_pages[0]
    prepare(2)
    assert runner._decode_block_table_row_pages[0] is cached_pages

    alloc.tokens_used = alloc.tokens_capacity
    manager.ensure_one_more_slot(alloc)
    prepared = prepare(model.runtime.page_size + 1)
    assert runner._decode_block_table_row_pages[0] is not cached_pages
    decode = runner._decode_task_args.tensors
    assert decode["block_table"].tolist() == alloc.page_ids


@pytest.mark.parametrize("feedback,buffer_slot", [(False, 0), (True, 0), (True, 1)])
def test_decode_topk_selects_from_device_resident_logits(
    monkeypatch, feedback, buffer_slot, kernel_signature,
):
    model = _model(max_batch_size=1)
    compiled = _compiled_kernels(model)
    compiled.token_feedback = feedback
    compiled.decode = _L3Callable(
        compiled=object(),
        name="decode",
        aicpu_thread_num=1,
    )
    compiled.decode.param_names = _qwen_decode_signature(kernel_signature, feedback)
    compiled.topk_select = _L3Callable(
        compiled=object(),
        name="topk_select",
        aicpu_thread_num=1,
    )
    runner = ModelRunner(compiled=compiled)
    runner._kv_caches = {
        model.config.model_id: SimpleNamespace(
            key_pages=object(),
            value_pages=object(),
        )
    }
    device_logits = object()
    device_next_hidden = object()
    if feedback:
        for slot in runner._decode_slots:
            slot.device_logits = object()
            slot.device_hidden = object()
    monkeypatch.setattr(runner, "_decode_logits_device_arg", lambda: device_logits)
    monkeypatch.setattr(
        runner,
        "_decode_next_hidden_device_arg",
        lambda: device_next_hidden,
    )
    dispatches = []
    monkeypatch.setattr(
        runner,
        "_run_l3",
        lambda callable_spec, *args: dispatches.append((callable_spec, args)),
    )

    batch = DecodeBatch(
        request_ids=["request"],
        token_ids=torch.tensor([[7]], dtype=torch.long),
        hidden_states=None,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        allow_device_topk_sampling=True,
        block_ids=[[0]],
    )
    prepared = runner.prepare_decode(model, batch, buffer_slot=buffer_slot)
    result = runner.run_prepared_decode(model, batch, prepared)
    if feedback:
        device_logits = runner._decode_slots[buffer_slot].device_logits
        device_next_hidden = runner._decode_slots[buffer_slot].device_hidden

    assert result.logits is None
    assert result.sampling_candidates is not None
    assert dispatches[0][0] is compiled.decode
    assert dispatches[0][1][compiled.decode.param_names.index("out")] is device_logits
    assert dispatches[0][1][compiled.decode.param_names.index("next_hidden")] is device_next_hidden
    assert dispatches[1][0] is compiled.topk_select
    assert dispatches[1][1][0] is device_logits


def test_decode_kernel_inputs_reject_multi_token_rows():
    model = _model(max_batch_size=2)
    runner = ModelRunner(compiled=_compiled_kernels(model))

    with pytest.raises(ValueError, match="exactly one token per row"):
        runner._prepare_decode_inputs(
            model,
            DecodeBatch(
                request_ids=["req-0"],
                token_ids=torch.tensor([[3, 4]], dtype=torch.int32),
                hidden_states=None,
                seq_lens=torch.tensor([1], dtype=torch.int32),
                block_ids=[[0]],
            ),
        )


def _decode_batch(*, token=7, length=1, pages=None):
    return DecodeBatch(
        request_ids=["req"], token_ids=torch.tensor([[token]]), hidden_states=None,
        seq_lens=torch.tensor([length], dtype=torch.int32),
        block_ids=[[0] if pages is None else pages],
    )


@pytest.mark.parametrize("kernel_batch", [1, 16])
def test_prepared_decode_overlaps_run_without_overwriting_inputs(monkeypatch, kernel_batch):
    model = _model(max_batch_size=kernel_batch)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    runner._kv_caches[model.config.model_id] = SimpleNamespace(key_pages=object(), value_pages=object())
    running, finish = threading.Event(), threading.Event()
    observed = []

    def dispatch(_callable, *args):
        observed.append(args[22].clone())
        running.set()
        assert finish.wait(timeout=5)
        assert torch.equal(args[22], observed[0])
        args[20].fill_(3)

    monkeypatch.setattr(runner, "_run_l3", dispatch)
    first = _decode_batch(token=10)
    plan = runner.prepare_decode(model, first, buffer_slot=0)
    result, errors = [], []

    def execute():
        try:
            result.append(runner.run_prepared_decode(model, first, plan))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=execute)
    thread.start()
    try:
        assert running.wait(timeout=5), errors
        original = {k: v.clone() for k, v in runner._decode_slots[0].task_args.tensors.items()}
        second = _decode_batch(token=-1, length=65, pages=[1, 2])
        future = runner.prepare_decode(model, second, buffer_slot=1)
        for name, tensor in runner._decode_slots[0].task_args.tensors.items():
            # Outputs are uninitialized until dispatch completes.
            if name in ("token_ids", "seq_lens", "block_table", "slot_mapping"):
                assert torch.equal(tensor, original[name])
            assert tensor.data_ptr() != runner._decode_slots[1].task_args.tensors[name].data_ptr()
        assert runner._decode_slots[1].task_args.tensors["token_ids"].count_nonzero() == 0
    finally:
        finish.set()
        thread.join(timeout=5)
    assert not thread.is_alive() and not errors
    # The producer's committed token is only supplied after early preparation.
    second.token_ids.fill_(11)
    monkeypatch.setattr(runner, "_run_l3", lambda _callable, *args: observed.append(args[22].clone()))
    runner.run_prepared_decode(model, second, future)
    assert observed[1][:, 0].tolist() == [11] * kernel_batch
    assert observed[1][:, 1:].count_nonzero() == 0
    assert runner._decode_slots[1].task_args.tensors["slot_mapping"].tolist() == [128] * kernel_batch
    assert not runner.supports_async_decode_reclaim


@pytest.mark.parametrize("mutation", ["request", "position", "pages", "policy", "sampling", "registration", "step"])
def test_prepared_decode_rejects_changed_snapshot(mutation):
    model = _model(max_batch_size=1)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    batch = _decode_batch()
    batch.request_generations = (SimpleNamespace(request_id="req"),)
    batch.sampling_params = [SamplingParams(temperature=0.0, top_p=1.0)]
    batch.prepared_step_id = 3
    plan = runner.prepare_decode(model, batch, buffer_slot=1)
    if mutation == "request":
        batch.request_ids[0] = "replacement"
    elif mutation == "position":
        batch.seq_lens.add_(1)
    elif mutation == "pages":
        batch.block_ids[0][0] = 1
    elif mutation == "policy":
        batch.allow_device_greedy_sampling = True
    elif mutation == "sampling":
        batch.sampling_params[0].seed = 42
    elif mutation == "step":
        batch.prepared_step_id += 2
    else:
        batch.request_generations = (SimpleNamespace(request_id="req"),)
    with pytest.raises(ValueError, match="changed"):
        runner.run_prepared_decode(model, batch, plan)
    with pytest.raises(ValueError, match="stale"):
        runner.run_prepared_decode(model, batch, plan)


def test_prepared_decode_rejects_reused_slot_and_foreign_runner():
    model = _model(max_batch_size=1)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    other = ModelRunner(compiled=_compiled_kernels(model))
    batch = _decode_batch()
    plan = runner.prepare_decode(model, batch, buffer_slot=0)
    runner.prepare_decode(model, batch, buffer_slot=0)
    with pytest.raises(ValueError, match="stale"):
        runner.run_prepared_decode(model, batch, plan)
    with pytest.raises(ValueError, match="another runner"):
        other.run_prepared_decode(model, batch, plan)
    with pytest.raises(ValueError, match="Invalid"):
        runner.prepare_decode(model, batch, buffer_slot=2)


def test_prepared_decode_rejects_row_reorder_and_rebuilds_slot_cache(monkeypatch):
    model = _model(max_batch_size=2)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    runner._kv_caches[model.config.model_id] = SimpleNamespace(key_pages=object(), value_pages=object())
    batch = DecodeBatch(
        request_ids=["a", "b"], token_ids=torch.tensor([[7], [8]]), hidden_states=None,
        seq_lens=torch.tensor([1, 2]), block_ids=[[0], [1]],
    )
    plan = runner.prepare_decode(model, batch, buffer_slot=1)
    batch.request_ids.reverse()
    batch.block_ids.reverse()
    batch.seq_lens = batch.seq_lens.flip(0)
    batch.token_ids = batch.token_ids.flip(0)
    with pytest.raises(ValueError, match="changed"):
        runner.run_prepared_decode(model, batch, plan)
    plan = runner.prepare_decode(model, batch, buffer_slot=1)
    dispatches = []
    monkeypatch.setattr(runner, "_run_l3", lambda _callable, *args: dispatches.append(args))
    runner.run_prepared_decode(model, batch, plan)
    assert dispatches[0][7].reshape(2, -1).tolist() == [[1, -1], [0, -1]]
    assert dispatches[0][8].tolist() == [65, 0]


def test_failed_dispatch_consumes_ticket_and_allows_next_slot_use(monkeypatch):
    model = _model(max_batch_size=1)
    runner = ModelRunner(compiled=_compiled_kernels(model))
    runner._kv_caches[model.config.model_id] = SimpleNamespace(key_pages=object(), value_pages=object())
    batch = _decode_batch()
    plan = runner.prepare_decode(model, batch, buffer_slot=0)

    def fail(*_args):
        raise RuntimeError("device failure")

    monkeypatch.setattr(runner, "_run_l3", fail)
    with pytest.raises(RuntimeError, match="device failure"):
        runner.run_prepared_decode(model, batch, plan)
    with pytest.raises(ValueError, match="stale"):
        runner.run_prepared_decode(model, batch, plan)
    next_plan = runner.prepare_decode(model, batch, buffer_slot=0)
    monkeypatch.setattr(runner, "_run_l3", lambda *_args: None)
    runner.run_prepared_decode(model, batch, next_plan)


def _feedback_runner(monkeypatch, kernel_batch=1, *, kernel_signature=None):
    from pypto_serving.config.types import SamplingParams
    from pypto_serving.model.qwen.feedback import TokenVersion

    model = _model(max_batch_size=kernel_batch)
    compiled = _compiled_kernels(model)
    compiled.token_feedback = True
    if kernel_signature:
        compiled.decode.param_names = _qwen_decode_signature(kernel_signature, feedback=True)
        legacy_names = (*_QWEN_DECODE, "host_ids")
    runner = ModelRunner(compiled=compiled)
    runner._kv_caches[model.config.model_id] = SimpleNamespace(key_pages=object(), value_pages=object())
    runner._feedback.versions = [
        TokenVersion(torch.full((kernel_batch, 8), -100, dtype=torch.int32)) for _ in range(3)
    ]
    for slot in runner._decode_slots:
        slot.device_logits = object()
        slot.device_hidden = object()
    monkeypatch.setattr(runner, "_decode_logits_device_arg", lambda: object())
    monkeypatch.setattr(runner, "_decode_next_hidden_device_arg", lambda: object())
    registrations = tuple(SimpleNamespace(allow_token_feedback=True) for _ in range(kernel_batch))

    def batch(length, token):
        result = _decode_batch(token=token, length=length)
        result.request_ids = ["req"] if kernel_batch == 1 else [f"req-{row}" for row in range(kernel_batch)]
        result.token_ids = result.token_ids.repeat(kernel_batch, 1)
        result.seq_lens = result.seq_lens.repeat(kernel_batch)
        result.prepared_step_id = length
        result.token_ids_from_predecessor = token == 999
        result.block_ids = [[row] for row in range(kernel_batch)]
        result.allow_device_greedy_sampling = True
        result.request_generations = registrations
        result.sampling_params = [SamplingParams(temperature=0.0, top_p=1.0) for _ in range(kernel_batch)]
        return result

    calls = []
    events = []

    class Dispatch:
        done = False

        def __init__(self, args, previous, event):
            self.args, self.previous, self.event = args, previous, event

        def wait(self):
            if self.done:
                return
            assert self.event.wait(5), "test predecessor was never released"
            if self.previous is not None:
                self.previous.wait()
            values = self.args[22][:, :1] + 1
            self.args[23].zero_()
            self.args[23][:, :1].copy_(values)
            self.args[25].copy_(self.args[23])
            self.done = True

    def submit(_callable, *args):
        if kernel_signature:
            by_name = dict(zip(_callable.param_names, args, strict=True))
            args = tuple(by_name[name] for name in legacy_names)
        event = threading.Event()
        dispatch = Dispatch(args, calls[-1] if calls else None, event)
        calls.append(dispatch)
        events.append(event)
        return dispatch

    monkeypatch.setattr(runner, "_submit_l3", submit)
    return model, runner, batch, calls, events


def test_device_feedback_submits_before_predecessor_and_retains_both_consumers(monkeypatch, kernel_signature):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch, kernel_signature=kernel_signature)
    first = batch(1, 7)
    p1 = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(2, 999)
    prepared = runner.prepare_decode(model, second, buffer_slot=1)
    assert not runner.prepared_decode_requires_token(prepared)
    p2 = runner.dispatch_prepared_decode(model, second, prepared)
    assert len(calls) == 2 and not calls[0].done
    with pytest.raises(ValueError, match="FIFO"):
        runner.reclaim_prepared_decode(p2)
    assert calls[1].args[22] is p1.output.tensor
    assert calls[1].args[23] is not calls[0].args[23]
    assert calls[1].args[20] is not calls[0].args[20]
    assert calls[1].args[24] is not calls[0].args[24]
    with pytest.raises(RuntimeError, match="still owned"):
        runner.prepare_decode(model, batch(3, 999), buffer_slot=0)
    events[0].set()
    first_result = runner.reclaim_prepared_decode(p1)
    assert first_result.sampled_token_ids.item() == 8
    assert p1.output.references == 1, "successor must still retain the device input"
    runner._decode_slots[0].task_args.tensors["sampled_ids_host"].fill_(55)
    assert runner.reclaim_prepared_decode(p1).sampled_token_ids.item() == 8
    events[1].set()
    assert runner.reclaim_prepared_decode(p2).sampled_token_ids.item() == 9
    assert p1.output.references == 0
    runner._drain_feedback()
    assert all(v.references == 0 for v in runner._feedback.versions)


@pytest.mark.parametrize("crossing_rows", [16, 1, 8])
def test_device_feedback_continues_across_append_only_page_boundary(monkeypatch, crossing_rows):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch, kernel_batch=16)
    first = batch(64, 7)
    first.seq_lens[crossing_rows:] = 63
    p1 = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(65, 999)
    second.seq_lens = first.seq_lens + 1
    second.block_ids = [
        [row, row + 16] if row < crossing_rows else [row] for row in range(16)
    ]
    p2_ticket = runner.prepare_decode(model, second, buffer_slot=1)
    assert not runner.prepared_decode_requires_token(p2_ticket)
    p2 = runner.dispatch_prepared_decode(model, second, p2_ticket)
    assert len(calls) == 2 and not calls[0].done
    assert p2.source is p1.output
    assert calls[1].args[22] is p1.output.tensor
    # The predecessor still owns its original metadata; the successor stages
    # the expanded page table and first offset in each new page independently.
    first_args = runner._decode_slots[0].task_args.tensors
    next_args = runner._decode_slots[1].task_args.tensors
    assert first_args["block_table"].reshape(16, 2).tolist() == [[row, -1] for row in range(16)]
    assert next_args["block_table"].reshape(16, 2).tolist() == [
        [row, row + 16] if row < crossing_rows else [row, -1] for row in range(16)
    ]
    assert next_args["slot_mapping"].tolist() == [
        (row + 16) * 64 if row < crossing_rows else row * 64 + 63 for row in range(16)
    ]
    events[0].set()
    assert runner.reclaim_prepared_decode(p1).sampled_token_ids.flatten().tolist() == [8] * 16
    assert p1.output.references == 1
    events[1].set()
    assert runner.reclaim_prepared_decode(p2).sampled_token_ids.flatten().tolist() == [9] * 16
    runner._drain_feedback()
    assert all(version.references == 0 for version in runner._feedback.versions)


@pytest.mark.parametrize("change", [
    "replace_old_page", "alias_old_page", "alias_new_page", "append_without_crossing",
    "preallocated_boundary", "registration", "partition", "grouped", "negative_page",
])
def test_feedback_page_boundary_rejects_non_append_only_transition(monkeypatch, change):
    model, runner, batch, _, events = _feedback_runner(monkeypatch, kernel_batch=16)
    first = batch(64, 7)
    second = batch(65, 999)
    second.block_ids = [[row, row + 16] for row in range(16)]
    if change == "replace_old_page":
        second.block_ids[0][0] = 33
    elif change == "alias_old_page":
        second.block_ids[0][1] = 1
    elif change == "alias_new_page":
        second.block_ids[0][1] = second.block_ids[1][1]
    elif change == "append_without_crossing":
        first.seq_lens[0] = 63
        second.seq_lens[0] = 64
    elif change == "preallocated_boundary":
        first.block_ids = [list(pages) for pages in second.block_ids]
    elif change == "registration":
        second.request_generations = tuple(object() for _ in range(16))
    elif change == "partition":
        second.cache_partitions = [1] * 16
    elif change == "grouped":
        second.block_ids_by_group = [{"group": [row]} for row in range(16)]
    else:
        second.block_ids[0][1] = -1

    p1 = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    ticket = runner.prepare_decode(model, second, buffer_slot=1)
    assert runner.prepared_decode_requires_token(ticket)
    events[0].set()
    runner.reclaim_prepared_decode(p1)
    runner._drain_feedback()


def test_feedback_page_boundary_rejects_mutable_allocation_growth(monkeypatch):
    from pypto_serving.config.types import KvAllocation

    model, runner, batch, _, events = _feedback_runner(monkeypatch)
    first = batch(64, 7)
    allocation = KvAllocation("req", "test-model", [0], 64)
    first.kv_allocations = [allocation]
    pending = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(65, 999)
    allocation.page_ids.append(1)
    allocation.tokens_capacity = 128
    second.kv_allocations = [allocation]
    ticket = runner.prepare_decode(model, second, buffer_slot=1)
    assert runner.prepared_decode_requires_token(ticket)
    events[0].set()
    runner.reclaim_prepared_decode(pending)
    runner._drain_feedback()


def test_feedback_page_boundary_rejects_stale_prepared_page_snapshot(monkeypatch):
    from pypto_serving.config.types import StaleDecodeMetadata

    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    first = batch(64, 7)
    pending = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(65, 999)
    second.block_ids = [[0, 1]]
    ticket = runner.prepare_decode(model, second, buffer_slot=1)
    assert not runner.prepared_decode_requires_token(ticket)
    second.block_ids[0][1] = 2
    assert runner.prepared_decode_requires_token(ticket)
    with pytest.raises(StaleDecodeMetadata):
        runner.dispatch_prepared_decode(model, second, ticket)
    assert len(calls) == 1
    events[0].set()
    runner.reclaim_prepared_decode(pending)
    runner._drain_feedback()


def test_feedback_page_boundary_retains_token_versions_on_predecessor_failure(monkeypatch):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    first = batch(64, 7)
    p1 = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(65, 999)
    second.block_ids = [[0, 1]]
    p2 = runner.dispatch_prepared_decode(model, second, runner.prepare_decode(model, second, buffer_slot=1))
    assert p2.source is p1.output
    references = (p1.output.references, p2.output.references)

    def fail():
        raise RuntimeError("cross-page predecessor failure")

    calls[0].wait = fail
    with pytest.raises(RuntimeError, match="cross-page predecessor failure"):
        runner.reclaim_prepared_decode(p1)
    events[1].set()
    with pytest.raises(RuntimeError, match="cross-page predecessor failure"):
        runner.reclaim_prepared_decode(p2)
    assert (p1.output.references, p2.output.references) == references
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.prepare_decode(model, batch(66, 9), buffer_slot=0)
    assert len(calls) == 2


@pytest.mark.parametrize("change", ["registration", "position", "pages", "policy", "request"])
def test_device_feedback_requires_host_token_after_identity_or_policy_change(monkeypatch, change):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    first = batch(1, 7)
    p1 = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(2, 999)
    control = runner.prepare_decode(model, second, buffer_slot=1)
    assert not runner.prepared_decode_requires_token(control)
    if change == "registration":
        second.request_generations = (object(),)
    elif change == "position":
        second.seq_lens.fill_(4)
    elif change == "pages":
        second.block_ids = [[1]]
    elif change == "request":
        second.request_ids = ["different-request"]
    else:
        second.allow_device_greedy_sampling = False
    prepared = runner.prepare_decode(model, second, buffer_slot=1)
    assert runner.prepared_decode_requires_token(prepared)
    events[0].set()
    runner.reclaim_prepared_decode(p1)
    runner._drain_feedback()


def test_feedback_failure_poison_is_retained_for_following_submissions(monkeypatch):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    first = batch(1, 7)
    pending = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))

    def fail():
        raise RuntimeError("device feedback failure")

    calls[0].wait = fail
    from pypto_serving.config.types import ExecutorFatalError

    with pytest.raises(ExecutorFatalError, match="device feedback failure"):
        runner.reclaim_prepared_decode(pending)
    assert pending.output.references > 0
    second = batch(2, 9)
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.prepare_decode(model, second, buffer_slot=1)
    second.allow_device_greedy_sampling = False
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.dispatch_prepared_decode(model, second, pending.prepared)
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.run_prepared_decode(model, second, pending.prepared)
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.run_prefill(model, None)
    assert len(calls) == 1


@pytest.mark.parametrize("policy", ["grammar", "min_tokens", "forbidden", "random", "topk", "host"])
def test_feedback_qualification_rejects_host_modified_tokens(monkeypatch, policy):
    model, runner, make_batch, _, _ = _feedback_runner(monkeypatch)
    batch = make_batch(1, 7)
    if policy == "grammar":
        batch.constraint_states = {"req": object()}
    elif policy == "min_tokens":
        batch.request_generations = (SimpleNamespace(min_tokens=2, allow_token_feedback=True),)
    elif policy == "forbidden":
        batch.sampling_params = [SamplingParams(temperature=0.0, top_p=1.0, forbidden_token_ids=(8,))]
    elif policy == "random":
        batch.sampling_params = [SamplingParams(temperature=0.5, top_p=1.0)]
    elif policy == "topk":
        batch.allow_device_topk_sampling = True
    else:
        batch.allow_device_greedy_sampling = False
    assert not runner._feedback_eligible(batch, model.runtime.max_batch_size)


@pytest.mark.parametrize("change", ["rows", "partial", "pages", "registration", "partition"])
def test_full_batch_dynamic_transition_restarts_from_host_token(monkeypatch, change):
    model, runner, make_batch, calls, events = _feedback_runner(monkeypatch, kernel_batch=16)
    first = make_batch(1, 7)
    pending = runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = make_batch(2, 999)
    control = runner.prepare_decode(model, second, buffer_slot=1)
    assert not runner.prepared_decode_requires_token(control)
    if change == "rows":
        second.request_ids.reverse()
        second.request_generations = tuple(reversed(second.request_generations))
        second.block_ids.reverse()
    elif change == "partial":
        second.request_ids = second.request_ids[:7]
        second.request_generations = second.request_generations[:7]
        second.sampling_params = second.sampling_params[:7]
        second.token_ids = second.token_ids[:7]
        second.seq_lens = second.seq_lens[:7]
        second.block_ids = second.block_ids[:7]
    elif change == "pages":
        second.block_ids = [[row, row + 16] for row in range(16)]
    elif change == "registration":
        second.request_generations = tuple(SimpleNamespace(allow_token_feedback=True) for _ in range(16))
    else:
        second.cache_partitions = [1] * 16
    prepared = runner.prepare_decode(model, second, buffer_slot=1)
    assert runner.prepared_decode_requires_token(prepared)
    second.token_ids.fill_(31)
    second.token_ids_from_predecessor = False
    events[0].set()

    def run_sync(_callable, *args):
        assert calls[0].done
        args[23][:, :1].copy_(args[22][:, :1] + 1)
        args[25].copy_(args[23])

    monkeypatch.setattr(runner, "_run_l3", run_sync)
    result = runner.dispatch_prepared_decode(model, second, prepared)
    if change == "partial":
        assert result.sampled_token_ids.flatten().tolist() == [32] * 7
        assert len(calls) == 1
    else:
        assert result.source is None
        assert calls[1].args[22] is not pending.output.tensor
        events[1].set()
        assert runner.reclaim_prepared_decode(result).sampled_token_ids.flatten().tolist() == [32] * 16
    runner._drain_feedback()
    assert all(version.references == 0 for version in runner._feedback.versions)


def test_prefill_drains_feedback_and_next_decode_uses_new_prefill_token(monkeypatch):
    model, runner, make_batch, calls, events = _feedback_runner(monkeypatch)
    first = make_batch(1, 7)
    runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    events[0].set()
    monkeypatch.setattr(runner, "_prepare_prefill_inputs", lambda *_: SimpleNamespace(actual_batch=1))
    monkeypatch.setattr(runner, "_prefill_kernel_args", lambda _: ())
    monkeypatch.setattr(runner, "_materialize_kv_cache", lambda _: None)

    def prefill(_callable, *args):
        assert not args and calls[0].done and runner._feedback.tail is None

    monkeypatch.setattr(runner, "_run_l3", prefill)
    runner.run_prefill(model, SimpleNamespace(
        kv_allocations=[], allow_device_greedy_sampling=False, allow_device_topk_sampling=False,
    ))
    second = make_batch(2, 21)
    pending = runner.dispatch_prepared_decode(model, second, runner.prepare_decode(model, second, buffer_slot=1))
    assert pending.source is None
    events[1].set()
    assert runner.reclaim_prepared_decode(pending).sampled_token_ids.item() == 22
    runner._drain_feedback()


def test_uncertain_submission_keeps_metadata_frozen_and_closes_worker_before_kv(monkeypatch):
    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    order = []
    first = batch(1, 7)
    prepared = runner.prepare_decode(model, first, buffer_slot=0)

    def fail(*args):
        raise RuntimeError("uncertain submission")

    monkeypatch.setattr(runner, "_submit_l3", fail)
    with pytest.raises(RuntimeError, match="uncertain submission"):
        runner.dispatch_prepared_decode(model, first, prepared)
    metadata = runner._decode_slots[0].task_args.tensors["seq_lens"].clone()
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.prepare_decode(model, batch(2, 9), buffer_slot=0)
    assert torch.equal(metadata, runner._decode_slots[0].task_args.tensors["seq_lens"])
    runner._l3_worker = SimpleNamespace(close=lambda: order.append("worker_close"))
    monkeypatch.setattr(runner, "close_kv_cache", lambda: order.append("kv_free"))
    runner.close()
    assert order == ["worker_close"]
    assert not runner._kv_caches


def test_close_waits_for_both_feedback_runs_before_releasing_kv(monkeypatch):
    model, runner, make_batch, calls, events = _feedback_runner(monkeypatch)
    for slot, length in enumerate((1, 2)):
        batch = make_batch(length, 999 if slot else 7)
        runner.dispatch_prepared_decode(model, batch, runner.prepare_decode(model, batch, buffer_slot=slot))
    order, errors = [], []
    entered = threading.Event()

    def close_kv():
        assert all(call.done for call in calls)
        order.append("kv_free")

    runner._l3_worker = SimpleNamespace(close=lambda: order.append("worker_close"))
    monkeypatch.setattr(runner, "close_kv_cache", close_kv)

    def close():
        entered.set()
        try:
            runner.close()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert entered.wait(2)
        assert order == []
        events[0].set()
        events[1].set()
        thread.join(5)
        assert not thread.is_alive() and not errors
        assert order == ["kv_free", "worker_close"]
        assert not runner._feedback.versions
    finally:
        for event in events:
            event.set()
        thread.join(5)


def test_compute_kv_cache_pages_takes_max_of_peak_and_simpler_committed():
    """non_kv = max(peak_non_kv, simpler_committed); kv_budget = total*util - non_kv.

    The driver-visible peak and simpler's committed total overlap (both cover
    weights + arenas), so the larger one must win to avoid over-provisioning.
    ``simpler_committed=0`` (worker/API unknown) must reproduce peak-only sizing.
    """
    model = _model(max_batch_size=1, page_size=64)
    config, runtime = model.config, model.runtime

    total = 10_000_000_000
    free = 6_000_000_000  # peak_non_kv = total - free = 4 GB
    worker = _MemoryInfoFakeWorker(free, total)

    bytes_per_page = (
        config.num_hidden_layers * 2 * config.num_key_value_heads
        * runtime.page_size * config.head_dim * getattr(torch, runtime.kv_dtype).itemsize
    )
    util = runtime.npu_memory_utilization

    def expected(non_kv):
        return max(int(total * util - non_kv) // bytes_per_page, 1)

    # simpler_committed (5 GB) > peak_non_kv (4 GB): the committed view wins.
    pages_committed_dominates = ModelRunner._compute_kv_cache_pages(
        config, runtime, worker, simpler_committed=5_000_000_000,
    )
    assert pages_committed_dominates == expected(5_000_000_000)

    # simpler_committed (2 GB) < peak_non_kv (4 GB): the driver peak wins.
    pages_peak_dominates = ModelRunner._compute_kv_cache_pages(
        config, runtime, worker, simpler_committed=2_000_000_000,
    )
    assert pages_peak_dominates == expected(4_000_000_000)

    # Unknown committed (0) reproduces the pre-commit peak-only behaviour.
    assert ModelRunner._compute_kv_cache_pages(
        config, runtime, worker, simpler_committed=0,
    ) == pages_peak_dominates

    # A larger non-KV footprint leaves fewer KV pages.
    assert pages_committed_dominates < pages_peak_dominates

    # Sizing always queries logical worker 0 — the chip this runner serves.
    assert worker.queried_worker_ids == [0, 0, 0]


@pytest.mark.parametrize("device_id, device_ids, expected_chip", [
    (5, (2, 5, 7), 1),   # device 5 -> chip index 1
    (7, (2, 5, 7), 2),   # device 7 -> chip index 2
    (99, (2, 5, 7), 0),  # device absent from the list -> chip 0
])
def test_query_simpler_committed_queries_current_device_chip(device_id, device_ids, expected_chip):
    committed = {0: 1_000_000_000, 1: 2_000_000_000, 2: 3_000_000_000}
    runner = ModelRunner(compiled=None, device_id=device_id)
    runner._l3_worker = _CommittedFakeWorker(committed, device_ids)

    assert runner._query_simpler_committed() == committed[expected_chip]
    assert runner._l3_worker.queried_chip == expected_chip


def test_query_simpler_committed_returns_zero_when_worker_unavailable():
    runner = ModelRunner(compiled=None, device_id=0)
    runner._l3_worker = None
    assert runner._query_simpler_committed() == 0


def test_query_simpler_committed_returns_zero_when_worker_raises():
    runner = ModelRunner(compiled=None, device_id=0)
    runner._l3_worker = _CommittedFakeWorker({}, device_ids=(0,), raises=True)
    assert runner._query_simpler_committed() == 0


class _FakeWorker:
    _DTYPES = {
        torch.float32: DataType.FLOAT32,
        torch.bfloat16: DataType.BFLOAT16,
        torch.int32: DataType.INT32,
    }

    def __init__(self) -> None:
        self._next_ptr = 1
        self.initialized = True

    def alloc_tensor(self, shape, dtype, init=None):
        nbytes = torch.empty(tuple(shape), dtype=dtype).nbytes
        tensor = WorkerTensor(self._next_ptr, tuple(shape), self._DTYPES[dtype])
        self._next_ptr += nbytes
        return tensor

    def free_tensor(self, tensor):
        return None

    def run(self, compiled, *args, **kwargs):
        return None


class _CommittedFakeWorker:
    """Stand-in for simpler's L3 Worker exposing only committed_device_memory."""

    def __init__(self, committed_by_chip, device_ids, *, raises=False):
        self._committed = committed_by_chip
        self.device_ids = device_ids
        self.raises = raises
        self.queried_chip = None

    def committed_device_memory(self, chip):
        self.queried_chip = chip
        if self.raises:
            raise RuntimeError("worker not ready")
        return self._committed[chip]


class _MemoryInfoFakeWorker:
    """Stand-in for the L3 Worker exposing only device_memory_info."""

    def __init__(self, free, total):
        self._info = (free, total)
        self.queried_worker_ids = []

    def device_memory_info(self, worker_id=0):
        self.queried_worker_ids.append(worker_id)
        return self._info


class _DirtyKvWorker:
    """Model recycled device memory containing NaNs before initialization."""

    def alloc_tensor(self, shape, dtype, init=None):
        self.storage = torch.full(shape, float("nan"), dtype=dtype)
        if init is not None:
            assert init.shape == self.storage.shape
            assert init.dtype == dtype
            self.storage.copy_(init)
        return self.storage


@pytest.mark.parametrize("shape", [(3, 5), (128, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kv_cache_allocation_clears_recycled_nan_pages(monkeypatch, shape, dtype):
    runner = ModelRunner(compiled=None, device_id=0)
    worker = _DirtyKvWorker()
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: worker)

    tensor = runner._alloc_kv_cache_tensor(shape, dtype)

    assert tensor is worker.storage
    assert torch.isfinite(tensor).all()
    assert torch.count_nonzero(tensor) == 0


def test_feedback_submit_failure_retains_versions_until_worker_retirement(monkeypatch):
    model, runner, make_batch, calls, events = _feedback_runner(monkeypatch)
    closed = []
    runner._l3_worker = SimpleNamespace(close=lambda: closed.append("worker"))

    def publish_then_fail(*args):
        raise RuntimeError("submit failed after publication")

    monkeypatch.setattr(runner, "_submit_l3", publish_then_fail)
    batch = make_batch(1, 7)
    ticket = runner.prepare_decode(model, batch, buffer_slot=0)
    from pypto_serving.config.types import ExecutorFatalError

    with pytest.raises(ExecutorFatalError, match="after publication"):
        runner.dispatch_prepared_decode(model, batch, ticket)
    assert sum(version.references for version in runner._feedback.versions) == 1
    with pytest.raises(RuntimeError, match="Prior device feedback"):
        runner.prepare_decode(model, make_batch(2, 9), buffer_slot=1)
    runner.close()
    assert closed == ["worker"]
    assert not runner._feedback.versions and not runner._kv_caches


def test_failure_between_predecessor_selection_and_reservation_blocks_submission(monkeypatch):
    from pypto_serving.config.types import ExecutorFatalError

    model, runner, batch, calls, events = _feedback_runner(monkeypatch)
    first = batch(1, 7)
    runner.dispatch_prepared_decode(model, first, runner.prepare_decode(model, first, buffer_slot=0))
    second = batch(2, 999)
    prepared = runner.prepare_decode(model, second, buffer_slot=1)
    original = runner._decode_kernel_args

    def fail_during_args(**kwargs):
        args = original(**kwargs)
        with runner._feedback.condition:
            runner._feedback.error = RuntimeError("predecessor failed during binding")
        return args

    monkeypatch.setattr(runner, "_decode_kernel_args", fail_during_args)
    with pytest.raises(ExecutorFatalError, match="Prior device feedback"):
        runner.dispatch_prepared_decode(model, second, prepared)
    assert len(calls) == 1


@pytest.mark.parametrize("phase,variant", [("prefill", False), ("prefill", True),
                                           ("decode", False), ("decode", True)])
def test_qwen_kernel_signature_binds_every_slot(kernel_signature, phase, variant, monkeypatch):
    model = _model(max_batch_size=1)
    compiled = _compiled_kernels(model)
    compiled.token_feedback = variant and phase == "decode"
    runner = ModelRunner(compiled=compiled, hbg_prefill=variant and phase == "prefill")
    task_args = getattr(runner, f"_{phase}_task_args")
    spec = getattr(compiled, phase)
    if phase == "prefill":
        legacy = _QWEN_PREFILL + (("host_chunk_lens", "host_chunk_offsets") if variant else ())
        spec.param_names = kernel_signature(legacy, inout=("k_cache", "v_cache"), outputs=("out",))
    else:
        legacy = _QWEN_DECODE + (("host_ids",) if variant else ())
        spec.param_names = _qwen_decode_signature(kernel_signature, variant)
    values = {name: object() for name in legacy}
    monkeypatch.setattr(task_args, "build", lambda: tuple(values.values()))
    if phase == "prefill":
        inputs = SimpleNamespace(token_ids=object(), slot_mapping=object())
        args = runner._prefill_kernel_args(inputs)
        values.update(input_ids=inputs.token_ids, slot_mapping=inputs.slot_mapping)
    else:
        args = runner._decode_kernel_args()
    assert args == tuple(values[name] for name in spec.param_names)
