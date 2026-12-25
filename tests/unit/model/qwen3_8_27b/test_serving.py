# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ast
import json
import re
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from pypto_serving.config.types import PrefillBatch, RuntimeConfig
from pypto_serving.model import model_loader
from pypto_serving.model.model_family import detect_model_family
from pypto_serving.model.qwen3_8_27b import kernel_api
from pypto_serving.model.qwen3_8_27b import npu_executor as executor_module
from pypto_serving.model.qwen3_8_27b import npu_runner as runner_module
from pypto_serving.model.qwen3_8_27b.cache import build_qwen38_cache_group_specs
from pypto_serving.model.qwen3_8_27b.npu_runner import (
    Qwen38Layout,
    Qwen38ModelRunner,
    resident_view,
)
from pypto_serving.model.qwen3_8_27b.serving_config import configure
from pypto_serving.model.qwen3_8_27b.task_args import (
    _DECODE_ORDER,
    _EMBEDDING_ORDER,
    _FINAL_HEAD_ORDER,
    _PREFILL_ORDER,
    decode_task_args,
    embedding_task_args,
    final_head_task_args,
    prefill_task_args,
)
from pypto_serving.model.qwen3_8_27b.weight_spec import (
    QWEN38_ATTENTION_RULES,
    QWEN38_COMMON_RULES,
    QWEN38_GDN_RULES,
    QWEN38_GLOBAL_RULES,
    pack_qwen38_layer,
    qwen38_layer_prefix,
    qwen38_layer_weight_names,
    stage_qwen38_weights,
)
from pypto_serving.model.serving_config import ServingOptions
from pypto_serving.serving.memory.kv_cache import KvCacheManager


@pytest.fixture
def qwen38_config():
    """Return a factory for the hybrid config body, so a test can mutate its own copy."""

    def _build():
        return {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "vocab_size": 248320,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_value_heads": 48,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "max_position_embeddings": 262144,
            },
        }

    return _build


@pytest.fixture
def qwen38_tiny_tensor():
    """Return ``(name, layer) -> tensor``: real dtypes and rank, two elements per axis."""

    def _tiny_tensor(name: str, layer: int) -> torch.Tensor:
        suffix = name.split(f"layers.{layer}.", 1)[-1]
        value = layer + 1
        if suffix in ("self_attn.k_proj.weight", "self_attn.k_proj.weight_scale"):
            value += 16
        if suffix in ("self_attn.v_proj.weight", "self_attn.v_proj.weight_scale", "linear_attn.in_proj_b.weight"):
            value += 32
        if suffix.endswith("conv1d.weight"):
            return torch.full((2, 1, 3), value, dtype=torch.bfloat16)
        if suffix.endswith("in_proj_a.weight") or suffix.endswith("in_proj_b.weight"):
            return torch.full((1, 2), value, dtype=torch.bfloat16)
        if suffix == "linear_attn.out_proj.weight":
            return torch.full((2, 2), value, dtype=torch.bfloat16)
        if suffix.endswith("weight_scale"):
            return torch.full((2, 1), float(value))
        if suffix.endswith("layernorm.weight") or suffix.endswith("norm.weight"):
            return torch.full((2,), value, dtype=torch.bfloat16)
        if suffix.endswith("A_log") or suffix.endswith("dt_bias"):
            return torch.full((2,), value, dtype=torch.bfloat16)
        return torch.full((2, 2), value, dtype=torch.int8)

    return _tiny_tensor


def test_qwen38_groups_match_kernel_pools():
    kv, state = build_qwen38_cache_group_specs(8192)

    assert kv.name == "attn_kv"
    assert kv.layer_indices == tuple(range(3, 64, 4))
    assert kv.spec.block_size == 128
    # 16 layers x K/V x 128 positions x 4 heads x 256 columns x BF16.
    assert kv.spec.page_size_bytes == 8_388_608
    assert kv.max_blocks_per_seq == 64

    assert state.name == "gdn_state"
    assert state.layer_indices == tuple(layer for layer in range(64) if layer % 4 != 3)
    assert state.spec.block_size == 8192
    assert state.max_blocks_per_seq == 1
    # 48 layers x ([3, 10240] BF16 convolution + [48, 128, 128] FP32 state).
    assert state.spec.page_size_bytes == 153_944_064
    assert state.num_partitions == kv.num_partitions == 1


@pytest.mark.parametrize("max_seq_len,kv_pages", [(1, 1), (128, 1), (129, 2), (8192, 64)])
def test_qwen38_groups_cover_context_with_one_state_slot(max_seq_len, kv_pages):
    kv, state = build_qwen38_cache_group_specs(max_seq_len)
    manager = KvCacheManager(enable_prefix_cache=True)
    manager.init_groups((kv, state), max_batch_size=2, primary_num_blocks=2 * kv_pages)

    assert kv.max_blocks_per_seq == kv_pages
    assert manager.required_group_block_counts(max_seq_len) == {
        "attn_kv": kv_pages,
        "gdn_state": 1,
    }
    if max_seq_len == 8192:
        assert manager.group_prefix_cache_alignment == 8192
        assert manager.published_group_block_counts(128) == {
            "attn_kv": 1,
            "gdn_state": 0,
        }
    first = manager.ensure_group_blocks("first", 1)
    first_state_id = first["gdn_state"][0]
    first = manager.ensure_group_blocks("first", max_seq_len)
    second = manager.ensure_group_blocks("second", max_seq_len)
    assert len(first["attn_kv"]) == len(second["attn_kv"]) == kv_pages
    assert first["gdn_state"] == [first_state_id]
    assert len(second["gdn_state"]) == 1
    assert second["gdn_state"] != first["gdn_state"]
    assert not manager.can_ensure_group_blocks("third", 1)


@pytest.mark.parametrize("invalid", [0, -1, 262145, 1.5, True])
def test_qwen38_groups_reject_invalid_context(invalid):
    with pytest.raises(ValueError, match="max_seq_len"):
        build_qwen38_cache_group_specs(invalid)


def test_rule_names_and_task_signatures_match_pypto_lib():
    kernel_dir = executor_module.find_kernel_dir()
    with executor_module._qwen38_import_context(kernel_dir) as load:
        layer_weight_specs = load("contract").layer_weight_specs
        for layer in range(64):
            expected = {spec.name for spec in layer_weight_specs(layer) if not spec.is_zero_offset}
            assert set(qwen38_layer_weight_names(layer)) == expected

    sources = (
        ("prefill_text_fwd.py", "qwen3_prefill_text_fwd", "l3_prefill_fwd", _PREFILL_ORDER),
        ("decode_fwd.py", "qwen3_decode_fwd", "l3_decode_fwd", _DECODE_ORDER),
        ("embedding.py", "_qwen3_embedding", "l3_embedding", _EMBEDDING_ORDER),
        ("rms_lm_head.py", "_qwen3_rms_lm_head", "l3_rms_lm_head", _FINAL_HEAD_ORDER),
    )
    for filename, kernel_entry, host_entry, task_names in sources:
        tree = ast.parse((kernel_dir / filename).read_text())
        found = {
            node.name: tuple(arg.arg for arg in node.args.args)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in (kernel_entry, host_entry)
        }
        assert found[kernel_entry] == found[host_entry]
        assert sorted(found[host_entry]) == sorted(task_names)


def test_kernel_capabilities_match_dispatch_geometry():
    contract = executor_module.load_qwen38_serving_contract()
    layout = Qwen38Layout(4096, 2, 2048, 64)
    kv, _ = build_qwen38_cache_group_specs(layout.max_seq_len)
    assert contract.kv_page_tokens == kv.spec.block_size
    assert contract.decode_batch_tile == layout.decode_batch_pad
    assert contract.prefill_tile_tokens == layout.prefill_tokens
    assert contract.prefill_request_alignment * Qwen38Layout(4096, 16, 2048, 512).max_prefill_rows == 2048


@pytest.mark.parametrize("family, platform, packed", [
    ("qwen3_5_0_8b", "a5", False),
    ("qwen3_5_0_8b", "a5sim", False),
    ("qwen3_5_0_8b", "a2a3", True),
    ("qwen3_8_27b", "a5", True),
])
def test_prefill_budget_follows_kernel_selection(family, platform, packed):
    config = kernel_api.model_config(family)
    runtime = RuntimeConfig(page_size=128, max_num_batched_tokens=1024)
    options = ServingOptions(
        checkpoint={
            "model_type": "qwen3_5", "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers, "num_attention_heads": config.num_attention_heads,
            "full_attention_interval": config.full_attention_interval,
        },
        model_dir="", runtime=runtime, platform=platform, devices=(0,), dp_size=1, tp_size=1, ep_size=1,
        data_parallel_routing="least_pending_tokens", lm_head_tp=None, pd_role=None,
        enable_chunked_prefill=True, long_prefill_token_threshold=2048,
        enable_prefix_caching=False, eplb=None,
    )
    model = SimpleNamespace(config=config, extra={"family": family})
    validate = executor_module.Qwen38PyptoExecutor._validate_model
    if packed:
        with pytest.raises(ValueError, match="Packed prefill requires"):
            configure(options)
        valid = configure(replace(options, runtime=replace(runtime, max_num_batched_tokens=2048)))
        model.runtime = valid.runtime
        assert validate(model, platform).packed_prefill
        model.runtime = replace(valid.runtime, max_prefill_tokens_per_request=1024)
        with pytest.raises(ValueError, match="Packed prefill requires"):
            validate(model, platform)
    else:
        model.runtime = configure(options).runtime
        assert model.runtime.max_prefill_tokens_per_request == 1024
        layout = validate(model, platform)
        assert layout.prefill_tokens == 1024
        assert not layout.packed_prefill
        with pytest.raises(ValueError, match="positive"):
            configure(replace(options, runtime=replace(runtime, max_num_batched_tokens=0)))


def test_decode_only_prefill_skips_packed_kernels_and_scratch(monkeypatch):
    config = kernel_api.model_config("qwen3_5_0_8b")
    layout = Qwen38Layout(8192, 2, 8192, 128, config=config, packed_prefill=False)
    executor = object.__new__(executor_module.Qwen38PyptoExecutor)
    executor._platform = "a5"
    executor._compiler = Mock()
    executor._validate_model = Mock(return_value=layout)
    executor._stage_weights = Mock(return_value=({}, {}))
    modules = {name: Mock() for name in ("decode_fwd", "embedding", "rms_lm_head")}
    monkeypatch.setattr(executor_module, "_qwen38_import_context", lambda _: nullcontext(modules.__getitem__))
    compiled = executor._compile_model(SimpleNamespace(extra={"family": "qwen3_5_0_8b"}))
    assert not compiled.prefill_by_rows
    assert not compiled.prefill_ring_heap

    runner = Qwen38ModelRunner(model_id="small", compiled=compiled)
    assert "zero_prefill_residual" not in runner._static_host
    assert "zero_decode_residual" in runner._static_host
    assert set(runner._scratch_specs()) == {"decode_delta_a", "decode_delta_b", "decode_residual_b"}
    assert layout.kv_layer_stride == (layout.num_kv_pages + layout.decode_batch_pad) * layout.page_size
    live_rows = layout.capacity_slots * config.num_linear_layers
    assert layout.decode_scratch_state_row(0) == live_rows
    assert layout.conv_pool_shape[0] == layout.recurrent_pool_shape[0] == live_rows + layout.decode_batch_pad

    worker = Mock()
    worker.device_memory_info.return_value = (2**35, 2**35)
    runner._shared_l3_worker = Mock(return_value=worker)
    runner._upload_static = Mock()
    runner._alloc_kv_cache_tensor = Mock()
    runner._zero_state_range = Mock()
    runner.init_kv_cache("small", config, RuntimeConfig())
    assert runner._run_config.ring_heap is None
    runner._zero_state_range.assert_called_once_with(live_rows, layout.decode_batch_pad)


def test_serving_contract_loads_config_from_selected_checkout(tmp_path, monkeypatch):
    other_config = SimpleNamespace(KV_PAGE_SIZE=64)
    monkeypatch.setitem(sys.modules, "config", other_config)
    original_path = list(sys.path)

    for page_size in (128, 256):
        root = tmp_path / str(page_size)
        kernel_dir = root / "models" / "qwen3_8_27b_w8a8"
        kernel_dir.mkdir(parents=True)
        (kernel_dir / "config.py").write_text(f"KV_PAGE_SIZE = {page_size}\nQWEN3_8_27B = object()\n")
        (kernel_dir / "serving_contract.py").write_text(
            "from types import SimpleNamespace\n"
            + (
                "from .config import KV_PAGE_SIZE, QWEN3_8_27B\n"
                "def make_serving_contract(config):\n"
                "    assert config is QWEN3_8_27B\n"
                "    return SimpleNamespace(schema_version='1', kv_page_tokens=KV_PAGE_SIZE)\n"
                if page_size == 128 else
                "from models.qwen3_8_27b_w8a8.config import KV_PAGE_SIZE\n"
                "QWEN3_8_27B_SERVING_CONTRACT = SimpleNamespace(schema_version='1', kv_page_tokens=KV_PAGE_SIZE)\n"
            )
        )
        contract = executor_module.load_qwen38_serving_contract(str(root))
        assert contract.kv_page_tokens == page_size

    assert sys.modules["config"] is other_config
    assert sys.path == original_path


def test_kernel_imports_restore_other_models_on_success_and_failure(tmp_path, monkeypatch):
    other_config = SimpleNamespace(marker="other-model")
    kernel_dir = tmp_path / "models" / "qwen3_8_27b_w8a8"
    kernel_dir.mkdir(parents=True)
    package = "models.qwen3_8_27b_w8a8"
    monkeypatch.setitem(sys.modules, f"{package}.config", other_config)
    (kernel_dir / "config.py").write_text("marker = 'qwen'\n")
    (kernel_dir / "cleanup_test_entry.py").write_text(f"from {package} import config\nmarker = config.marker\n")
    original_path = list(sys.path)
    for fail in (False, True):
        try:
            with executor_module._qwen38_import_context(kernel_dir) as load:
                entry = load("cleanup_test_entry")
                assert entry.marker == "qwen"
                if fail:
                    raise RuntimeError("compile failed")
        except RuntimeError as exc:
            assert str(exc) == "compile failed"
        assert sys.modules[f"{package}.config"] is other_config
        assert f"{package}.cleanup_test_entry" not in sys.modules
        assert sys.path == original_path


def test_hybrid_config_and_weights_follow_selected_checkout(tmp_path, monkeypatch):
    package = "models.qwen3_8_27b_w8a8"
    other_models = SimpleNamespace()
    other_config = SimpleNamespace(marker="other")
    monkeypatch.setitem(sys.modules, "models", other_models)
    monkeypatch.setitem(sys.modules, f"{package}.config", other_config)
    original_path = sys.path.copy()
    model = SimpleNamespace(extra={"family": "qwen3_5_0_8b", "model_dir": str(tmp_path)})
    layouts = []
    for marker, page_size in (("first", 128), ("second", 256)):
        root = tmp_path / marker
        directory = root / "models" / "qwen3_8_27b_w8a8"
        directory.mkdir(parents=True)
        (directory / "serving_contract.py").touch()
        (directory / "config.py").write_text(
            "from types import SimpleNamespace\n"
            f"KV_PAGE_SIZE = {page_size}\nMAX_DECODE_BATCH = 128\n"
            f"QWEN3_5_0_8B = SimpleNamespace(name={marker!r})\n"
            f"QWEN3_8_27B = SimpleNamespace(name={marker!r} + '-27B')\n"
        )
        (directory / "hf_weights.py").write_text(
            "import sys\nsys.path.insert(0, 'temporary-entry')\n"
            "TEXT_TENSORS = {}\n"
            "def load_checkpoint(path, cfg):\n"
            f"    from {package}.config import QWEN3_5_0_8B\n"
            "    assert cfg is QWEN3_5_0_8B\n"
            "    return QWEN3_5_0_8B.name\n"
            "def pack_layers(tensors, cfg): return tensors\n"
            "def stack_weights(layers, cfg): return layers\n"
        )
        monkeypatch.setenv("PYPTO_LIB_ROOT", str(root))
        cfg = kernel_api.model_config("qwen3_5_0_8b")
        assert cfg.name == marker
        assert cfg is kernel_api.QWEN3_5_0_8B
        assert kernel_api.QWEN3_8_27B.name == marker + "-27B"
        layout = Qwen38Layout(4096, 2, 2048, 64)
        assert layout.config.name == marker + "-27B"
        layouts.append(layout)
        weights, _ = executor_module.Qwen38PyptoExecutor._stage_weights(model, cfg)
        assert weights == marker
        assert sys.modules["models"] is other_models
        assert sys.modules[f"{package}.config"] is other_config
        assert f"{package}.hf_weights" not in sys.modules
        assert sys.path == original_path
    assert [layout.max_blocks_per_seq for layout in layouts] == [32, 16]


def test_failed_kernel_import_restores_path_and_package(tmp_path, monkeypatch):
    directory = tmp_path / "models" / "qwen3_8_27b_w8a8"
    directory.mkdir(parents=True)
    (directory / "serving_contract.py").touch()
    (directory / "helper.py").touch()
    (directory / "contract.py").write_text(
        "import sys\nsys.path.insert(0, 'temporary-entry')\n"
        "from . import helper\nraise RuntimeError('failed to import contract')\n"
    )
    monkeypatch.setenv("PYPTO_LIB_ROOT", str(tmp_path))
    original_path = sys.path.copy()

    def model_modules():
        return {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")}

    previous = model_modules()
    with pytest.raises(RuntimeError, match="failed to import contract"):
        kernel_api.load_module("contract")
    assert sys.path == original_path
    assert model_modules() == previous


def test_hybrid_config_routes_away_from_qwen14b(qwen38_config):
    assert detect_model_family(qwen38_config()) == "qwen3_8_27b"
    assert detect_model_family({"model_type": "qwen3", "hidden_size": 5120}) == "qwen"
    assert detect_model_family({"model_type": "deepseek_v4"}) == "deepseek_v4"


@pytest.mark.parametrize("config", [
    {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 24},
    {"model_type": "QWEN3_5", "text_config": {"hidden_size": 1024, "num_hidden_layers": 24}},
    {"text_config": {"model_type": "Qwen3_5_Text", "hidden_size": 1024, "num_hidden_layers": 24}},
    {"model_type": "wrapper",
     "text_config": {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 24}},
    {"architectures": ["Qwen3_5ForConditionalGeneration"],
     "text_config": {"hidden_size": 1024, "num_hidden_layers": 24}},
    {"architectures": ["Qwen3.5ForCausalLM"], "hidden_size": 1024, "num_hidden_layers": 24},
])
def test_qwen35_detects_flat_and_multimodal_checkpoints(config):
    assert detect_model_family(config) == "qwen3_5_0_8b"


@pytest.mark.parametrize("config", [
    {"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 24},
    {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 32},
    {"model_type": "qwen3_5_text", "hidden_size": 2048, "num_hidden_layers": 24},
])
def test_qwen35_requires_matching_name_and_dimensions(config):
    assert detect_model_family(config) == "qwen"


def test_loader_claims_quantized_index_and_keeps_weights_lazy(tmp_path, monkeypatch, qwen38_config):
    config = qwen38_config()
    config["text_config"]["rope_parameters"] = {"rope_type": "default", "rope_theta": 1_000_000.0}
    (tmp_path / "config.json").write_text(json.dumps(config))
    names = {rule.source for rule in QWEN38_GLOBAL_RULES}
    for layer in range(64):
        names.update(qwen38_layer_weight_names(layer))
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "weights.safetensors" for name in names}})
    )
    tokenizer = SimpleNamespace(bos_token_id=None, eos_token_id=None, pad_token_id=None)
    monkeypatch.setattr(model_loader, "load_tokenizer", lambda *_args, **_kwargs: tokenizer)
    loaded = model_loader.ModelLoader().load("qwen38", str(tmp_path))
    assert loaded.config.head_dim == 256
    assert loaded.config.num_hidden_layers == 64
    assert loaded.config.rope_theta == 1_000_000.0
    assert loaded.runtime_model.extra["family"] == "qwen3_8_27b"
    assert loaded.runtime_model.embed_tokens.numel() == 0
    assert len(loaded.layer_specs) == 64

    config["text_config"]["linear_num_value_heads"] = 32
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        model_loader.ModelLoader().load("qwen38", str(tmp_path))


@pytest.mark.parametrize(("name", "value", "message"), [
    ("rms_norm_eps", 1e-5, "rms_norm_eps"),
    ("partial_rotary_factor", 0.5, "partial_rotary_factor"),
    ("attention_bias", True, "attention_bias"),
    ("hidden_act", "gelu", "hidden_act"),
    ("layer_types", ["full_attention"] * 64, "layer_types"),
    ("rope_parameters", {"rope_type": "linear"}, "default text RoPE"),
    ("rope_parameters", {"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
    ("rope_parameters", {"rope_theta": 0}, "rope_theta"),
])
def test_loader_rejects_options_not_implemented_by_fixed_kernels(tmp_path, name, value, message,
                                                                 qwen38_config):
    config = qwen38_config()
    config["text_config"][name] = value
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text('{"weight_map":{}}')
    with pytest.raises(ValueError, match=message):
        model_loader.ModelLoader().load("qwen38", str(tmp_path))


@pytest.mark.parametrize("family", ["qwen3_5_0_8b", "qwen3_8_27b"])
def test_runner_errors_name_the_configured_model(family):
    config = kernel_api.model_config(family)
    name = re.escape(config.name)
    with pytest.raises(ValueError, match=rf"^{name} max_batch_size"):
        Qwen38Layout(4096, 0, 2048, 64, config=config)

    runner = object.__new__(Qwen38ModelRunner)
    runner.model_id = "test"
    runner._layout = Qwen38Layout(4096, 2, 2048, 64, config=config)
    runner._cache = None
    with pytest.raises(ValueError, match=rf"^{name} compiled pool"):
        runner.init_kv_cache("test", config, SimpleNamespace(total_kv_pages=1))
    with pytest.raises(RuntimeError, match=rf"^{name} hybrid cache"):
        runner._require_cache()
    with pytest.raises(ValueError, match=rf"^{name} text prefill"):
        runner._run_prefill_chunk(None, [], [], [], [])
    with pytest.raises(ValueError, match=rf"^{name} decode"):
        runner.run_decode(None, SimpleNamespace(request_ids=[]))


@pytest.mark.parametrize("override, expected", [
    (None, [2**28, 2**32, 2**32, 2**32]),
    (0, 0),
    ([0, 0, 0, 0], [0, 0, 0, 0]),
])
def test_init_kv_cache_passes_ring_heap_to_run_config(monkeypatch, override, expected):
    from pypto import runtime as pypto_runtime

    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = Qwen38Layout(4096, 2, 2048, 64)
    runner.model_id = "qwen38"
    runner._cache = None
    runner._compiled = SimpleNamespace(prefill_ring_heap=(2**28, 2**32, 2**32, 2**32))
    runtime = SimpleNamespace(total_kv_pages=None, ring_heap=override, ring_task_window=None, ring_dep_pool=None)
    run_config = Mock(side_effect=RuntimeError("stop before device setup"))
    monkeypatch.setattr(pypto_runtime, "RunConfig", run_config)

    with pytest.raises(RuntimeError, match="stop before device setup"):
        runner.init_kv_cache("qwen38", SimpleNamespace(num_hidden_layers=64), runtime)

    run_config.assert_called_once_with(ring_heap=expected, ring_task_window=None, ring_dep_pool=None)


def test_insufficient_device_memory_fails_before_weight_upload(monkeypatch):
    runner = object.__new__(Qwen38ModelRunner)
    runner.model_id = "qwen38"
    runner._cache = None
    runner._device_id = 7
    runner._layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                                  prefill_tokens=2048, num_kv_pages=64)
    runner._compiled = SimpleNamespace(prefill_ring_heap=(2**28, 2**32, 2**32, 2**32))
    runner._static_host = {"weights": torch.empty(30 * 2**30, dtype=torch.int8, device="meta")}

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("attempted a device allocation with insufficient memory")

    worker = SimpleNamespace(alloc_tensor=unexpected_allocation,
                             device_memory_info=lambda rank: (20 * 2**30, 32 * 2**30))
    closed = []
    monkeypatch.setattr(runner, "_shared_l3_worker", lambda: worker)
    monkeypatch.setattr(runner, "_upload_static", unexpected_allocation)
    monkeypatch.setattr(runner, "close", lambda: closed.append(True))
    runtime = SimpleNamespace(total_kv_pages=None, ring_heap=None, ring_task_window=None,
                              ring_dep_pool=None, npu_memory_utilization=0.9)
    with pytest.raises(RuntimeError, match=r"NPU 7: resident weights and tables need 30\.00 GiB"):
        runner.init_kv_cache("qwen38", SimpleNamespace(num_hidden_layers=64), runtime)
    assert closed == [True]


def test_cache_row_geometry_and_task_arg_order():
    layout = Qwen38Layout(max_seq_len=8192, max_batch_size=16,
                          prefill_tokens=2048, num_kv_pages=16 * 64)
    assert layout.capacity_slots == 16
    assert layout.state_row(1, 0) == 48
    assert layout.state_row(1, 4) == 51
    assert layout.attention_layer_base(7) == layout.kv_layer_stride
    assert layout.conv_pool_shape == ((16 + 1) * 48 + 16, 3, 10240)
    assert layout.recurrent_pool_shape == ((16 + 1) * 48 + 16, 48, 128, 128)
    assert layout.decode_scratch_kv_page(0) == 16 * 64
    assert layout.decode_scratch_state_row(0) == (16 + 1) * 48
    assert prefill_task_args(layout, lambda name: name).names == _PREFILL_ORDER
    assert decode_task_args(layout, lambda name: name).names == _DECODE_ORDER


def test_partial_rotary_tables_and_slots_follow_model_config():
    config = replace(kernel_api.QWEN3_8_27B, head_dim=8, partial_rotary_factor=0.5, vocab_size=16)
    layout = Qwen38Layout(4096, 2, 2048, 64, config=config)
    for build, rows in (
        (prefill_task_args, layout.prefill_tokens),
        (decode_task_args, layout.decode_batch_pad),
    ):
        task = build(layout, lambda name: name)
        task.allocate_host_shared(layout)
        assert task.tensors["rope_cos"].shape == (rows, 4)
        assert task.tensors["rope_sin"].shape == (rows, 4)

    # Four rotary dimensions give two frequencies, 1 and 1 / sqrt(theta), repeated twice.
    cos, sin = runner_module._rotary_tables(torch.tensor([2]), theta=16.0, rotary_dim=config.rotary_dim)
    angles = torch.tensor([[2.0, 0.5, 2.0, 0.5]])
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())


@pytest.fixture(params=[128, 256])
def kv_page_size(request, monkeypatch):
    monkeypatch.setattr(kernel_api.config, "KV_PAGE_SIZE", request.param)
    return request.param


def test_decode_tail_mask_covers_one_kv_page(kv_page_size):
    layout = Qwen38Layout(4096, 2, 2048, 64)
    mask = runner_module._static_tables(layout.page_size)["tail_mask"]
    assert mask.shape == (kv_page_size + 1, kv_page_size)
    assert torch.all(mask[-1] == 0)
    assert mask[-2, -1] < 0


@pytest.mark.parametrize("prefill_tokens,lengths,starts,bases", [
    (2048, [256, 512], [256, 0], [48, 0]),
    (4096, [256], [512], [48]),
    (2048, [2048], [256], [48]),
    (2048, [256, 1792], [0, 512], [48, 0]),
    (2048, [256] * 8, [256 * row for row in range(8)], [48 * row for row in reversed(range(8))]),
])
def test_prefill_descriptors_address_each_owner_and_layer(
    prefill_tokens, lengths, starts, bases, kv_page_size,
):
    rows = len(lengths)
    layout = Qwen38Layout(max_seq_len=32 * kv_page_size, max_batch_size=max(2, rows),
                          prefill_tokens=prefill_tokens, num_kv_pages=32 * max(2, rows))
    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = layout
    padding = layout.prefill_tokens - sum(lengths)
    kernel_rows = rows + int(padding > 0)
    assert kernel_rows <= layout.max_prefill_kernel_rows
    task = prefill_task_args(layout, lambda name: runner._active_values[name], kernel_rows)
    task.allocate_host_shared(layout)
    buffers = task.tensors
    runner._prefill_tasks = {kernel_rows: task}
    kernel = SimpleNamespace(param_names=("valid_rows", *_PREFILL_ORDER[:-1]))
    runner._compiled = SimpleNamespace(weights={}, prefill_by_rows={kernel_rows: kernel})
    runner._device = dict.fromkeys(_PREFILL_ORDER, "static")
    runner._device["zero_prefill_residual"] = "zero"
    runner._scratch = {"prefill_residual": "residual", "prefill_delta": "delta"}
    runner._cache = SimpleNamespace(conv_state="conv", final_state="final", k_pages="k", v_pages="v")
    resets = []
    runner._zero_state_range = lambda first, count: resets.append((first, count))

    def dispatch(callable_spec, *args):
        assert callable_spec is kernel and len(args) == len(_PREFILL_ORDER)
        assert args[0] == rows
        assert args[1] is buffers["input_ids"]
        buffers["logits"].fill_(float("nan"))
        for row in range(rows):
            buffers["logits"][row].fill_(row + 7)

    runner._run_l3 = dispatch
    spans = [torch.arange(length) + 10000 * row for row, length in enumerate(lengths)]
    pages = [list(reversed(range(32 * row, 32 * (row + 1)))) for row in range(rows)]
    logits = runner._run_prefill_chunk(SimpleNamespace(config=SimpleNamespace(rope_theta=1e7)),
                                       spans, starts, pages, bases)
    assert buffers["input_ids"].tolist() == torch.cat(spans).tolist() + [0] * padding
    end = 0
    for row, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        base = end
        end += length
        assert torch.all(buffers["row_base"][base:end] == base)
        assert torch.all(buffers["row_owner"][base:end] == row)
        assert buffers["row_ends"][row] == end
        assert buffers["logit_ids"][row] == end - 1
        assert buffers["page_bases"][row] == start // kv_page_size
        assert buffers["visible_pages"][row] == (start + length) // kv_page_size
        assert buffers["block_table"][row].tolist() == pages[row]
        positions = torch.arange(start, start + length, dtype=torch.float64)
        assert torch.allclose(buffers["rope_cos"][base:end, 0], positions.cos().float())
        assert torch.allclose(buffers["rope_sin"][base:end, 0], positions.sin().float())
    kernel_bases = list(bases)
    if padding:
        kernel_bases.append(layout.prefill_scratch_state_base)
        assert resets == [(layout.prefill_scratch_state_base, 48)]
        assert torch.all(buffers["row_base"][end:] == end)
        assert torch.all(buffers["row_owner"][end:] == rows)
        assert buffers["row_ends"][rows] == layout.prefill_tokens
        assert buffers["page_bases"][rows] == 0
        assert buffers["visible_pages"][rows] == padding // kv_page_size
        scratch_pages = list(range(layout.num_kv_pages, layout.num_kv_pages + padding // kv_page_size))
        assert buffers["block_table"][rows, :len(scratch_pages)].tolist() == scratch_pages
        assert scratch_pages[-1] < layout.kv_layer_stride // kv_page_size
        assert buffers["logit_ids"][rows] == layout.prefill_tokens - 1
    else:
        assert not resets
    assert buffers["state_rows"].tolist() == [base + layer for layer in range(48) for base in kernel_bases]
    assert runner._active_values["conv_state"] == "conv"
    assert runner._active_values["final_state"] == "final"
    assert runner._active_values["valid_rows"] == rows
    assert torch.isfinite(logits).all() and logits[:, 0].tolist() == list(range(7, 7 + rows))
    buffers["logits"].zero_()
    assert logits[0, 0] == 7  # The next launch cannot overwrite returned logits.


def test_resident_view_names_the_requested_byte_range():
    class Buffer:
        def tensor(self, shape, dtype, byte_offset):
            return (tuple(shape), dtype.name, byte_offset)

    device = SimpleNamespace(buffer=Buffer(), shape=(100, 4), dtype=torch.bfloat16)
    assert resident_view(device, 20, (10, 4)) == ((10, 4), "BFLOAT16", 40)
    try:
        resident_view(device, 390, (4, 4))
    except ValueError as exc:
        assert "exceeds" in str(exc)
    else:
        raise AssertionError("out-of-range resident view was accepted")


def test_full_weight_views_flatten_norms_and_keep_matrix_slabs():
    class Buffer:
        def tensor(self, shape, dtype, byte_offset):
            return (tuple(shape), dtype.name, byte_offset)

    norm = SimpleNamespace(buffer=Buffer(), shape=(64, 3), dtype=torch.bfloat16)
    matrix = object()
    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = Qwen38Layout(4096, 2, 2048, 64)
    runner._compiled = SimpleNamespace(weights={
        "norm_in_w": torch.empty((64, 3), dtype=torch.bfloat16),
        "w_qkv": torch.empty((48 * 2, 3), dtype=torch.int8),
    })
    runner._device = {"norm_in_w": norm, "w_qkv": matrix}
    assert runner._full_weight("norm_in_w") == ((192,), "BFLOAT16", 0)
    assert runner._full_weight("w_qkv") is matrix


def test_decode_weight_views_release_before_their_device_storage():
    runner = object.__new__(Qwen38ModelRunner)
    runner._decode_weight_views = {"norm_in_w": object()}
    runner._device = {"norm_in_w": object()}
    runner._cache = None
    runner._cache_pending_free = {}
    runner._scratch = {}
    runner._reset_l3_dispatch = lambda: None
    freed = []

    def free(tensor):
        assert not runner._decode_weight_views
        freed.append(tensor)

    runner._l3_worker = SimpleNamespace(free_tensor=free, close=lambda: None)
    runner.close()
    assert len(freed) == 1 and not runner._device
    runner.close()


@pytest.mark.parametrize("close_fails", [False, True])
def test_close_continues_after_tensor_free_failures(close_fails, caplog):
    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = Qwen38Layout(4096, 2, 2048, 64)
    runner._init_l3_dispatch(stacked=False)
    runner._cache = SimpleNamespace(k_pages="K", v_pages="V", conv_state="C", final_state="S")
    runner._cache_pending_free = {}
    runner._scratch = {"first": "scratch1", "second": "scratch2"}
    runner._device = {"first": "upload1", "second": "upload2"}
    runner._decode_weight_views = {}
    failures = {"K", "scratch1", "upload1"}
    calls = []

    def free(tensor):
        calls.append(tensor)
        if tensor in failures:
            failures.remove(tensor)
            raise RuntimeError(f"free failed for {tensor}")

    def close_worker():
        calls.append("close")
        if close_fails and calls.count("close") == 1:
            raise RuntimeError("worker close failed")

    worker = SimpleNamespace(free_tensor=free, close=close_worker)
    runner._l3_worker = worker
    first_pass = ["K", "V", "C", "S", "scratch1", "scratch2", "upload1", "upload2", "close"]
    if close_fails:
        with pytest.raises(RuntimeError, match="worker close failed"):
            runner.close()
        assert calls == first_pass
        assert runner._l3_worker is worker
        runner.close()
        assert calls == first_pass + ["K", "scratch1", "upload1", "close"]
    else:
        runner.close()
        assert calls == first_pass

    assert f"Failed to free {runner._layout.config.name} device tensor k_pages" in caplog.text
    assert runner._l3_worker is None
    assert runner._cache is None
    assert not runner._cache_pending_free and not runner._scratch and not runner._device
    calls.clear()
    runner.close()
    assert not calls


@pytest.mark.parametrize("emit_logits", [True, False])
@pytest.mark.parametrize("scratch", [True, False])
def test_decode_stack_addresses_all_owners_and_padding(emit_logits, scratch, kv_page_size):
    layout = Qwen38Layout(max_seq_len=16 * kv_page_size, max_batch_size=3,
                          prefill_tokens=2048, num_kv_pages=48)
    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = layout
    runner._cache = SimpleNamespace(k_pages="K", v_pages="V", conv_state="C", final_state="S")
    runner._device = {
        "embed_weight": "embed", "zero_decode_residual": "zero", "tail_mask": "mask",
        "final_norm_w": "norm", "lm_w": "lm",
    }
    runner._scratch = {"decode_delta_a": "da", "decode_delta_b": "db", "decode_residual_b": "rb"}
    names = QWEN38_COMMON_RULES + QWEN38_GDN_RULES + QWEN38_ATTENTION_RULES
    runner._compiled = SimpleNamespace(
        weights={rule.name: object() for rule in names},
        decode_embedding="embed", decode_fwd_by_rows={1: "decode1", 2: "decode2", 16: "decode"},
        final_head="head",
    )
    runner._decode_weight_views = {}
    source = lambda name: runner._active_values[name]
    runner._tasks = {
        "embed": embedding_task_args(layout, source),
        "decode": decode_task_args(layout, source),
        "head": final_head_task_args(layout, source),
    }
    for task in runner._tasks.values():
        task.allocate_host_shared(layout)
    viewed = []

    def weight(name):
        viewed.append(name)
        return (name, "full")

    runner._full_weight = weight
    calls = []

    def dispatch(kernel, *args):
        calls.append(kernel)
        if kernel.startswith("decode"):
            assert len(args) == len(_DECODE_ORDER)
            assert runner._active_values["group_start"] == 0
            assert runner._active_values["k_pages"] == "K"
            assert runner._active_values["v_pages"] == "V"
            assert runner._active_values["conv_state"] == "C"
            assert runner._active_values["final_state"] == "S"
        if kernel == "head":
            assert runner._active_values["residual"] == "rb"
            assert runner._active_values["delta"] == "db"
            runner._tasks["head"].tensors["logits"][:2].fill_(42)

    runner._run_l3 = dispatch
    model = SimpleNamespace(config=SimpleNamespace(rope_theta=10_000_000.0))
    logits = runner._run_decode_tokens(model, torch.tensor([11, 12]), [kv_page_size + 1, 1],
                                        [[7, 8], [9]], [1, 0], scratch=scratch,
                                        emit_logits=emit_logits)
    assert calls == ["embed", "decode2"] + (["head"] if emit_logits else [])
    buffers = runner._tasks["decode"].tensors
    states = buffers["state_rows"].view(48, layout.decode_batch_pad)
    for local in range(48):
        expected = [layout.decode_scratch_state_row(row) if scratch or row >= 2
                    else (48 + local if row == 0 else local) for row in range(layout.decode_batch_pad)]
        assert states[local].tolist() == expected
    tables = buffers["block_tables"].view(16, layout.decode_batch_pad, -1)
    for local, table in enumerate(tables):
        base = local * layout.kv_layer_stride // kv_page_size
        assert table[0, :2].tolist() == [base + 7, base + 8]
        assert table[1, 0] == base + 9
        assert table[2:, 0].tolist() == [base + layout.decode_scratch_kv_page(row)
                                      for row in range(2, layout.decode_batch_pad)]
        assert int(table.max()) < layout.kv_pool_shape[0] // kv_page_size
    if emit_logits:
        assert logits.shape == (2, 248320) and torch.all(logits == 42)
    else:
        assert logits is None
    expected_views = {name for name in _DECODE_ORDER if name in runner._compiled.weights}
    assert set(viewed) == expected_views and len(viewed) == len(expected_views)

    # A narrower next batch must overwrite every old descriptor, retaining only static weight views.
    runner._run_decode_tokens(model, torch.tensor([13]), [1], [[10]], [0], emit_logits=False)
    assert calls[-2:] == ["embed", "decode1"]
    assert len(viewed) == len(expected_views)
    assert buffers["seq_lens"].tolist() == [1] * layout.decode_batch_pad
    for local in range(48):
        assert int(states[local, 0]) == local
        assert states[local, 1:].tolist() == [layout.decode_scratch_state_row(row)
                                            for row in range(1, layout.decode_batch_pad)]
    for local, table in enumerate(tables):
        base = local * layout.kv_layer_stride // kv_page_size
        assert int(table[0, 0]) == base + 10
        assert torch.all(table[0, 1:] == base)
        assert int(table[1, 0]) == base + layout.decode_scratch_kv_page(1)

    runner._run_decode_tokens(model, torch.tensor([14, 15, 16]), [1, 1, 1],
                              [[11], [12], [13]], [0, 1, 2], emit_logits=False)
    assert calls[-2:] == ["embed", "decode"]


# Below: the same runner seen one level up, where a batch is turned into those launches.
def _recording_runner(layout):
    runner = object.__new__(Qwen38ModelRunner)
    runner._layout = layout
    calls = []
    runner._logit_requests = []
    runner._zero_state_range = lambda first, rows: calls.append(("zero", first, rows))

    def prefill(_model, spans, starts, pages, bases):
        calls.append(("prefill", [span.tolist() for span in spans], starts,
                      [row[0] for row in pages], bases))
        return torch.stack([span[-1:].float() for span in spans])

    def decode(_model, tokens, lengths, pages, states, *, emit_logits=True):
        calls.append(("decode", tokens.tolist(), lengths, [row[0] for row in pages], states))
        runner._logit_requests.append((list(states), emit_logits))
        return tokens.float().unsqueeze(1) if emit_logits else None

    runner._run_prefill_chunk = prefill
    runner._run_decode_tokens = decode
    return runner, calls


def _batch(lengths, starts=None, order=None):
    starts = starts or [0] * len(lengths)
    order = list(range(len(lengths))) if order is None else order
    spans = [torch.arange(10000 * row, 10000 * row + length) for row, length in enumerate(lengths)]
    offsets = [sum(lengths[:row]) for row in range(len(lengths))]
    return PrefillBatch(
        request_ids=[str(row) for row in order], token_ids=torch.cat(spans), input_embeddings=None,
        seq_lens=[starts[row] + lengths[row] for row in order],
        chunk_lens=[lengths[row] for row in order], chunk_starts=[starts[row] for row in order],
        chunk_offsets=[offsets[row] for row in order],
        block_ids_by_group=[{"attn_kv": list(range(32 * row, 32 * (row + 1))),
                             "gdn_state": [row]} for row in order],
    )


def test_prefill_uses_full_chunk_then_exact_token_tail():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=1,
                          prefill_tokens=2048, num_kv_pages=32)
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch([2050]))
    assert calls == [
        ("zero", 0, 48), ("prefill", [list(range(2048))], [0], [0], [0]),
        ("decode", [2048], [2049], [0], [0]), ("decode", [2049], [2050], [0], [0]),
    ]
    assert result.logits.tolist() == [[2049.0]]
    assert runner._logit_requests == [([0], False), ([0], True)]


@pytest.mark.parametrize("prefix", [0, 2048])
def test_prefill_uses_aligned_tail_before_single_token_remainder(prefix):
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=1,
                          prefill_tokens=2048, num_kv_pages=32)
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch([prefix + 1793]))
    expected = [("zero", 0, 48)]
    if prefix:
        expected.append(("prefill", [list(range(prefix))], [0], [0], [0]))
    last = prefix + 1792
    expected.append(("prefill", [list(range(prefix, last))], [prefix], [0], [0]))
    assert calls == [*expected, ("decode", [last], [last + 1], [0], [0])]
    assert result.logits.tolist() == [[float(last)]]


def test_prefill_packs_mixed_owners_and_routes_logits_in_request_order():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=3,
                          prefill_tokens=2048, num_kv_pages=96)
    runner, calls = _recording_runner(layout)
    batch = _batch([256, 1792, 2], starts=[0, 512, 5], order=[2, 1, 0])
    batch.kv_allocations = [SimpleNamespace(tokens_used=0) for _ in range(3)]
    result = runner.run_prefill(SimpleNamespace(), batch)
    assert calls == [
        ("zero", 0, 48),
        ("prefill", [list(range(10000, 11792)), list(range(256))], [512, 0], [32, 0], [48, 0]),
        ("decode", [20000], [6], [64], [2]),
        ("decode", [20001], [7], [64], [2]),
    ]
    assert result.logits.tolist() == [[20001.0], [11791.0], [255.0]]
    assert [allocation.tokens_used for allocation in batch.kv_allocations] == [7, 2304, 256]


def test_prefill_batches_unequal_tails_without_mixing_cache_owners():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64)
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch([2050, 2049]))
    assert calls[-2:] == [
        ("decode", [2048, 12048], [2049, 2049], [0, 32], [0, 1]),
        ("decode", [2049], [2050], [0], [0]),
    ]
    assert result.logits.tolist() == [[2049.0], [12048.0]]
    assert runner._logit_requests[-2:] == [([0, 1], True), ([0], True)]


def test_prefill_batches_all_active_rows_when_packed_prefill_is_disabled():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64, packed_prefill=False)
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch([2, 3], starts=[256, 255]))
    assert calls == [
        ("decode", [0, 10000], [257, 256], [0, 32], [0, 1]),
        ("decode", [1, 10001], [258, 257], [0, 32], [0, 1]),
        ("decode", [10002], [258], [32], [1]),
    ]
    assert result.logits.tolist() == [[1.0], [10002.0]]


def test_prefill_keeps_aligned_owner_while_other_reaches_boundary():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64)
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch([1536, 513], starts=[0, 255]))
    assert calls == [
        ("zero", 0, 48), ("decode", [10000], [256], [32], [1]),
        ("prefill", [list(range(1536)), list(range(10001, 10513))], [0, 256], [0, 32], [0, 48]),
    ]
    assert result.logits.tolist() == [[1535.0], [10512.0]]
    assert runner._logit_requests == [([1], False)]


@pytest.mark.parametrize("lengths,starts", [
    ([256, 1792], [256, 512]),
    ([768, 3840], [0, 0]),
    ([256] * 8, [0] * 8),
    ([17, 255, 257], [3, 0, 511]),
    ([2049, 2307, 1793], [255, 0, 256]),
])
def test_prefill_consumes_every_real_token_once_in_owner_order(lengths, starts):
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=len(lengths),
                          prefill_tokens=2048, num_kv_pages=32 * len(lengths))
    runner, calls = _recording_runner(layout)
    result = runner.run_prefill(SimpleNamespace(), _batch(lengths, starts))
    seen = [[] for _ in lengths]
    for kind, *args in calls:
        if kind == "zero":
            continue
        if kind == "prefill":
            spans, positions, pages, bases = args
            extent = sum(len(span) for span in spans)
            assert 0 < extent <= 2048
            for span, position, page, base in zip(spans, positions, pages, bases, strict=True):
                owner = base // 48
                assert page == 32 * owner
                assert position == starts[owner] + len(seen[owner])
                assert position % 256 == len(span) % 256 == 0
                seen[owner].extend(span)
        else:
            tokens, positions, pages, owners = args
            for token, position, page, owner in zip(tokens, positions, pages, owners, strict=True):
                assert page == 32 * owner
                assert position == starts[owner] + len(seen[owner]) + 1
                seen[owner].append(token)
    assert seen == [list(range(10000 * row, 10000 * row + length)) for row, length in enumerate(lengths)]
    assert result.logits[:, 0].tolist() == [float(span[-1]) for span in seen]


@pytest.mark.parametrize("conflict", ["state", "write", "prefix", "duplicate", "metadata"])
def test_prefill_rejects_ambiguous_cache_ownership_before_any_dispatch(conflict):
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64)
    runner, calls = _recording_runner(layout)
    batch = _batch([256, 1792], starts=[0, 512])
    if conflict == "state":
        batch.block_ids_by_group[1]["gdn_state"] = [0]
    elif conflict == "write":
        batch.block_ids_by_group[1]["attn_kv"][4] = 0
    elif conflict == "prefix":
        batch.block_ids_by_group[1]["attn_kv"][0] = 0
    elif conflict == "duplicate":
        batch.block_ids_by_group[1]["attn_kv"][1] = 32
    else:
        batch.chunk_offsets = [0]
    with pytest.raises(ValueError):
        runner.run_prefill(SimpleNamespace(), batch)
    assert calls == []


def test_prefill_rejects_sharing_the_last_writable_token_of_a_page(kv_page_size):
    layout = Qwen38Layout(max_seq_len=32 * kv_page_size, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64)
    runner, calls = _recording_runner(layout)
    batch = _batch([1, 1], starts=[kv_page_size - 1] * 2)
    for groups in batch.block_ids_by_group:
        groups["attn_kv"] = [0]
    with pytest.raises(ValueError, match="writes overlap"):
        runner.run_prefill(SimpleNamespace(), batch)
    assert calls == []


def test_prefill_allows_shared_read_only_attention_prefix():
    layout = Qwen38Layout(max_seq_len=4096, max_batch_size=2,
                          prefill_tokens=2048, num_kv_pages=64)
    runner, calls = _recording_runner(layout)
    batch = _batch([256, 1792], starts=[256, 256])
    batch.block_ids_by_group[1]["attn_kv"][:2] = [0, 1]
    result = runner.run_prefill(SimpleNamespace(), batch)
    assert len(calls) == 1 and calls[0][0] == "prefill"
    assert result.logits.tolist() == [[255.0], [11791.0]]


@pytest.mark.parametrize("first,rows", [(-1, 48), (0, 0), (0, 96), (120, 48)])
def test_state_reset_rejects_out_of_bounds_copy_before_worker_dispatch(first, rows):
    runner = object.__new__(Qwen38ModelRunner)
    runner._cache = SimpleNamespace(conv_state=SimpleNamespace(shape=(160, 3, 10240)),
                                    final_state=SimpleNamespace(shape=(160, 48, 128, 128)))
    runner._zero_conv_rows = SimpleNamespace(shape=(48, 3, 10240))
    runner._zero_state_rows = SimpleNamespace(shape=(48, 48, 128, 128))
    runner._shared_l3_worker = lambda: pytest.fail("invalid reset reached the worker")
    with pytest.raises(ValueError, match="State reset exceeds"):
        runner._zero_state_range(first, rows)


class _DirtyKvWorker:
    """Hand back a recycled page so an unwritten allocation shows up as NaN."""

    def __init__(self):
        self.storage = None

    def alloc_tensor(self, shape, dtype, init=None):
        self.storage = torch.full(shape, float("nan"), dtype=dtype)
        if init is not None:
            assert init.shape == self.storage.shape
            assert init.dtype == dtype
            self.storage.copy_(init)
        return self.storage


@pytest.mark.parametrize("rows", [3, 128])
def test_kv_cache_allocation_clears_recycled_nan_pages(rows):
    shape = (rows, kernel_api.QWEN3_8_27B.attention_kv_width)
    runner = object.__new__(Qwen38ModelRunner)
    worker = _DirtyKvWorker()
    runner._shared_l3_worker = lambda: worker

    tensor = runner._alloc_kv_cache_tensor(shape, torch.bfloat16)

    assert tensor is worker.storage
    assert torch.isfinite(tensor).all()
    assert torch.count_nonzero(tensor) == 0


def test_gdn_staging_dequantizes_int8_and_preserves_bf16(qwen38_tiny_tensor):
    weights = {name: qwen38_tiny_tensor(name, layer)
               for layer in range(64) for name in qwen38_layer_weight_names(layer)}
    # Layer 0 has BF16 projections without scales. Layer 1 needs a scale per output channel.
    bf16 = f"{qwen38_layer_prefix(0)}.linear_attn"
    int8 = f"{qwen38_layer_prefix(1)}.linear_attn"
    weights.update({
        f"{bf16}.in_proj_a.weight": torch.tensor([[1.5, -2]], dtype=torch.bfloat16),
        f"{bf16}.in_proj_b.weight": torch.tensor([[-1, 0.25]], dtype=torch.bfloat16),
        f"{bf16}.out_proj.weight": torch.tensor([[3, 0.5], [-0.5, 4]], dtype=torch.bfloat16),
        f"{int8}.in_proj_a.weight": torch.tensor([[2, -3]], dtype=torch.int8),
        f"{int8}.in_proj_a.weight_scale": torch.tensor([[0.5]]),
        f"{int8}.in_proj_b.weight": torch.tensor([[-4, 6]], dtype=torch.int8),
        f"{int8}.in_proj_b.weight_scale": torch.tensor([[0.25]]),
        f"{int8}.out_proj.weight": torch.tensor([[3, -2], [-6, 5]], dtype=torch.int8),
        f"{int8}.out_proj.weight_scale": torch.tensor([[2.0], [0.5]]),
    })
    store = SimpleNamespace(load_many=lambda names: {name: weights[name] for name in names})
    slabs = stage_qwen38_weights(store)

    expected_ab = torch.tensor([[1.5, -2], [-1, 0.25], [1, -1.5], [-1, 1.5]], dtype=torch.bfloat16)
    expected_out = torch.tensor([[3, 0.5], [-0.5, 4], [6, -4], [-3, 2.5]], dtype=torch.bfloat16)
    torch.testing.assert_close(slabs["w_ab"][:4], expected_ab, rtol=0, atol=0)
    torch.testing.assert_close(slabs["w_out"][:4], expected_out, rtol=0, atol=0)


@pytest.mark.parametrize("projection", ["in_proj_a", "in_proj_b", "out_proj"])
@pytest.mark.parametrize("shape", [(2,), (1, 2), (1, 1)])
def test_gdn_int8_projection_rejects_invalid_scale_shape(qwen38_tiny_tensor, projection, shape):
    raw = {name: qwen38_tiny_tensor(name, 0) for name in qwen38_layer_weight_names(0)}
    name = f"{qwen38_layer_prefix(0)}.linear_attn.{projection}.weight"
    raw[name] = torch.ones((2, 2), dtype=torch.int8)
    raw[name + "_scale"] = torch.ones(shape)
    with pytest.raises(ValueError, match=rf"{projection}\.weight_scale expected shape"):
        pack_qwen38_layer(0, raw)


@pytest.mark.parametrize("workers", [1, 4])
def test_type_local_stacks_and_decode_projection_fusion(workers, qwen38_tiny_tensor):
    class TinyStore:
        def load_many(self, names):
            return {name: qwen38_tiny_tensor(name, int(name.split("layers.")[1].split(".")[0]))
                    for name in names}

    store = TinyStore()
    attention = store.load_many(qwen38_layer_weight_names(3))
    packed = pack_qwen38_layer(3, attention)
    assert packed["decode_w_qkv"].shape == (6, 2)
    assert packed["decode_w_qkv_scale"].shape == (1, 6)
    assert torch.equal(packed["decode_w_qkv"][:2], packed["w_q"])
    for index, projection in enumerate(("q", "k", "v")):
        source = f"{qwen38_layer_prefix(3)}.self_attn.{projection}_proj"
        rows = slice(2 * index, 2 * index + 2)
        assert torch.equal(packed["decode_w_qkv"][rows], attention[f"{source}.weight"]), source
        assert torch.equal(packed["decode_w_qkv_scale"][:, rows], attention[f"{source}.weight_scale"].T), source

    slabs = stage_qwen38_weights(store, workers=workers)
    assert slabs["w_qkv"].shape == (48 * 2, 2)
    assert slabs["w_q"].shape == (16 * 2, 2)
    assert slabs["w_gate"].shape == (64 * 2, 2)
    assert slabs["conv_w"].shape == (48 * 3, 2)
    assert slabs["w_ab"].shape == (48 * 2, 2)
    linear_attention = store.load_many(qwen38_layer_weight_names(0))
    for index, projection in enumerate(("a", "b")):
        source = f"{qwen38_layer_prefix(0)}.linear_attn.in_proj_{projection}.weight"
        assert torch.equal(slabs["w_ab"][index:index + 1], linear_attention[source]), source
    assert slabs["w_qkv"][0, 0].item() == 1
    assert slabs["w_qkv"][-1, 0].item() == 63
    assert slabs["w_q"][0, 0].item() == 4
    assert slabs["w_q"][-1, 0].item() == 64
    assert slabs["w_gate"][-1, 0].item() == 64
    for rule in QWEN38_COMMON_RULES:
        by_layer = slabs[rule.name].reshape(64, -1)
        expected = torch.arange(1, 65, dtype=by_layer.dtype)[:, None].expand_as(by_layer)
        assert torch.equal(by_layer, expected), rule.name


def test_hybrid_models_keep_independent_layouts(tmp_path, monkeypatch, qwen38_config):
    from pypto_serving.model.qwen3_8_27b.kernel_api import QWEN3_5_0_8B, load_module

    config = qwen38_config()
    config["text_config"].update(
        hidden_size=1024, intermediate_size=3584, num_hidden_layers=24,
        num_attention_heads=8, num_key_value_heads=2, linear_num_value_heads=16,
        tie_word_embeddings=True,
    )
    assert detect_model_family(config) == "qwen3_5_0_8b"
    (tmp_path / "config.json").write_text(json.dumps(config))
    loader = model_loader.ModelLoader()
    if QWEN3_5_0_8B is None:
        with pytest.raises(ValueError, match="Qwen3.5-0.8B requires pypto-lib"):
            loader.load("small", str(tmp_path))
        return

    text_weight_specs = load_module("contract").text_weight_specs
    with pytest.raises(FileNotFoundError, match="model.safetensors.index.json"):
        loader.load("small", str(tmp_path))

    names = {spec.name for spec in text_weight_specs(QWEN3_5_0_8B)
             if not spec.is_zero_offset and spec.role != "weight_scale" and spec.name != "lm_head.weight"}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, "weights.safetensors")})
    )
    tokenizer = SimpleNamespace(bos_token_id=None, eos_token_id=None, pad_token_id=None)
    monkeypatch.setattr(model_loader, "load_tokenizer", lambda *_args, **_kwargs: tokenizer)
    loaded = loader.load("small", str(tmp_path))
    assert loaded.config.hidden_size == 1024
    assert loaded.runtime_model.extra["family"] == "qwen3_5_0_8b"
    from safetensors.torch import save_file

    (tmp_path / "model.safetensors.index.json").unlink()
    save_file({name: torch.empty(0) for name in names}, tmp_path / "model.safetensors")
    single = loader.load("small", str(tmp_path))
    assert single.runtime_model.extra["weight_map"] == dict.fromkeys(names, "model.safetensors")
    save_file({"adapter.weight": torch.empty(0)}, tmp_path / "adapter.safetensors")
    with_adapter = loader.load("small", str(tmp_path))
    assert with_adapter.runtime_model.extra["weight_map"] == single.runtime_model.extra["weight_map"]
    assert loaded.runtime_model.embed_tokens.numel() == 0
    assert detect_model_family(qwen38_config()) == "qwen3_8_27b"

    large = Qwen38Layout(4096, 2, 2048, 64)
    small = Qwen38Layout(4096, 2, 2048, 64, config=QWEN3_5_0_8B)
    kv, state = build_qwen38_cache_group_specs(4096, small.config)
    assert len(kv.layer_indices) == 6
    assert len(state.layer_indices) == 18
    assert kv.spec.page_size_bytes == 6 * 2 * 128 * 512 * 2
    assert state.spec.page_size_bytes == 18 * (3 * 6144 * 2 + 16 * 128 * 128 * 4)
    assert small.state_row(1, 0) == 18
    assert small.kv_pool_shape == (6 * small.kv_layer_stride, 512)
    assert small.conv_pool_shape[1:] == (3, 6144)
    assert small.recurrent_pool_shape[1:] == (16, 128, 128)
    assert large.state_row(1, 0) == 48
    assert large.kv_pool_shape == (16 * large.kv_layer_stride, 1024)
