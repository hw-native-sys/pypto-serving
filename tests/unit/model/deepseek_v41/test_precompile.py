# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for CPU-only DeepSeek V4.1 precompilation and canonical-device cache reuse."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.deepseek_v41 import precompile as v41_precompile


def test_kernel_compiler_canonicalizes_non_contiguous_device_ids_and_rebinds(monkeypatch):
    sentinel_runtime = object()
    compiled_prog = MagicMock(spec=DistributedCompiledProgram)
    compiled_prog.output_dir = Path("/tmp/fake-artifact")
    compiled_prog._artifact_runtime = sentinel_runtime
    rebound_prog = MagicMock(spec=DistributedCompiledProgram)

    seen_compile_configs = []
    rebind_calls = []

    class _FakeJit:
        def compile(self, *, config, **kwargs):
            seen_compile_configs.append(config)
            return compiled_prog

    def _fake_from_dir(output_dir, *, distributed_config):
        rebind_calls.append((output_dir, distributed_config))
        return rebound_prog

    monkeypatch.setattr(DistributedCompiledProgram, "from_dir", staticmethod(_fake_from_dir))

    run_config = build_pypto_run_config(platform="a5", device_ids=[2, 4, 5, 7])
    result = KernelCompiler(run_config=run_config, canonicalize_devices=True).compile("v41_prefill", _FakeJit())

    assert len(seen_compile_configs) == 1
    assert seen_compile_configs[0].device_id == 0
    assert seen_compile_configs[0].distributed_config.device_ids == [0, 1, 2, 3]
    assert len(rebind_calls) == 1
    assert rebind_calls[0][0] == Path("/tmp/fake-artifact")
    assert rebind_calls[0][1].device_ids == [2, 4, 5, 7]
    assert result.compiled is rebound_prog
    assert vars(rebound_prog).get("_artifact_runtime") is sentinel_runtime


@pytest.fixture
def v41_lib(tmp_path, monkeypatch):
    monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
    monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
    model = tmp_path / "models/deepseek_v4_1_flash"
    model.mkdir(parents=True)
    (model / "config.py").write_text(
        "BLOCK_SIZE = 128\nC2A_STORAGE_ROWS = 64\nC1A_STORAGE_ROWS = 128\n"
        "COMPRESSED_POOL_UNIT_ROWS = 64\nDECODE_BATCH = 16\nDECODE_SEQ = 4\n"
        "DSPARK_SPEC_TOKENS = DECODE_SEQ - 1\nDSPARK_SUPPORTED_K = (1, 2, 3, 4, 5, 6, 7)\n"
    )
    return tmp_path


@pytest.mark.parametrize("k", [1, 2, 4, 5, 6, 7])
@pytest.mark.parametrize("declaration", ["", "DSPARK_SUPPORTED_K = (True, 3)"])
def test_precompile_rejects_unsupported_width_before_loading_lib(v41_lib, declaration, k):
    config = v41_lib / "models/deepseek_v4_1_flash/config.py"
    config.write_text(config.read_text().replace("DSPARK_SUPPORTED_K = (1, 2, 3, 4, 5, 6, 7)", declaration))
    with pytest.raises(v41_precompile.MissingCompositeInterface, match="DSPARK_SUPPORTED_K"):
        v41_precompile.precompile_v41_programs(num_speculative_tokens=k, lib_root=v41_lib)
    # A failed probe must leave the legacy K=3 resolver usable.
    assert v41_precompile.selected_decode_topology(v41_lib, dp_size=4).local_capacity == 64


@pytest.mark.parametrize("k", range(1, 8))
def test_precompile_v41_programs_uses_canonical_devices(monkeypatch, v41_lib, k):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config
            self.canonicalize_devices = canonicalize_devices
            self.warmup = warmup

        def compile(self, name, entry, **kwargs):
            calls.append((
                name,
                self.run_config.distributed_config.device_ids,
                self.run_config.distributed_config.runtime,
                self.run_config.ring_heap,
                self.warmup,
            ))
            return SimpleNamespace(name=name)

    seen_lm_head_tps = []
    decode_rows = []
    monkeypatch.setattr(v41_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(
        v41_precompile,
        "load_segment_modules",
        lambda root, topo: decode_rows.append(topo.local_capacity) or seen_lm_head_tps.append(("decode", topo.lm_head_tp)),
    )
    monkeypatch.setattr(
        v41_precompile,
        "compile_decode_fwd_dspark",
        lambda compiler, root, topo: ({"decode": compiler.compile("v41_dspark_decode_propose_first", object())}, {}),
    )
    monkeypatch.setattr(
        v41_precompile,
        "compile_prefill_fwd",
        lambda compiler, root, topo, *, dspark: (
            seen_lm_head_tps.append(("prefill", topo.lm_head_tp))
            or compiler.compile("v41_prefill_fwd_dspark", object()),
            (),
        ),
    )
    monkeypatch.setattr(
        v41_precompile.importlib,
        "import_module",
        lambda name: SimpleNamespace(l3_generation_head=object()),
    )

    compiled = v41_precompile.precompile_v41_programs(
        platform="a5", dp=4, max_num_batched_tokens=1024, num_speculative_tokens=k,
        chip_runtime="host_build_graph", lib_root=v41_lib,
    )

    assert set(compiled) == {"decode", "prefill", "generation_head"}
    assert decode_rows == [16 * (k + 1)]
    assert seen_lm_head_tps == [("decode", 4), ("prefill", 4)]
    assert calls == [
        ("v41_generation_head", [0, 1, 2, 3], "host_build_graph", [4 << 30, 0, 0, 0], True),
        ("v41_dspark_decode_propose_first", [0, 1, 2, 3], "host_build_graph", [4 << 30, 0, 0, 0], True),
        ("v41_prefill_fwd_dspark", [0, 1, 2, 3], "host_build_graph", [4 << 30, 0, 0, 0], True),
    ]


def test_precompile_v41_skips_heavy_graphs_when_extern_uncacheable(monkeypatch, v41_lib):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config

        def compile(self, name, entry, **kwargs):
            calls.append(name)
            return SimpleNamespace(name=name)

    monkeypatch.setattr(v41_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(v41_precompile, "load_segment_modules", lambda root, topo: None)
    monkeypatch.setattr(
        v41_precompile.importlib,
        "import_module",
        lambda name: SimpleNamespace(l3_generation_head=object()),
    )
    monkeypatch.setattr(v41_precompile, "_cache_bypass_reason", lambda: None)
    monkeypatch.setattr(v41_precompile, "_probe_v41_extern_cacheable", lambda: "symlink in extern")

    compiled = v41_precompile.precompile_v41_programs(
        platform="a5", dp=4, max_num_batched_tokens=1024, num_speculative_tokens=5,
        lib_root=v41_lib, skip_if_uncacheable=True,
    )

    assert set(compiled) == {"generation_head"}
    assert calls == ["v41_generation_head"]


def test_precompile_v41_requires_decode_fwd_generation_head(monkeypatch, v41_lib):
    from pypto_serving.model.deepseek_v41.npu_runner import MissingCompositeInterface

    imported = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config

    def _fake_import(name):
        imported.append(name)
        return SimpleNamespace()

    monkeypatch.setattr(v41_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(v41_precompile, "load_segment_modules", lambda root, topo: None)
    monkeypatch.setattr(v41_precompile.importlib, "import_module", _fake_import)

    with pytest.raises(MissingCompositeInterface, match="l3_generation_head"):
        v41_precompile.precompile_v41_programs(
            platform="a5", dp=4, max_num_batched_tokens=4096, num_speculative_tokens=3,
            lib_root=v41_lib,
        )

    assert imported == ["models.deepseek_v4_1_flash.decode_fwd"]


def test_compile_prefill_fwd_decouples_moe_tokens_and_restores_decode_state(monkeypatch):
    from contextlib import nullcontext
    import sys

    from pypto_serving.model.deepseek_v41 import npu_runner
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    fake_config = SimpleNamespace(MOE_TOKENS=64)

    def _set_moe_tokens(value):
        fake_config.MOE_TOKENS = value

    fake_config.set_moe_tokens = _set_moe_tokens
    original_mega_moe = SimpleNamespace(MOE_TOKENS=64)
    original_drafter = SimpleNamespace(MOE_TOKENS=64)
    seen = {}

    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "mega_moe", original_mega_moe)
    monkeypatch.setitem(sys.modules, "dspark_drafter", original_drafter)
    monkeypatch.setattr(npu_runner, "load_segment_modules", lambda root, topo: None)
    monkeypatch.setattr(npu_runner, "_engram_projection_codegen", nullcontext)

    def _fake_import(name):
        assert name == "models.deepseek_v4_1_flash.prefill_fwd"
        assert "mega_moe" not in sys.modules
        assert "dspark_drafter" not in sys.modules
        assert "--moe-tokens" not in sys.argv
        cap = int(sys.argv[sys.argv.index("--capacity") + 1])
        moe_tokens = cap
        fake_config.set_moe_tokens(moe_tokens)
        sys.modules["mega_moe"] = SimpleNamespace(MOE_TOKENS=moe_tokens)
        sys.modules["dspark_drafter"] = SimpleNamespace(MOE_TOKENS=moe_tokens)
        sys.modules["prefill_moe"] = SimpleNamespace(MOE_TOKENS=moe_tokens)
        entry = SimpleNamespace(param_names=("x", "y"))
        return SimpleNamespace(
            CAPACITY=cap,
            RANKS=8,
            MOE_TOKENS=moe_tokens,
            l3_prefill_fwd=entry,
            l3_prefill_fwd_dspark=entry,
        )

    monkeypatch.setattr(npu_runner.importlib, "import_module", _fake_import)

    class _FakeCompiler:
        def compile(self, name, entry):
            seen["name"] = name
            seen["config_moe_tokens"] = fake_config.MOE_TOKENS
            seen["mega_moe_tokens"] = sys.modules["mega_moe"].MOE_TOKENS
            return SimpleNamespace(name=name)

    topology = SegmentTopology.for_prefill(dp=8, max_tokens=4096, lm_head_tp=1)
    program, param_names = npu_runner.compile_prefill_fwd(
        _FakeCompiler(), Path("/tmp/fake-lib"), topology, dspark=True,
    )

    assert program.name == "v41_prefill_fwd_dspark"
    assert param_names == ("x", "y")
    assert seen == {
        "name": "v41_prefill_fwd_dspark",
        "config_moe_tokens": 4096,
        "mega_moe_tokens": 4096,
    }
    assert fake_config.MOE_TOKENS == 64
    assert sys.modules["mega_moe"] is original_mega_moe
    assert sys.modules["dspark_drafter"] is original_drafter
    assert "prefill_moe" not in sys.modules


def test_compile_prefill_fwd_restores_decode_state_on_error(monkeypatch):
    from contextlib import nullcontext
    import sys

    from pypto_serving.model.deepseek_v41 import npu_runner
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology

    topology = SegmentTopology.for_prefill(dp=4, max_tokens=4096, lm_head_tp=4)
    assert topology.local_capacity == 4096

    fake_config = SimpleNamespace(MOE_TOKENS=64)
    fake_config.set_moe_tokens = lambda value: setattr(fake_config, "MOE_TOKENS", value)
    original_mega_moe = SimpleNamespace(MOE_TOKENS=64)

    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "mega_moe", original_mega_moe)
    monkeypatch.setattr(npu_runner, "load_segment_modules", lambda root, topo: None)
    monkeypatch.setattr(npu_runner, "_engram_projection_codegen", nullcontext)

    def _fake_import(name):
        cap = int(sys.argv[sys.argv.index("--capacity") + 1])
        moe_tokens = cap
        fake_config.set_moe_tokens(moe_tokens)
        sys.modules["mega_moe"] = SimpleNamespace(MOE_TOKENS=moe_tokens)
        sys.modules["prefill_moe"] = SimpleNamespace(MOE_TOKENS=moe_tokens)
        entry = SimpleNamespace(param_names=("x",))
        return SimpleNamespace(
            CAPACITY=cap,
            RANKS=4,
            MOE_TOKENS=moe_tokens,
            l3_prefill_fwd=entry,
            l3_prefill_fwd_dspark=entry,
        )

    monkeypatch.setattr(npu_runner.importlib, "import_module", _fake_import)

    class _FailingCompiler:
        def compile(self, name, entry):
            raise RuntimeError("compile boom")

    with pytest.raises(RuntimeError, match="compile boom"):
        npu_runner.compile_prefill_fwd(_FailingCompiler(), Path("/tmp/fake-lib"), topology, dspark=True)

    assert fake_config.MOE_TOKENS == 64
    assert sys.modules["mega_moe"] is original_mega_moe
    assert "prefill_moe" not in sys.modules


def test_load_prepacked_bank_rejects_legacy_v2_sidecar(tmp_path):
    import torch
    from safetensors.torch import save_file

    from pypto_serving.model.deepseek_v41.weight_loader import (
        DecodeWeightLayout,
        load_prepacked_bank,
    )

    sidecar = tmp_path / "legacy-v2.safetensors"
    save_file(
        {"dummy": torch.zeros((1,), dtype=torch.uint8)},
        str(sidecar),
        metadata={"format": "pypto-deepseek-v41-decode-slot-major-v2"},
    )
    layout = DecodeWeightLayout(
        layers=1, kv_sources=1, index_sources=1, c2a_sources=1, world=4, native_moe=True,
    )
    assert load_prepacked_bank(tmp_path, layout, (), path=sidecar) is None


def test_allocate_rejects_bindings_for_another_width(monkeypatch, v41_lib):
    from pypto_serving.model.deepseek_v41 import npu_runner
    from pypto_serving.model.deepseek_v41.dspark_runtime import draft_profile, draft_width

    (v41_lib / "config.json").write_text("{}")
    monkeypatch.setattr(npu_runner, "_lib_root", lambda: v41_lib)
    monkeypatch.setattr(npu_runner, "plan_layers", lambda raw: ())
    monkeypatch.setattr(npu_runner, "build_cache_groups", lambda *args, **kwargs: ())

    bindings = npu_runner.make_production_bindings(v41_lib, 512, dp_size=4)
    runtime = SimpleNamespace(num_speculative_tokens=5, max_seq_len=512, kv_cache_groups=())
    with pytest.raises(ValueError, match="decode capacity"):
        bindings.allocate(None, range(4), runtime, None)
    assert draft_width() == 3

    # Direct runner users may leave the binding profile before allocation.
    with draft_profile(5):
        bindings = npu_runner.make_production_bindings(v41_lib, 512, dp_size=4)

    def check_worker_profile(platform):
        assert draft_width() == 5
        raise RuntimeError("stop before device setup")

    monkeypatch.setattr(npu_runner, "_check_runtime_binaries", check_worker_profile)
    plan = SimpleNamespace(weights=SimpleNamespace(model_dir=v41_lib), layers=())
    with pytest.raises(RuntimeError, match="stop before device setup"):
        bindings.allocate(plan, range(4), runtime, SimpleNamespace(platform="a5"))
    assert draft_width() == 3


def test_load_rejects_inconsistent_lib_capacity(monkeypatch, v41_lib):
    import sys

    from pypto_serving.model.deepseek_v41 import npu_runner

    config = SimpleNamespace(
        __file__=v41_lib / "models/deepseek_v4_1_flash/config.py",
        DECODE_BATCH=16, DECODE_SEQ=4, DSPARK_SPEC_TOKENS=3, DECODE_MAX_TOKENS=96,
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "config", config)
    monkeypatch.setitem(sys.modules, "models.deepseek_v4_1_flash.config", config)
    topology = npu_runner.SegmentTopology.for_decode(dp=4)
    with pytest.raises(npu_runner.MissingCompositeInterface, match="DECODE_MAX_TOKENS"):
        npu_runner.load_segment_modules(v41_lib, topology)
