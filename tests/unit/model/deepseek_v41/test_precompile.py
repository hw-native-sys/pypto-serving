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

from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

from pypto_serving.model.common.compiler.compiler import KernelCompiler
from pypto_serving.model.common.executor.utils import build_pypto_run_config
from pypto_serving.model.deepseek_v41 import precompile as v41_precompile


def test_kernel_compiler_canonicalizes_non_contiguous_device_ids_and_rebinds(monkeypatch):
    compiled_prog = MagicMock(spec=DistributedCompiledProgram)
    compiled_prog.output_dir = Path("/tmp/fake-artifact")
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


def test_precompile_v41_programs_k5_uses_canonical_devices(monkeypatch):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False):
            self.run_config = run_config
            self.canonicalize_devices = canonicalize_devices

        def compile(self, name, entry, **kwargs):
            calls.append((name, self.run_config.distributed_config.device_ids, self.run_config.distributed_config.runtime))
            return SimpleNamespace(name=name)

    seen_lm_head_tps = []
    monkeypatch.setattr(v41_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(
        v41_precompile,
        "load_segment_modules",
        lambda root, topo: seen_lm_head_tps.append(("decode", topo.lm_head_tp)),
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
        platform="a5", dp=4, max_num_batched_tokens=1024, num_speculative_tokens=5,
        chip_runtime="host_build_graph", lib_root="/tmp/fake-lib",
    )

    assert set(compiled) == {"decode", "prefill", "generation_head"}
    assert seen_lm_head_tps == [("decode", 4), ("prefill", 4)]
    assert calls == [
        ("v41_generation_head", [0, 1, 2, 3], "host_build_graph"),
        ("v41_dspark_decode_propose_first", [0, 1, 2, 3], "host_build_graph"),
        ("v41_prefill_fwd_dspark", [0, 1, 2, 3], "host_build_graph"),
    ]


def test_precompile_v41_skips_heavy_graphs_when_extern_uncacheable(monkeypatch):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False):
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
        lib_root="/tmp/fake-lib", skip_if_uncacheable=True,
    )

    assert set(compiled) == {"generation_head"}
    assert calls == ["v41_generation_head"]
