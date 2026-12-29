# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for CPU-only DeepSeek V4 DSpark precompilation and cache reuse."""

import sys
from types import SimpleNamespace

import pytest

from pypto_serving.model.deepseek_dspark import npu_executor as dspark_executor
from pypto_serving.model.deepseek_dspark import precompile as dspark_precompile


@pytest.mark.parametrize("limits", [(0, 256), (256, 0), (256, 4096)])
def test_kernel_loads_freeze_their_own_runtime_config(tmp_path, monkeypatch, limits):
    kernels = tmp_path / "models" / "deepseek_v4_flash_dspark"
    kernels.mkdir(parents=True)
    layout = dspark_executor.DSparkCacheLayout.for_ranks(8, tp_size=4, lm_head_tp_size=4)
    (kernels / "config.py").write_text("HBG_PROGRAM_CONTEXT_LIMIT = 0\n")
    (kernels / "moe_common.py").write_text("from config import HBG_PROGRAM_CONTEXT_LIMIT as limit\n")
    for phase in ("decode", "prefill"):
        (kernels / f"{phase}_moe.py").write_text("from moe_common import limit\ndef moe(): return limit\n")
        (kernels / f"{phase}_fwd.py").write_text(
            f"from {phase}_moe import moe\n"
            "from config import MOE_TOKENS\n"
            f"MAX_LOGIT_ROWS = {layout.max_logit_rows}\nLM_HEAD_TP_SIZE = {layout.lm_head_tp_size}\n"
        )
    for name in ("utils", "prefill_state", "prefill_bootstrap", "prefill_bootstrap_metadata", "eplb"):
        (kernels / f"{name}.py").touch()
    for name in ("moe_common", "decode_moe", "prefill_moe"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    loaded = [
        dspark_executor.load_dspark_kernel_modules(kernels, layout, hbg_program_context_limit=limit)
        for limit in limits
    ]
    for modules, limit in zip(loaded, limits, strict=True):
        assert modules["decode_fwd"].moe() == modules["prefill_fwd"].moe() == limit
    assert not {"moe_common", "decode_moe", "prefill_moe"}.intersection(sys.modules)


def test_kernel_import_failure_restores_shadowed_modules(tmp_path, monkeypatch):
    kernels = tmp_path / "models" / "deepseek_v4_flash_dspark"
    kernels.mkdir(parents=True)
    (kernels / "config.py").write_text("import moe_common\nraise RuntimeError(moe_common.origin)\n")
    (kernels / "moe_common.py").write_text("from prefill_metadata import origin\n")
    (kernels / "prefill_metadata.py").write_text("origin = 'dspark'\n")
    previous = SimpleNamespace(origin="previous model")
    monkeypatch.setitem(sys.modules, "moe_common", previous)
    monkeypatch.delitem(sys.modules, "prefill_metadata", raising=False)
    argv, path = list(sys.argv), list(sys.path)
    with pytest.raises(RuntimeError, match="dspark"):
        dspark_executor.load_dspark_kernel_modules(kernels, dspark_executor.DSparkCacheLayout.for_ranks(8))
    assert sys.modules["moe_common"] is previous
    assert "prefill_metadata" not in sys.modules
    assert sys.argv == argv and sys.path == path


def _fake_dspark_modules() -> dict[str, object]:
    return {
        "prefill_fwd": SimpleNamespace(l3_prefill_fwd=object()),
        "decode_fwd": SimpleNamespace(l3_decode_fwd=object()),
        "decode_fwd_dspark": SimpleNamespace(l3_decode_fwd_dspark=object()),
        "prefill_state": SimpleNamespace(
            l3_capture_prefill_tail=object(),
            l3_extract_prefill_tail=object(),
            l3_extract_prefill_tails=object(),
        ),
        "prefill_bootstrap": SimpleNamespace(
            l3_prepare_bootstrap_tokens=object(),
            l3_publish_bootstrap=object(),
        ),
        "prefill_bootstrap_metadata": SimpleNamespace(l3_prepare_bootstrap_metadata=object()),
        "prefill_bootstrap_one_l2": SimpleNamespace(l3_bootstrap_one_l2=object()),
        "dspark_drafter": SimpleNamespace(l3_dspark_drafter=object()),
        "dspark_markov": SimpleNamespace(l3_distributed_markov_sample=object()),
    }


def test_dspark_executor_enables_canonical_device_cache_reuse(monkeypatch, tmp_path):
    seen = {}

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False):
            seen["device_ids"] = list(run_config.distributed_config.device_ids)
            seen["canonicalize_devices"] = canonicalize_devices

    monkeypatch.setattr(dspark_executor, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(dspark_executor, "_find_pypto_lib_dspark_dir", lambda root=None: tmp_path)

    dspark_executor.DeepSeekV4DSparkPyptoExecutor(
        platform="a2a3",
        device_ids=(0, 5, 6, 7, 8, 9, 10, 11),
        cache_ranks=8,
        tp_size=4,
        lm_head_tp_size=4,
        num_speculative_tokens=7,
    )

    assert seen == {
        "device_ids": [0, 5, 6, 7, 8, 9, 10, 11],
        "canonicalize_devices": True,
    }


def test_precompile_dspark_programs_k7_uses_canonical_devices(monkeypatch, tmp_path):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config
            self.canonicalize_devices = canonicalize_devices
            self.warmup = warmup

        def compile(self, name, entry, **kwargs):
            calls.append((
                name,
                self.run_config.platform,
                list(self.run_config.distributed_config.device_ids),
                self.canonicalize_devices,
                self.warmup,
            ))
            return SimpleNamespace(name=name)

    seen_layout = {}

    def _fake_load(kernel_dir, layout, *, speculative=False):
        seen_layout["kernel_dir"] = kernel_dir
        seen_layout["ranks"] = layout.ranks
        seen_layout["tp_size"] = layout.tp_size
        seen_layout["lm_head_tp_size"] = layout.lm_head_tp_size
        seen_layout["draft_tokens"] = layout.draft_tokens
        seen_layout["speculative"] = speculative
        return _fake_dspark_modules()

    monkeypatch.setattr(dspark_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(dspark_precompile, "_find_pypto_lib_dspark_dir", lambda root=None: tmp_path)
    monkeypatch.setattr(dspark_precompile, "load_dspark_kernel_modules", _fake_load)
    for env_var in (
        "PYPTO_DSPARK_BOOTSTRAP_METADATA_DEVICE",
        "PYPTO_DSPARK_PREFILL_ASYNC",
        "PYPTO_DSPARK_BOOTSTRAP_ONE_L2",
        "PYPTO_DSPARK_BOOTSTRAP_DEVICE",
        "PYPTO_DSPARK_PREFILL_TAIL_DEVICE",
    ):
        monkeypatch.delenv(env_var, raising=False)

    compiled = dspark_precompile.precompile_dspark_programs(
        platform="a2a3", ep=8, tp=4, lm_head_tp=4, num_speculative_tokens=7,
        lib_root=tmp_path,
    )

    expected_names = [
        "dspark_prefill_capture",
        "dspark_prefill_extract",
        "dspark_prefill_extract_batched",
        "dspark_bootstrap_tokens",
        "dspark_bootstrap_publish",
        "dspark_bootstrap_metadata",
        "dspark_prefill",
        "dspark_decode_one_l2",
        "dspark_bootstrap_one_l2_batched",
        "dspark_drafter_bootstrap",
        "dspark_markov_sample",
    ]
    assert list(compiled) == expected_names
    assert seen_layout == {
        "kernel_dir": tmp_path,
        "ranks": 8,
        "tp_size": 4,
        "lm_head_tp_size": 4,
        "draft_tokens": 7,
        "speculative": True,
    }
    assert calls == [(name, "a2a3", list(range(8)), True, True) for name in expected_names]


def test_precompile_dspark_skips_heavy_graphs_when_cache_bypassed(monkeypatch, tmp_path):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config

        def compile(self, name, entry, **kwargs):
            calls.append(name)
            return SimpleNamespace(name=name)

    monkeypatch.setattr(dspark_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(dspark_precompile, "_find_pypto_lib_dspark_dir", lambda root=None: tmp_path)
    monkeypatch.setattr(
        dspark_precompile,
        "load_dspark_kernel_modules",
        lambda kernel_dir, layout, *, speculative=False: _fake_dspark_modules(),
    )
    monkeypatch.setattr(dspark_precompile, "_cache_bypass_reason", lambda: "cache disabled")

    compiled = dspark_precompile.precompile_dspark_programs(
        platform="a2a3", ep=8, tp=4, num_speculative_tokens=7,
        lib_root=tmp_path, skip_if_uncacheable=True,
    )

    assert list(compiled) == ["dspark_prefill_capture"]
    assert calls == ["dspark_prefill_capture"]


def test_precompile_dspark_k0_compiles_non_speculative_targets(monkeypatch, tmp_path):
    calls = []

    class _FakeCompiler:
        def __init__(self, *, run_config, canonicalize_devices=False, warmup=False):
            self.run_config = run_config

        def compile(self, name, entry, **kwargs):
            calls.append(name)
            return SimpleNamespace(name=name)

    monkeypatch.setattr(dspark_precompile, "KernelCompiler", _FakeCompiler)
    monkeypatch.setattr(dspark_precompile, "_find_pypto_lib_dspark_dir", lambda root=None: tmp_path)
    monkeypatch.setattr(
        dspark_precompile,
        "load_dspark_kernel_modules",
        lambda kernel_dir, layout, *, speculative=False: _fake_dspark_modules(),
    )

    compiled = dspark_precompile.precompile_dspark_programs(
        platform="a2a3", ep=8, tp=4, num_speculative_tokens=0, lib_root=tmp_path,
    )

    assert list(compiled) == ["dspark_prefill", "dspark_decode"]
    assert calls == ["dspark_prefill", "dspark_decode"]


def test_precompile_dspark_rejects_invalid_execution_role():
    with pytest.raises(ValueError, match="invalid DSpark execution role"):
        dspark_precompile.precompile_dspark_programs(execution_role="invalid")
