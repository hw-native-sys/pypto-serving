# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for CPU-only DeepSeek V4 DSpark precompilation and cache reuse."""

from types import SimpleNamespace

import pytest

from pypto_serving.model.deepseek_dspark import npu_executor as dspark_executor
from pypto_serving.model.deepseek_dspark import precompile as dspark_precompile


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
