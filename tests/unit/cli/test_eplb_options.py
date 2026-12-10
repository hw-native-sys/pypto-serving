# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""EPLB CLI contracts are validated before loading weights or creating workers."""

import json

import pytest

from pypto_serving.cli.main import build_serving_engine_config


def eplb_config(args):
    return build_serving_engine_config(args).executor_kwargs.get("eplb_config")


def test_disabled_eplb_keeps_executor_configuration_unchanged(dspark_args):
    assert eplb_config(dspark_args()) is None
    with pytest.raises(ValueError, match="requires --enable-eplb"):
        eplb_config(dspark_args("--eplb-config", "{}"))


def test_enable_eplb_freezes_the_tp4_dp4_physical_capacity(dspark_args):
    args = dspark_args("--enable-eplb", "--eplb-config", json.dumps({
        "num_redundant_experts": 16, "max_migration_bytes": 1 << 30,
    }))
    config = eplb_config(args)
    assert config.enabled
    assert config.num_redundant_experts == 16
    assert config.phase_for_role("mixed") == "decode"


@pytest.mark.parametrize("value", ["[]", "null", "invalid", '{"typo": 1}', '{"enabled": true}',
                                  '{"max_migration_bytes": false}'])
def test_eplb_rejects_invalid_json_and_unknown_fields(dspark_args, value):
    with pytest.raises(ValueError):
        eplb_config(dspark_args("--enable-eplb", "--eplb-config", value))


@pytest.mark.parametrize("family", ["qwen", "deepseek_v41"])
def test_eplb_rejects_unsupported_model(dspark_args, tmp_path, family):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": family}))
    args = dspark_args("--enable-eplb", "--eplb-config", '{"max_migration_bytes": 1024}', tokens=3)
    if family == "qwen":
        args.speculative_config = None
    with pytest.raises(ValueError, match="requires the DeepSeek V4 DSpark"):
        eplb_config(args)


def test_eplb_rejects_unsupported_topology(dspark_args):
    args = dspark_args("--enable-eplb", "--eplb-config", '{"max_migration_bytes": 1024}', tp=1)
    with pytest.raises(ValueError, match="TP4"):
        eplb_config(args)


@pytest.mark.parametrize("role,phase", [("prefill", "prefill"), ("decode", "decode")])
def test_pd_eplb_resolves_role_and_rejects_a_conflicting_phase(dspark_args, role, phase):
    args = dspark_args("--enable-eplb", "--pd-role", role, "--eplb-config",
                     '{"max_migration_bytes":1024}')
    config = eplb_config(args)
    assert config.load_collection_phase is None
    assert config.phase_for_role(role) == phase
    args.eplb_config = json.dumps({"max_migration_bytes": 1024,
                                  "load_collection_phase": "decode" if role == "prefill" else "prefill"})
    with pytest.raises(ValueError, match="conflicts"):
        eplb_config(args)


def test_pd_decode_tp1_preserves_independent_head_and_expert_capacity(dspark_args):
    args = dspark_args("--enable-eplb", "--pd-role", "decode", "--tp", "1", "--dp", "16",
                     "--lm-head-tp", "4", "--eplb-config",
                     '{"num_redundant_experts":16,"max_migration_bytes":1024}')
    config = eplb_config(args)
    assert config.validate_topology(logical_experts=256, ranks=16, tp_size=1, execution_role="decode") == 17
    args.pd_role = "prefill"
    with pytest.raises(ValueError, match="TP4"):
        eplb_config(args)


def test_eplb_config_accepts_only_the_operator_surface(dspark_args):
    args = dspark_args("--enable-eplb", "--eplb-config", json.dumps({
        "num_redundant_experts": 16, "window_size": 8, "step_interval": 16,
        "max_migration_bytes": 1 << 30, "load_collection_phase": "decode",
        "min_relative_gain": 0.01, "policy": "cumulative_greedy",
    }))
    config = eplb_config(args)
    assert config.window_size == 8 and config.step_interval == 16
    assert config.load_collection_phase == "decode"
    assert config.min_relative_gain == 0.01
    assert config.policy == "cumulative_greedy"


@pytest.mark.parametrize("field", [
    "maintenance_workspace_bytes", "max_maintenances_per_minute",
    "cooldown_seconds", "max_layers_per_rebalance",
])
def test_eplb_config_rejects_internal_tuning_fields(dspark_args, field):
    value = json.dumps({field: 1, "max_migration_bytes": 1024})
    with pytest.raises(ValueError, match="internal"):
        eplb_config(dspark_args("--enable-eplb", "--eplb-config", value))


def test_eplb_tuning_accepts_internal_overrides_for_experiments(dspark_args):
    args = dspark_args("--enable-eplb", "--eplb-config", '{"max_migration_bytes": 1024}',
                     "--eplb-tuning", json.dumps({"cooldown_seconds": 0, "max_rebalances": 1}))
    config = eplb_config(args)
    assert config.cooldown_seconds == 0 and config.max_rebalances == 1


def test_eplb_tuning_rejects_operator_fields(dspark_args):
    args = dspark_args("--enable-eplb", "--eplb-config", '{"max_migration_bytes": 1024}',
                     "--eplb-tuning", '{"window_size": 2}')
    with pytest.raises(ValueError, match="internal EPLB tuning fields"):
        eplb_config(args)


def test_static_placement_uses_existing_expert_capacity(dspark_args, tmp_path):
    mapping = tmp_path / "placement.json"
    config = eplb_config(dspark_args(
        "--enable-eplb", "--eplb-config", '{"load_collection_phase":"prefill"}',
        "--eplb-tuning", json.dumps({"static_placement": str(mapping)}),
    ))
    assert config.static_placement == str(mapping)
    assert config.num_redundant_experts == config.max_migration_bytes == 0
    assert config.validate_topology(logical_experts=256, ranks=16, tp_size=4, execution_role="mixed") == 16


@pytest.mark.parametrize("values", [
    {"enabled": False}, {"num_redundant_experts": 16}, {"max_migration_bytes": 1024},
    {"static_placement": ""}, {"static_placement": " "}, {"static_placement": True},
])
def test_static_placement_rejects_migration_replicas_and_invalid_paths(values):
    from pypto_serving.config.types import EplbConfig

    options = {"enabled": True, "static_placement": "placement.json", **values}
    with pytest.raises(ValueError, match="Static EPLB|static_placement"):
        EplbConfig(**options)
