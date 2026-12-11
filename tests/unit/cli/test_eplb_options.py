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
from types import SimpleNamespace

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


@pytest.mark.parametrize("mode", ["fixed", "frozen", "both"])
def test_pd_replay_arguments_reach_serving_parser(dspark_args, mode):
    from examples.pd_eplb_check import eplb_arguments
    from pypto_serving.config.types import EplbConfig

    opts = SimpleNamespace(ep_size=16, prefill_redundant_experts=None, decode_redundant_experts=0,
                           sharegpt=True, sample_stride=7, step_interval=None, window_size=None,
                           placement_roles="prefill")
    args = dspark_args(*eplb_arguments(opts, mode, "prefill"))
    config = eplb_config(args)
    assert config.enabled and config.num_redundant_experts == 16 and config.max_migration_bytes > 0
    assert config.sample_stride == 7 and config.max_rebalances == int(mode == "frozen")
    assert config.step_interval == (2**31 - 1 if mode == "fixed" else EplbConfig().step_interval)
    assert config.amortization_steps == EplbConfig().amortization_steps
    assert bool(eplb_arguments(opts, mode, "decode")) == (mode == "both")


def test_pd_replay_counts_published_generations_from_old_and_new_logs():
    from examples.pd_eplb_check import published_generations

    assert published_generations(
        "[eplb] committed role=decode generation=1 layers=[4] balance=0.91\n"
        "[eplb] maintenance role=decode base_generation=1 attempt=2 outcome=deferred_kv\n"
        "[eplb] committed role=decode generation=2 layers=[7] base_generation=1 first=False\n"
    ) == [1, 2]


@pytest.mark.parametrize("enabled", [False, True])
def test_pd_start_records_effective_settings_for_the_live_boot(enabled, monkeypatch, caplog, tmp_path):
    import asyncio
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from examples.pd_eplb_check import replay_log_start, verify_deployment
    from pypto_serving.config.types import EplbConfig, RuntimeConfig
    from pypto_serving.pd import integration
    from pypto_serving.serving.engine.async_engine import EngineConfig

    kwargs = {"eplb_config": EplbConfig(enabled=True, max_migration_bytes=100, max_rebalances=1)} if enabled else {}
    engine = EngineConfig(model_id="alias", model_dir=str(tmp_path), executor_kwargs=kwargs,
                          runtime_config=RuntimeConfig(page_size=32, max_seq_len=2048))
    service = SimpleNamespace(role="decode", endpoint=SimpleNamespace(node_id="D"), start=AsyncMock())
    app = SimpleNamespace(config=None, core=SimpleNamespace(config=engine), engine=SimpleNamespace(start=AsyncMock()),
                          service=service, channel=None, boot="current")
    monkeypatch.setattr(integration, "log_context", lambda *_: nullcontext())
    with caplog.at_level("INFO"):
        asyncio.run(integration.Application.start(app))
    service.start.assert_awaited_once_with("current", "alias")
    log = tmp_path / "D.log"
    log.write_text(caplog.text + "ready node=D role=decode boot=current prefix=True\n")
    node = dict(node_id="D", role="decode", boot="current", contract={"model": "alias"})
    _, initial, deployment = replay_log_start(log, launched=False, node=node)
    assert initial == 0 and deployment["eplb"]["enabled"] is enabled
    assert deployment["runtime"]["page_size"] == 32 and deployment["runtime"]["max_seq_len"] == 2048
    verify_deployment(node, deployment, mode="frozen" if enabled else "disabled", enabled=enabled, model=tmp_path)
    with pytest.raises(ValueError, match="startup EPLB enabled"):
        verify_deployment(node, deployment, mode="both", enabled=not enabled, model=tmp_path)
    with pytest.raises(ValueError, match="loaded"):
        verify_deployment(node, deployment, mode="fixed", enabled=enabled, model=tmp_path / "other")
    with pytest.raises(ValueError, match="belongs to"):
        replay_log_start(log, launched=False, node=dict(node, boot="different"))
    with log.open("a") as stream:
        stream.write("ready node=D role=decode boot=new prefix=True\n")
    assert replay_log_start(log, launched=False, node=dict(node, boot="new"))[2] is None


def test_replay_uses_the_current_boot_for_a_previously_frozen_node(tmp_path):
    from examples.pd_eplb_check import replay_generation, replay_log_start

    log = tmp_path / "decode.log"
    log.write_text("[eplb] committed role=decode generation=5\n"
                   "INFO: Started server process [42]\n"
                   "[eplb] prepared role=decode generation=0 physical_experts=272\n"
                   "[eplb] committed role=decode generation=1 base_generation=0\n")
    offset, initial, deployment = replay_log_start(log, launched=False)
    assert deployment is None
    assert offset == log.stat().st_size and initial == 1
    assert replay_generation("decode", "frozen", True, initial, [], 1) == 1
    with pytest.raises(AssertionError, match="learned layout"):
        replay_generation("decode", "fixed", True, initial, [], 0)
    with pytest.raises(AssertionError, match="frozen replay"):
        replay_generation("decode", "frozen", True, 1, [2], 1)
    with pytest.raises(AssertionError, match="incomplete"):
        replay_generation("decode", "both", True, 1, [3], 1)


def test_frozen_uniform_replay_can_record_zero_only_when_requested():
    from examples.pd_eplb_check import replay_generation

    assert replay_generation("decode", "frozen", True, 0, [], 0) == 0
    with pytest.raises(AssertionError, match="frozen replay"):
        replay_generation("decode", "frozen", True, 0, [], 1)


def test_prefix_reuse_requires_the_replayed_request_and_local_role():
    from examples.pd_eplb_check import prefix_hit_tokens

    log = ("finished request=prior cancelled=False error=None p_hit=256 d_hit=256\n"
           "finished request=replay cancelled=False error=None p_hit=128 d_hit=0\n")
    assert prefix_hit_tokens(log, "prefill", "replay") == 128
    for role, request in (("decode", "replay"), ("prefill", "missing")):
        with pytest.raises(AssertionError, match="prefix hit"):
            prefix_hit_tokens(log, role, request)


def test_corpus_replay_stops_refilling_after_a_request_failure():
    from concurrent.futures import Future
    from examples.pd_eplb_check import replay_batch

    submitted = {}

    def submit(_generate, index):
        future = submitted[index] = Future()
        if index == 0:
            future.set_exception(TimeoutError("request timed out"))
        return future

    with pytest.raises(TimeoutError, match="request timed out"):
        replay_batch(SimpleNamespace(submit=submit), None, range(512), 2)
    assert list(submitted) == [0, 1]
    assert submitted[1].cancelled()


def test_existing_node_replay_targets_only_the_advertised_pair(tmp_path):
    from examples.pd_eplb_check import attached_router_config
    from pypto_serving.router.config import load_router_config

    original = dict(replicas=[dict(role="prefill", host="public-p", port=8111),
                              dict(role="decode", name="selected-d", host="private-d", port=8112),
                              dict(role="prefill", host="unused", port=8113)],
                    pd=dict(capacity=17))
    source = tmp_path / "pd.json"
    source.write_text(json.dumps(original))
    nodes = [dict(role="prefill", node_id="private-p:8111"), dict(role="decode", node_id="selected-d")]
    urls = ["http://public-p:8111", "http://public-d:8112"]
    path = attached_router_config(source, tmp_path, urls, nodes)
    result = load_router_config(path)
    assert [(r.name, r.base_url) for r in result.replicas] == [(n["node_id"], u) for n, u in zip(nodes, urls)]
    assert json.loads(path.read_text())["pd"] == original["pd"] and json.loads(source.read_text()) == original


@pytest.mark.parametrize("matched_attempt", [3, None])
def test_disconnect_requires_same_submitted_plan_still_pinned_after_close(tmp_path, monkeypatch, matched_attempt):
    from examples import pd_eplb_check as check

    router, prefill = tmp_path / "router.log", tmp_path / "prefill.log"
    for path in (router, prefill):
        path.touch()
    attempted, closed, retired = [], [], []

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body, headers):
            i = len(attempted) + 1
            self.request_id = f"{i:032x}"
            attempted.append(json.loads(body)["prompt"])
            with router.open("a") as log:
                log.write(f"route request={self.request_id} prefill=p decode=d\n")
            with prefill.open("a") as log:
                log.write(f"transfer.submit request={self.request_id} plan_digest={i:064x} bytes=64\n")

        def close(self):
            closed.append(self.request_id)

    def status(url):
        request_id = url.rsplit("/", 1)[1]
        assert request_id == closed[-1]
        i = int(request_id, 16)
        pending = i if i != 1 else 0
        # A completed plan's digest can still be present while awaiting the peer acknowledgement.
        confirmed = 0 if i == matched_attempt else 1
        return dict(source_pin=True,
                    handoff=dict(confirmed_chunks=confirmed, pending_plan=dict(chunk=0, plan_digest=f"{pending:064x}")))

    monkeypatch.setattr(check, "HTTPConnection", Connection)
    monkeypatch.setattr(check, "json_request", status)
    monkeypatch.setattr(check, "wait_for_retirement", lambda urls, rid: retired.append(rid))
    if matched_attempt is None:
        with pytest.raises(AssertionError, match="still pinned"):
            check.cancel_during_handoff("http://localhost", ["p", "d"], router, prefill, 512)
        assert len(attempted) == 3
    else:
        attempts = check.cancel_during_handoff("http://localhost", ["p", "d"], router, prefill, 512)
        assert len(attempts) == matched_attempt
        assert attempts[-1]["submitted_digest"] == f"{matched_attempt:064x}"
    assert len(set(attempted)) == len(attempted) and closed == retired
