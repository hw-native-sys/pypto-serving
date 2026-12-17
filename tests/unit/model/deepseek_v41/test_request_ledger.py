# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression coverage for V4.1 cache ownership across batches."""

import pytest

from pypto_serving.model.deepseek_v41.task_args import RequestLedger


@pytest.mark.parametrize("schedule_owner", [False, True])
def test_live_window_page_cannot_be_reused(schedule_owner):
    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1, sliding_groups=("window",))
    first = ledger.begin_prefill([("a", 0, 0, [1], 3, {"window": [5]})])
    ledger.commit(first)

    requests = [("b", 0, 0, [1], 3, {"window": [5]})]
    if schedule_owner:
        requests.insert(0, ("a", 0, 1, [2], 3, {"window": [5]}))

    with pytest.raises(ValueError, match="cache page belongs to another live request"):
        ledger.begin_prefill(requests)

    assert ledger.pending is None
    assert list(ledger.owners) == ["a"]


@pytest.mark.parametrize("runner_failed, resource_failed", [(True, False), (False, True)])
def test_failed_v41_resources_reject_followup_work_as_executor_fatal(runner_failed, resource_failed):
    from types import SimpleNamespace

    from pypto_serving.config.types import ExecutorFatalError
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = runner_failed
    runner.closed = False
    runner.resources = SimpleNamespace(failed=resource_failed)
    runner.num_pages = 1
    with pytest.raises(ExecutorFatalError, match="close the session"):
        runner.preflight()


def test_fatal_transaction_retains_ledger_and_does_not_reset_device_buffers():
    from types import SimpleNamespace

    from pypto_serving.config.types import ExecutorFatalError
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner

    runner = V41ModelRunner.__new__(V41ModelRunner)
    runner.failed = False
    runner.ledger = RequestLedger(max_requests=1, max_seq_len=128, partitions=1)
    step = runner.ledger.begin_prefill([("r", 0, 0, [1], 1, {})])
    unexpected = []
    runner.bindings = SimpleNamespace(wait=lambda _: unexpected.append("wait"))
    runner._reset_request = lambda *_: unexpected.append("reset")
    runner.resources = SimpleNamespace(failed=True)
    error = ExecutorFatalError("communication release unconfirmed")

    def execute(*_):
        raise error

    runner._execute_step = execute
    with pytest.raises(ExecutorFatalError) as caught:
        runner._run_transaction(step, None)
    assert caught.value is error
    assert runner.failed and runner.ledger.poisoned
    assert runner.ledger.pending is step
    assert "r" in runner.ledger.owners
    assert not unexpected


def test_prefill_pipeline_reserves_exact_span_and_commits_fifo():
    ledger = RequestLedger(max_requests=2, max_seq_len=256, partitions=1)
    first = ledger.begin_prefill([("a", 0, 0, [1, 2], 4, {"kv": [5]})])
    second = [("a", 0, 2, [3, 4], 4, {"kv": [5]})]
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.begin_prefill(second)
    with pytest.raises(ValueError, match="position"):
        ledger.begin_prefill([("a", 0, 1, [2], 4, {"kv": [5]})], pipelined=True)
    with pytest.raises(ValueError):
        ledger.begin_prefill([("b", 0, 0, [1], 3, {"kv": [5]})], pipelined=True)
    last = ledger.begin_prefill(second, pipelined=True)
    assert ledger.owners["a"].length == 0
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.begin_prefill(second, pipelined=True)
    with pytest.raises(ValueError, match="stale"):
        ledger.commit(last)
    ledger.commit(first)
    assert ledger.owners["a"].length == 2
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.begin_prefill([("b", 0, 0, [1], 3, {})], pipelined=True)
    ledger.commit(last)
    assert ledger.owners["a"].length == 4
