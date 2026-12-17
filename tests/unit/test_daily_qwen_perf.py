# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU checks for the daily Qwen HTTP measurement and regression policy."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def perf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import daily_qwen_perf

    return daily_qwen_perf


def test_program_prompt(perf):
    assert hashlib.sha256(perf.PROMPT.encode()).hexdigest() == (
        "dc32c42aa922b8ecb0c31b6af80f5a757125d3434d52cc9f98a354de77226acf"
    )


def test_stream_contract(perf):
    def event(**kwargs):
        return b"data: " + json.dumps(kwargs).encode() + b"\n\n"

    token = event(choices=[dict(text="a", finish_reason=None)])
    final = event(choices=[dict(text="b", finish_reason="length")])
    usage = event(choices=[], usage=dict(prompt_tokens=3338, completion_tokens=128))
    good = [token] * 127 + [final, usage, b"data: [DONE]\n\n"]
    assert len(perf.read_stream(good)["timestamps_ns"]) == 128
    for bad in (good[1:], good[:-1], good[:-2] + good[-1:], good[:-3] + [token] + good[-2:]):
        with pytest.raises(ValueError):
            perf.read_stream(bad)
    with pytest.raises(RuntimeError, match="fatal"):
        perf.read_stream([event(error="fatal")])


def test_position_medians_and_warmup_exclusion(perf):
    rows = [
        dict(start_ns=0, timestamps_ns=[(i + 10 * min(j, 5) + 2 * j) * 10**6 for j in range(128)])
        for i in range(16)
    ]
    rows[0]["timestamps_ns"] = [j * 10**9 for j in range(128)]
    result = perf.summarize(rows)
    assert result["tpot_ms"] == result["p99_ms"] == 2
    assert result["output_tok_s"] == pytest.approx(2048 / 127)
    with pytest.raises(ValueError, match="incomplete"):
        perf.summarize(rows[1:])


@pytest.mark.parametrize(
    "raw", ['{"TMR":1}', '{"TMR":true,"HBG":1}', '{"TMR":0,"HBG":2}', '{"TMR":1,"HBG":NaN}', "[]"]
)
def test_invalid_limits(perf, raw):
    with pytest.raises(ValueError):
        perf.parse_limits(raw)


@pytest.mark.parametrize(
    "limit,first,second,status",
    [
        (None, 20, None, "unrated"),
        (10, 10, None, "passed"),
        (10, 11, 9, "recovered"),
        (10, 11, 11, "regressed"),
    ],
)
def test_confirm_regression(perf, monkeypatch, limit, first, second, status):
    samples = iter([99] + [first] * 7 + ([second] * 7 if second else []))
    monkeypatch.setattr(
        perf, "run_round", lambda *_: dict(tpot_ms=next(samples), streams=[dict(digest=perf.EXPECTED_SHA256)])
    )
    rows = []
    assert perf.measure(0, [], limit, rows) == status
    assert len(rows) == (14 if second else 7)
    assert rows[0]["tpot_ms"] == first


def test_output_change_fails_even_without_limits(perf, monkeypatch):
    digests = iter([perf.EXPECTED_SHA256, "changed"])
    monkeypatch.setattr(perf, "run_round", lambda *_: dict(streams=[dict(digest=next(digests))]))
    with pytest.raises(ValueError, match="greedy output"):
        perf.measure(0, [], None, [])


@pytest.mark.parametrize("failure", ["startup", "request", "health", "shutdown", None])
def test_server_lifecycle(perf, monkeypatch, tmp_path, failure):
    args = SimpleNamespace(output_dir=tmp_path, model="model", limits={})
    process = SimpleNamespace(returncode=1 if failure == "shutdown" else 0)
    stopped = []

    def check(stage):
        if stage == failure:
            raise RuntimeError(stage)
        return "unrated"

    monkeypatch.setattr(perf.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(perf, "stop_server", stopped.append)
    monkeypatch.setattr(perf, "wait_for_health", lambda p, port, t: check("startup" if t > 5 else "health"))
    monkeypatch.setattr(perf, "measure", lambda *a: check("request"))
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            perf.run_runtime(args, "HBG", [])
    else:
        assert perf.run_runtime(args, "HBG", []) == "unrated"
    assert stopped == [process]
    assert json.loads((tmp_path / "HBG.json").read_text())["status"] == ("failed" if failure else "unrated")


def test_report_requires_both_runtimes(perf, tmp_path):
    row = dict(tpot_ms=20, p99_ms=21, output_tok_s=100)
    data = dict(status="unrated", limit_ms=None, rounds=[row] * 7)
    (tmp_path / "TMR.json").write_text(json.dumps(data))
    assert perf.report(tmp_path) == 1
    assert "missing" in (tmp_path / "report.md").read_text()
    (tmp_path / "HBG.json").write_text(json.dumps(data))
    assert perf.report(tmp_path) == 0
    data.update(status="regressed", limit_ms=19, rounds=[row] * 14)
    (tmp_path / "HBG.json").write_text(json.dumps(data))
    assert perf.report(tmp_path) == 1
    assert "HBG | 2 | regressed" in (tmp_path / "report.md").read_text()
