# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the shared CI setup steps in temporary job environments."""

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/setup-ci-job/action.yml").read_text())
BUILD = next(step for step in ACTION["runs"]["steps"]
             if step.get("name") == "Build and install pypto and simpler")
CHECK = next(step for step in ACTION["runs"]["steps"]
             if step.get("name") == "Check runner config and derive cache paths")
PREPARE_RDMA = next(step for step in ACTION["runs"]["steps"]
                    if step.get("name") == "Prepare A2/A3 RDMA headers for Simpler")
EXPECTED = {
    ("ci.yml", "unit-tests"): "a2a3",
    ("ci.yml", "v41-a5-smoke"): "a5",
    ("daily_ci.yml", "dspark-performance"): "a2a3",
    ("daily_ci.yml", "qwen-performance"): "a2a3",
    ("daily_v41_a5.yml", "v41-performance"): "a5",
}
CALLERS = {
    (path.name, job_name): step
    for path in (ROOT / ".github/workflows").glob("*.yml")
    for job_name, job in yaml.safe_load(path.read_text())["jobs"].items()
    for step in job.get("steps", [])
    if step.get("uses", "").endswith("/.github/actions/setup-ci-job")
}


def run_build(tmp_path, caller, *, retry=False, tools_failures=0):
    """Resolve actual input expressions, then execute the unmodified YAML run body."""
    inputs = {key: value.get("default", "") for key, value in ACTION["inputs"].items()}
    inputs.update(caller["with"])

    def resolve(value):
        return re.sub(r"\$\{\{ inputs\.([\w-]+) \}\}", lambda m: str(inputs[m[1]]), value)

    tool_dir = tmp_path / "tools"
    tool_dir.mkdir()
    calls = tmp_path / "calls.jsonl"
    # All process/tool leaves record argv only. No real pip, compiler or cleanup
    # runs; the composite's shell control flow and argument forwarding are real.
    leaf = f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps([name, *sys.argv[1:]]) + "\\n")
if name == "pip" and "scikit-build-core>=0.10" in sys.argv:
    marker = Path(os.environ["CALLS"] + ".tools")
    count = int(marker.read_text()) if marker.exists() else 0
    marker.write_text(str(count + 1))
    if count < int(os.environ["TOOLS_FAILURES"]):
        sys.exit(1)
if name == "pip" and os.environ["PYPTO_SRC"] + "/runtime" in sys.argv[1:]:
    marker = Path(os.environ["CALLS"] + ".retried")
    if os.environ["FAIL_RUNTIME_ONCE"] == "1" and not marker.exists():
        marker.touch()
        sys.exit(1)
'''
    for name in ("pip", "python", "rm", "sleep"):
        tool = tool_dir / name
        tool.write_text(leaf)
        tool.chmod(0o755)
    (tmp_path / "activate.sh").write_text("")
    env = {
        "PATH": str(tool_dir) + os.pathsep + os.defpath,
        "CALLS": str(calls),
        "PYPTO_SRC": str(tmp_path / "pypto"),
        "FAIL_RUNTIME_ONCE": "1" if retry else "0",
        "TOOLS_FAILURES": str(tools_failures),
        **{key: resolve(value) for key, value in BUILD.get("env", {}).items()},
    }
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", BUILD["run"]],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    records = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
    return result, records, env["PYPTO_SRC"]


def test_all_shared_setup_callers_have_platform_coverage():
    assert CALLERS.keys() == EXPECTED.keys()


def test_cached_ptoas_wheel_wins_over_same_version_on_pythonpath(tmp_path):
    python = sys.executable if sys.version_info[:2] == (3, 10) else shutil.which("python3.10")
    if not python:
        pytest.skip("the CI wheel requires CPython 3.10")

    version = "0.72"
    info = f"ptoas-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: ptoas\nVersion: {version}\n"
    cann = tmp_path / "cann"
    (cann / info).mkdir(parents=True)
    (cann / info / "METADATA").write_text(metadata)
    (cann / "ptoas").mkdir()
    (cann / "ptoas" / "__init__.py").write_text("")

    arch = platform.machine()
    tag = f"cp310-cp310-manylinux_2_34_{arch}"
    wheel = tmp_path / f"ptoas-{version}-{tag}.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("ptoas/__init__.py", "def main():\n    print(__file__)\n")
        archive.writestr(f"{info}/METADATA", metadata)
        archive.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tag}\n")
        archive.writestr(f"{info}/entry_points.txt", "[console_scripts]\nptoas = ptoas:main\n")
        records = [*archive.namelist(), f"{info}/RECORD"]
        archive.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in records))

    job = tmp_path / "job"
    subprocess.run([python, "-I", "-m", "venv", "--without-pip", str(job)], check=True)
    (tmp_path / "activate.sh").write_text(
        'source job/bin/activate\nexport PYTHONPATH="$PWD/cann${PYTHONPATH:+:$PYTHONPATH}"\n'
    )
    root = tmp_path / "ptoas-bin"
    install = next(step for step in ACTION["runs"]["steps"]
                   if step.get("name") == "Install ptoas (local cache)")
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", install["run"]], cwd=tmp_path,
        env={
            "PATH": os.defpath, "HOME": str(tmp_path), "PIP_NO_INDEX": "1",
            "PTOAS_ROOT": str(root), "PTOAS_CACHE_DIR": str(tmp_path),
            "PTOAS_ARCH": arch, "PTOAS_VERSION": f"v{version}",
            "PTOAS_SHA256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        },
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The wheel's CLI prints the imported module path after CI re-sources activate.sh.
    assert Path(result.stdout.splitlines()[-1]).is_relative_to(root)


@pytest.mark.parametrize("platform,ci_job", [("a2a3", "unit-tests"), ("a5", "v41-a5-smoke")])
def test_external_platform_selection_preserves_native_job_names(platform, ci_job):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    assert set(jobs) == {"pre-commit", "unit-tests", "v41-a5-smoke"}
    job = jobs[ci_job]
    assert "name" not in job and "uses" not in job
    assert jobs["pre-commit"]["if"] == "inputs.platform == ''"
    assert job["if"] == f"inputs.platform == '' || inputs.platform == '{platform}'"
    call = workflow[True]["workflow_call"]
    assert call["inputs"]["runner-labels"]["type"] == "string"
    assert "inputs.runner-labels" in job["runs-on"]
    assert call["outputs"][f"{platform}-result"]["value"] == "${{ jobs." + ci_job + ".result }}"
    setup = CALLERS[("ci.yml", ci_job)]["with"]
    assert call["inputs"]["pypto-revision"]["default"] == "HEAD"
    assert re.fullmatch(
        r"\$\{\{ inputs\.pypto-revision \|\| '(HEAD|[a-f0-9]{40})' \}\}",
        setup["pypto-revision"],
    )
    # A cross-repository call has the PyPTO caller in github.repository.
    # The action bootstrap and both serving checkout attempts need the callee.
    checkout_steps = [
        step for step in ACTION["runs"]["steps"] if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert len(checkout_steps) == 2
    for checkout in [job["steps"][0], *checkout_steps]:
        assert checkout["with"]["repository"] == "${{ job.workflow_repository }}"
        assert checkout["with"]["ref"] == "${{ job.workflow_sha }}"


@pytest.mark.parametrize("caller_key,platform", EXPECTED.items())
@pytest.mark.parametrize("retry", [False, True])
def test_job_platform_reaches_only_simpler_install(tmp_path, caller_key, platform, retry):
    result, calls, source = run_build(tmp_path, CALLERS[caller_key], retry=retry)
    assert result.returncode == 0, result.stdout + result.stderr
    compiler = [call for call in calls if call[:2] == ["pip", "install"] and call[-1] == source]
    runtime = [call for call in calls if call[:2] == ["pip", "install"] and source + "/runtime" in call[2:]]
    assert compiler == [["pip", "install", "--no-build-isolation", source]]
    assert runtime == [[
        "pip", "install", "--no-build-isolation",
        source + "/runtime", f"--config-settings=build.targets=build_package_{platform}",
    ]] * (2 if retry else 1)
    cleanup = [call for call in calls if call[0] == "rm"]
    assert cleanup == ([["rm", "-rf", source + "/runtime/build", source + "/runtime/_skbuild"]]
                       if retry else [])


@pytest.mark.parametrize("platform", ["", "a2a3sim"])
def test_invalid_runtime_platform_fails_before_install(tmp_path, platform):
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", CHECK["run"]],
        cwd=tmp_path,
        env={"PATH": os.defpath, "NEEDS_DEVICE": "true", "RUNTIME_PLATFORM": platform},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert "runtime-platform" in result.stdout + result.stderr


@pytest.mark.parametrize("failures", [1, 3])
def test_build_tools_retry_is_bounded(tmp_path, failures):
    result, calls, source = run_build(tmp_path, CALLERS[("ci.yml", "v41-a5-smoke")],
                                      tools_failures=failures)
    installs = [call for call in calls if "scikit-build-core>=0.10" in call]
    assert len(installs) == min(failures + 1, 3)
    assert (result.returncode == 0) == (failures < 3), result.stdout + result.stderr
    if failures == 3:
        assert not any(source in call for call in calls)
        assert "build dependencies failed after 3 attempts" in result.stdout


@pytest.mark.parametrize(("test_status", "snapshot_status"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_qwen_diagnostics_preserve_test_exit_status(tmp_path, test_status, snapshot_status):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "npu-smi").write_text(
        f"#!/bin/sh\necho memory-snapshot\nexit {snapshot_status}\n"
    )
    (tools / "python").write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CALLS\"\nexit {test_status}\n"
    )
    for tool in tools.iterdir():
        tool.chmod(0o755)
    diagnostics = tmp_path / "diagnostics with spaces"
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["bash", str(ROOT / ".github/scripts/qwen-program-guard.sh"), str(diagnostics)],
        env={"PATH": str(tools) + os.pathsep + os.defpath, "CALLS": str(calls)},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == test_status, result.stdout + result.stderr
    for phase in ("before", "after"):
        assert "memory-snapshot" in (diagnostics / f"npu-{phase}.txt").read_text()
    args = calls.read_text().splitlines()
    assert "tests/test_qwen3_serving.py" in args
    assert f"--basetemp={diagnostics}/pytest" in args
    assert f"--junitxml={diagnostics}/results.xml" in args
    assert (diagnostics / "pytest.log").is_file()
    assert (diagnostics / "ascend").is_dir()


@pytest.mark.parametrize("limits,status", [("", 0), ('{"TMR": 44, "HBG": 45}', 17)])
def test_daily_qwen_task_forwards_limits_and_exit_status(tmp_path, limits, status):
    workflow = yaml.safe_load((ROOT / ".github/workflows/daily_ci.yml").read_text())
    steps = workflow["jobs"]["qwen-performance"]["steps"]
    benchmark = next(step for step in steps if step.get("id") == "benchmark")
    checkout = tmp_path / "qwen-checkout"
    checkout.mkdir()
    (checkout / "activate.sh").write_text('export PYTHONPATH="${STAGE:-runner}/job:ptoas site"\n')
    # Exercise both shell boundaries without accessing a device or starting a server.
    stubs = '''
task-submit() {
    [[ "$1 $2 $3 $4" == "--device auto --device-num 1" ]] || return 2
    STAGE=task bash -ec "${!#}"
}
python() {
    [[ "$1" == scripts/daily_qwen_perf.py && "$2" == --model && "$3" == "$PYPTO_QWEN3_MODEL_DIR" ]] || return 3
    [[ "$4" == --limits && "$5" == "$LIMITS" && "$6" == --output-dir && "$7" == qwen-results-123-2 ]] || return 4
    [[ "$PYPTO_LIB_ROOT" == "$PWD/pypto-lib" ]] || return 5
    [[ "$PYTHONPATH" == "$PWD:task/job:ptoas site" ]] || return 6
    return "$TASK_STATUS"
}
export -f python
'''
    result = subprocess.run(
        ["bash", "-ec", stubs + benchmark["run"]], timeout=15,
        env={"PATH": os.defpath, "GITHUB_WORKSPACE": str(tmp_path), "PYPTO_SRC": "compiler dir",
             "PYPTO_QWEN3_MODEL_DIR": "model dir", "LIMITS": limits, "TASK_STATUS": str(status),
             "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"},
    )
    assert result.returncode == status


@pytest.mark.parametrize("task_status", [0, 1])
def test_qwen_program_ci_selects_both_runtimes_and_propagates_failure(tmp_path, task_status):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"]["unit-tests"]["steps"]
    guards = [step for step in steps if step.get("name", "").startswith("Run Qwen3")]
    assert len(guards) == 1
    guard = guards[0]
    checkout = tmp_path / "dist-checkout"
    checkout.mkdir()
    (checkout / "activate.sh").write_text("")
    tools = tmp_path / "tools"
    tools.mkdir()
    calls = tmp_path / "calls.jsonl"
    task = tools / "task-submit"
    task.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(int(os.environ["TASK_STATUS"]))
''')
    task.chmod(0o755)
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", guard["run"]],
        env={
            "PATH": str(tools) + os.pathsep + os.defpath,
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2",
            "PYPTO_QWEN3_MODEL_DIR": str(tmp_path / "model with spaces"),
            "CALLS": str(calls), "TASK_STATUS": str(task_status),
        },
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == task_status, result.stdout + result.stderr
    records = [json.loads(line) for line in calls.read_text().splitlines()]
    runtimes = ["tensormap_and_ringbuffer", "host_build_graph"] if task_status == 0 else [
        "tensormap_and_ringbuffer"
    ]
    assert len(records) == len(runtimes)
    for args, runtime in zip(records, runtimes):
        assert args[:6] == ["--device", "auto", "--timeout", "0", "--max-time", "1800"]
        command = args[args.index("--run") + 1]
        assert "DEVICE_ID=$TASK_DEVICE" in command
        assert f"PYPTO_QWEN3_RUNTIME={runtime}" in command
        assert f"PYPTO_LIB_ROOT={checkout}/pypto-lib" in command
        assert "model\\ with\\ spaces" in command
        assert ".github/scripts/qwen-program-guard.sh" in command
        assert f"qwen-ci-diagnostics/123-2/{runtime}" in command


@pytest.mark.parametrize("ci_job,guard_name", [
    ("unit-tests", "Run DSpark HTTP guard (K=7, one 8-card server)"),
    ("v41-a5-smoke", "Run V4.1 DSpark HTTP guard (K=3, one 4-card server)"),
])
def test_dspark_guards_use_submodule_kernels(ci_job, guard_name):
    # Both DSpark guards consume the repository's pypto-lib submodule directly.
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"][ci_job]["steps"]
    assert all(step.get("name") != "Checkout validated DSpark kernels" for step in steps)
    guard = next(step for step in steps if step["name"] == guard_name)
    assert "dspark-lib" not in guard["run"]


def test_setup_delegates_pto_isa_to_simpler():
    step_names = [step.get("name") for step in ACTION["runs"]["steps"]]
    assert "Clone pto-isa repository (pinned)" not in step_names
    assert "Scope ccache to pto-isa version" in step_names
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        workflow = yaml.safe_load(path.read_text())
        for job in workflow["jobs"].values():
            assert "PTO_ISA_ROOT" not in (job.get("env") or {}), path.name


def _build_fake_rdma_tarball(path: Path, revision: str) -> None:
    members = [
        f"rdma-core-{revision}/libibverbs/verbs.h",
        f"rdma-core-{revision}/libibverbs/verbs_api.h",
        f"rdma-core-{revision}/kernel-headers/rdma/ib_user_ioctl_verbs.h",
        f"rdma-core-{revision}/kernel-headers/rdma/ib_user_verbs.h",
    ]
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            payload = f"/* {member} */\n".encode()
            info = tarfile.TarInfo(name=member)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _parse_github_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in path.read_text().splitlines():
        key, value = line.split("=", 1)
        env[key] = value
    return env


def test_a2a3_rdma_headers_cached_and_bounded(tmp_path):
    revision = "91392a91eb41affee3bd75dc7d03eb86b4854aea"
    digest = "ebe631315f12dd1eaae3c7231107a5d16623a948926c08606ca8d3556b888d64"
    hcomm_pin = "ea61c6da51dcba379ae8c4423b87622d15e2e8f4"
    expected_id = hashlib.sha256(f"{hcomm_pin}-{digest}".encode()).hexdigest()[:12]

    pypto_src = tmp_path / "pypto"
    runtime_dir = pypto_src / "runtime"
    (runtime_dir / "tools/ci").mkdir(parents=True)
    (runtime_dir / "hcomm.pin").write_text(hcomm_pin + "\n")

    tarball = tmp_path / "fixture-rdma-core.tar.gz"
    _build_fake_rdma_tarball(tarball, revision)

    prep_script = runtime_dir / "tools/ci/prepare_a2a3_rdma.sh"
    prep_script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [ "${FAIL_ON_NETWORK:-0}" = "1" ]; then
  echo "unexpected prepare_a2a3_rdma.sh invocation" >&2
  exit 99
fi
mkdir -p build/ci-rdma/hcomm/src/hccp
printf '/* hccp */\n' > build/ci-rdma/hcomm/src/hccp/hccp_common.h
printf 'export PTO_HCCP_INCLUDE_DIR=%q\n' "$PWD/build/ci-rdma/hcomm/src/hccp" > build/ci-rdma/env.sh
"""
    )
    prep_script.chmod(0o755)

    tool_dir = tmp_path / "tools"
    tool_dir.mkdir()
    calls = tmp_path / "calls.jsonl"

    (tool_dir / "timeout").write_text(
        f"#!{sys.executable}\n"
        """import json, os, subprocess, sys
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps(["timeout", *sys.argv[1:]]) + "\\n")
args = sys.argv[1:]
idx = 0
while idx < len(args) and args[idx].startswith("-"):
    idx += 2 if args[idx] in ("-k", "--kill-after", "-s", "--signal") else 1
sys.exit(subprocess.run(args[idx + 1:], check=False).returncode)
"""
    )
    (tool_dir / "curl").write_text(
        f"#!{sys.executable}\n"
        """import json, os, shutil, sys
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps(["curl", *sys.argv[1:]]) + "\\n")
if os.environ.get("FAIL_ON_NETWORK") == "1":
    sys.exit(98)
out = sys.argv[sys.argv.index("-o") + 1]
shutil.copyfile(os.environ["FAKE_TARBALL"], out)
"""
    )
    (tool_dir / "sha256sum").write_text(
        f"#!{sys.executable}\n"
        """import hashlib, sys
if "-c" in sys.argv[1:]:
    sys.exit(0)
data = sys.stdin.buffer.read()
print(f"{hashlib.sha256(data).hexdigest()}  -")
"""
    )
    (tool_dir / "git").write_text(
        f"#!{sys.executable}\n"
        """import os, sys
if "rev-parse" in sys.argv and "HEAD" in sys.argv:
    print(os.environ["HCOMM_PIN"])
    sys.exit(0)
sys.exit(1)
"""
    )
    for tool in tool_dir.iterdir():
        tool.chmod(0o755)

    cache_root = tmp_path / "ci-cache"
    runner_temp_miss = tmp_path / "runner-temp-miss"
    runner_temp_miss.mkdir()
    github_env_miss = tmp_path / "github_env_miss"
    github_env_miss.write_text("")
    base_env = {
        "PATH": str(tool_dir) + os.pathsep + os.defpath,
        "PYPTO_SRC": str(pypto_src),
        "CI_CACHE_ROOT": str(cache_root),
        "RUNNER_TEMP": str(runner_temp_miss),
        "GITHUB_ENV": str(github_env_miss),
        "CALLS": str(calls),
        "FAKE_TARBALL": str(tarball),
        "HCOMM_PIN": hcomm_pin,
    }

    assert 'touch -c "$rdma_slot"' in PREPARE_RDMA["run"]
    assert 'touch "$rdma_slot"' not in PREPARE_RDMA["run"]

    # 1. Cache miss: prepares with `timeout -k`, downloads, stages privately, and publishes shared cache.
    miss = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", PREPARE_RDMA["run"]],
        env=base_env, capture_output=True, text=True, timeout=15,
    )
    assert miss.returncode == 0, miss.stdout + miss.stderr
    slot = cache_root / "ci-rdma" / f"rdma-{hcomm_pin}-{expected_id}"
    assert (slot / ".ok").is_file()
    assert (slot / "hccp/hccp_common.h").is_file()
    assert (slot / "include/infiniband/verbs.h").is_file()
    assert (slot / "include/infiniband/ib_user_ioctl_verbs.h").is_file()
    assert (slot / "include/rdma/ib_user_verbs.h").is_file()
    assert not (runtime_dir / "build/ci-rdma").exists()

    # Published slot must be traversable/readable across CI users (not mktemp's 0700)
    # and never world-writable.
    cache_mode = stat.S_IMODE((cache_root / "ci-rdma").stat().st_mode) & 0o777
    slot_mode = stat.S_IMODE(slot.stat().st_mode) & 0o777
    header_mode = stat.S_IMODE((slot / "hccp/hccp_common.h").stat().st_mode) & 0o777
    assert cache_mode & 0o002 == 0, oct(cache_mode)
    assert slot_mode == 0o775, oct(slot_mode)
    assert header_mode & 0o004 != 0 and header_mode & 0o002 == 0, oct(header_mode)

    job_rdma_miss = runner_temp_miss / "ci-rdma"
    miss_env = _parse_github_env(github_env_miss)
    assert miss_env == {
        "PTO_HCCP_INCLUDE_DIR": str(job_rdma_miss / "hccp"),
        "CMAKE_INCLUDE_PATH": str(job_rdma_miss / "include"),
        "SIMPLER_RDMA_ID": expected_id,
    }
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    timeout_calls = [call for call in recorded if call[0] == "timeout"]
    assert timeout_calls == [["timeout", "-k", "10", "420", "bash", "tools/ci/prepare_a2a3_rdma.sh"]]

    # 2. Cache hit: copies into per-job dir without network; concurrent pruning of slot keeps job headers intact.
    calls.unlink()
    runner_temp_hit = tmp_path / "runner-temp-hit"
    runner_temp_hit.mkdir()
    github_env_hit = tmp_path / "github_env_hit"
    github_env_hit.write_text("")
    hit = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", PREPARE_RDMA["run"]],
        env={
            **base_env,
            "RUNNER_TEMP": str(runner_temp_hit),
            "GITHUB_ENV": str(github_env_hit),
            "FAIL_ON_NETWORK": "1",
        },
        capture_output=True, text=True, timeout=15,
    )
    assert hit.returncode == 0, hit.stdout + hit.stderr
    assert not calls.exists()
    job_rdma_hit = runner_temp_hit / "ci-rdma"
    hit_env = _parse_github_env(github_env_hit)
    assert hit_env == {
        "PTO_HCCP_INCLUDE_DIR": str(job_rdma_hit / "hccp"),
        "CMAKE_INCLUDE_PATH": str(job_rdma_hit / "include"),
        "SIMPLER_RDMA_ID": expected_id,
    }
    shutil.rmtree(slot)
    assert (Path(hit_env["PTO_HCCP_INCLUDE_DIR"]) / "hccp_common.h").is_file()
    assert (Path(hit_env["CMAKE_INCLUDE_PATH"]) / "infiniband/verbs.h").is_file()

    # 3. Degraded cache (CI_CACHE_ROOT unset): still stages into RUNNER_TEMP outside runtime/build.
    runner_temp_local = tmp_path / "runner-temp-local"
    runner_temp_local.mkdir()
    github_env_local = tmp_path / "github_env_local"
    github_env_local.write_text("")
    local_env = {k: v for k, v in base_env.items() if k != "CI_CACHE_ROOT"}
    local_env["RUNNER_TEMP"] = str(runner_temp_local)
    local_env["GITHUB_ENV"] = str(github_env_local)
    local = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", PREPARE_RDMA["run"]],
        env=local_env, capture_output=True, text=True, timeout=15,
    )
    assert local.returncode == 0, local.stdout + local.stderr
    assert not (runtime_dir / "build/ci-rdma").exists()
    job_rdma_local = runner_temp_local / "ci-rdma"
    assert _parse_github_env(github_env_local) == {
        "PTO_HCCP_INCLUDE_DIR": str(job_rdma_local / "hccp"),
        "CMAKE_INCLUDE_PATH": str(job_rdma_local / "include"),
        "SIMPLER_RDMA_ID": expected_id,
    }

    # 4. Older PyPTO ref without prepare_a2a3_rdma.sh exits cleanly without writing GITHUB_ENV.
    prep_script.unlink()
    github_env_skip = tmp_path / "github_env_skip"
    github_env_skip.write_text("")
    skip = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", PREPARE_RDMA["run"]],
        env={**base_env, "GITHUB_ENV": str(github_env_skip), "FAIL_ON_NETWORK": "1"},
        capture_output=True, text=True, timeout=15,
    )
    assert skip.returncode == 0, skip.stdout + skip.stderr
    assert github_env_skip.read_text() == ""
