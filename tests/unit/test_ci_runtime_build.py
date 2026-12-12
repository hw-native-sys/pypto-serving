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
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/setup-ci-job/action.yml").read_text())
BUILD = next(step for step in ACTION["runs"]["steps"]
             if step.get("name") == "Build and install pypto and simpler")
CHECK = next(step for step in ACTION["runs"]["steps"]
             if step.get("name") == "Check runner config and derive cache paths")
EXPECTED = {
    ("ci.yml", "unit-tests"): "a2a3",
    ("ci.yml", "v41-a5-smoke"): "a5",
    ("daily_ci.yml", "dspark-performance"): "a2a3",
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


def test_sync_pypto_source_cleans_stale_git_locks(tmp_path):
    """Cached pypto sync recovers from stale .git/*.lock files left by cancelled jobs."""
    sync_step = next(
        step for step in ACTION["runs"]["steps"]
        if step.get("name") == "Resolve toolchain + sync pypto source"
    )
    real_git = shutil.which("git")
    assert real_git is not None

    # Create a minimal local upstream repo matching the files setup-ci-job reads.
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    arch = platform.machine()
    (upstream / "toolchain").mkdir()
    (upstream / "toolchain" / "versions.env").write_text(
        f"PTOAS_VERSION=v0.80\nPTOAS_SHA256_{arch.upper()}=deadbeef\n"
    )
    (upstream / "runtime").mkdir()
    (upstream / "runtime" / "pto_isa.pin").write_text("0123456789abcdef\n")
    git_env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path / "home"),
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    (tmp_path / "home").mkdir()
    subprocess.run([real_git, "init", "-q", str(upstream)], check=True, env=git_env)
    subprocess.run([real_git, "-C", str(upstream), "add", "."], check=True, env=git_env)
    subprocess.run([real_git, "-C", str(upstream), "commit", "-q", "-m", "init"], check=True, env=git_env)
    commit_sha = subprocess.check_output(
        [real_git, "-C", str(upstream), "rev-parse", "HEAD"], text=True, env=git_env,
    ).strip()

    # Pre-seed a cached PYPTO_SRC repo with stale lock files (the exact failure mode
    # when a previous runner job was cancelled mid-fetch).
    pypto_src = tmp_path / "pypto-cache"
    subprocess.run([real_git, "init", "-q", str(pypto_src)], check=True, env=git_env)
    subprocess.run(
        [real_git, "-C", str(pypto_src), "remote", "add", "origin", f"file://{upstream}"],
        check=True, env=git_env,
    )
    (pypto_src / ".git" / "shallow.lock").write_text("")
    (pypto_src / ".git" / "index.lock").write_text("")
    (pypto_src / ".git" / "modules" / "runtime").mkdir(parents=True)
    (pypto_src / ".git" / "modules" / "runtime" / "shallow.lock").write_text("")

    # Wrapper rewrites the GitHub URL to our local upstream while invoking the real git binary.
    tools = tmp_path / "tools"
    tools.mkdir()
    git_wrapper = tools / "git"
    git_wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "args = [f'file://{os.environ[\"LOCAL_UPSTREAM\"]}' if a == 'https://github.com/test/pypto.git' else a "
        "for a in sys.argv[1:]]\n"
        f"os.execv({real_git!r}, [{real_git!r}, *args])\n"
    )
    git_wrapper.chmod(0o755)
    sleep_noop = tools / "sleep"
    sleep_noop.write_text("#!/bin/sh\nexit 0\n")
    sleep_noop.chmod(0o755)

    gh_env = tmp_path / "github_env"
    gh_env.write_text("")
    env = {
        "PATH": str(tools) + os.pathsep + os.defpath,
        "HOME": str(tmp_path / "home"),
        "LOCAL_UPSTREAM": str(upstream),
        "PYPTO_SRC": str(pypto_src),
        "PYPTO_REPOSITORY": "test/pypto",
        "PYPTO_REVISION": commit_sha,
        "GITHUB_ENV": str(gh_env),
    }
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", sync_step["run"]],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (pypto_src / ".git" / "shallow.lock").exists()
    assert not (pypto_src / ".git" / "index.lock").exists()
    assert not (pypto_src / ".git" / "modules" / "runtime" / "shallow.lock").exists()
    assert "PTOAS_VERSION=v0.80" in gh_env.read_text()
    assert "PTO_ISA_COMMIT=0123456789abcdef" in gh_env.read_text()
