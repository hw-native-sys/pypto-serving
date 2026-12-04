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
    assert re.fullmatch(r"\$\{\{ inputs.pypto-revision \|\| '[a-f0-9]{40}' \}\}", setup["pypto-revision"])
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
        ["bash", str(ROOT / ".github/scripts/qwen-accuracy-guard.sh"), str(diagnostics)],
        env={"PATH": str(tools) + os.pathsep + os.defpath, "CALLS": str(calls)},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == test_status, result.stdout + result.stderr
    for phase in ("before", "after"):
        assert "memory-snapshot" in (diagnostics / f"npu-{phase}.txt").read_text()
    args = calls.read_text().splitlines()
    assert "tests/test_qwen3_accuracy.py" in args
    assert f"--basetemp={diagnostics}/pytest" in args
    assert (diagnostics / "ascend").is_dir()


@pytest.mark.parametrize("ci_job,guard_name", [
    ("unit-tests", "Run DSpark HTTP guard (K=7, one 8-card server)"),
    ("v41-a5-smoke", "Run V4.1 DSpark HTTP guard (K=5, one 4-card server)"),
])
def test_dspark_guards_use_the_validated_model_abi(ci_job, guard_name):
    # A Qwen dependency roll must not silently replace either DSpark model ABI.
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = workflow["jobs"][ci_job]["steps"]
    checkout = next(step for step in steps if step["name"] == "Checkout validated DSpark kernels")
    assert checkout["with"]["ref"] == "37cfe40d7f6490081f02ea0dec24b6e660e5d013"
    assert checkout["with"]["path"] == "dspark-lib"
    guard = next(step for step in steps if step["name"] == guard_name)
    assert steps.index(checkout) < steps.index(guard)
    assert '"$GITHUB_WORKSPACE/dspark-lib"' in guard["run"]
    assert "PYPTO_LIB_ROOT=$dspark_lib_root" in guard["run"]
    for step in steps:
        if step.get("name", "").startswith("Run Qwen3"):
            assert "dspark-lib" not in step["run"]


def test_torch_install_prefers_nju_mirror_with_official_cpu_fallback(tmp_path):
    tool_dir = tmp_path / "tools"
    tool_dir.mkdir()
    calls = tmp_path / "calls.jsonl"
    leaf = f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps([name, *sys.argv[1:]]) + "\\n")
if name == "uv" and "https://mirrors.nju.edu.cn/pytorch/whl/cpu" in sys.argv:
    sys.exit(1)
'''
    for name in ("uv", "python", "rm", "sleep"):
        tool = tool_dir / name
        tool.write_text(leaf)
        tool.chmod(0o755)
    (tmp_path / "activate.sh").write_text("")
    env = {
        "PATH": str(tool_dir) + os.pathsep + os.defpath,
        "CALLS": str(calls),
        "PYPTO_SRC": str(tmp_path / "pypto"),
        "PYPTO_USE_UV": "true",
        "RUNTIME_PLATFORM": "a5",
    }
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", BUILD["run"]],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in calls.read_text().splitlines()]
    torch_calls = [c for c in records if c[:3] == ["uv", "pip", "install"] and "torch==2.10.0" in c]
    assert torch_calls == [
        ["uv", "pip", "install", "torch==2.10.0", "--index-url", "https://mirrors.nju.edu.cn/pytorch/whl/cpu"],
        ["uv", "pip", "install", "torch==2.10.0", "--index-url", "https://mirrors.nju.edu.cn/pytorch/whl/cpu"],
        ["uv", "pip", "install", "torch==2.10.0", "--index-url", "https://mirrors.nju.edu.cn/pytorch/whl/cpu"],
        ["uv", "pip", "install", "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cpu"],
    ]


def test_uv_wheel_cache_builds_once_then_reuses_and_isolates_platforms(tmp_path):
    pypto_src = tmp_path / "pypto-src"
    runtime_src = pypto_src / "runtime"
    runtime_src.mkdir(parents=True)
    for repo in (pypto_src, runtime_src):
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "ci@test.local"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
        (repo / "README.md").write_text(repo.name)
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    tool_dir = tmp_path / "tools"
    tool_dir.mkdir()
    uv_stub = f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps(["uv", *sys.argv[1:]]) + "\\n")
if sys.argv[1:3] == ["build", "--help"]:
    print("  --no-build-isolation")
    sys.exit(0)
if sys.argv[1:3] == ["build", "--wheel"]:
    out_dir = Path(sys.argv[sys.argv.index("--out-dir") + 1])
    src = Path(sys.argv[-1])
    pkg = "simpler" if src.name == "runtime" else "pypto"
    (out_dir / f"{pkg}-0.1.0-cp310-cp310-linux_aarch64.whl").write_text("wheel")
'''
    (tool_dir / "uv").write_text(uv_stub)
    (tool_dir / "uv").chmod(0o755)
    python_stub = f"#!{sys.executable}\n" + '''import sys
if len(sys.argv) >= 3 and sys.argv[1] == "-c" and "EXT_SUFFIX" in sys.argv[2]:
    print("cpython-310-aarch64-linux-gnu")
elif len(sys.argv) >= 2 and sys.argv[1] == "-":
    print("cmake==3.31 nanobind==2.5 ninja==1.11 scikit-build-core==0.10")
'''
    (tool_dir / "python").write_text(python_stub)
    (tool_dir / "python").chmod(0o755)

    cache_root = tmp_path / "ci-cache"
    cache_root.mkdir()
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    (tmp_path / "activate.sh").write_text("")

    def run_once(platform_name: str, run_id: str):
        calls = tmp_path / f"calls-{run_id}.jsonl"
        env = {
            "PATH": str(tool_dir) + os.pathsep + os.defpath,
            "CALLS": str(calls),
            "CI_CACHE_ROOT": str(cache_root),
            "RUNNER_TEMP": str(runner_temp),
            "PYPTO_SRC": str(pypto_src),
            "PYPTO_USE_UV": "true",
            "PYPTO_TOOLCHAIN": "/opt/pypto/toolchain/v1",
            "PTO_ISA_COMMIT": "deadbeef",
            "RUNTIME_PLATFORM": platform_name,
        }
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", BUILD["run"]],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        records = [json.loads(line) for line in calls.read_text().splitlines()]
        builds = [c for c in records if c[:3] == ["uv", "build", "--wheel"]]
        wheel_installs = [c for c in records if c[:3] == ["uv", "pip", "install"] and any("@ file://" in a for a in c)]
        return builds, wheel_installs

    builds_a5_1, installs_a5_1 = run_once("a5", "a5-1")
    assert len(builds_a5_1) == 2
    assert any("build.targets=build_package_a5" in c for c in builds_a5_1)
    assert len(installs_a5_1) == 2

    builds_a5_2, installs_a5_2 = run_once("a5", "a5-2")
    assert builds_a5_2 == []
    assert len(installs_a5_2) == 2

    builds_a2a3, installs_a2a3 = run_once("a2a3", "a2a3-1")
    assert len(builds_a2a3) == 1
    assert builds_a2a3[0][-1] == str(runtime_src)
    assert "build.targets=build_package_a2a3" in builds_a2a3[0]
    assert len(installs_a2a3) == 2
