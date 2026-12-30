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
    assert ci_job in jobs
    job = jobs[ci_job]
    assert "name" not in job and "uses" not in job
    for aux_name, aux_job in jobs.items():
        if aux_name not in {"unit-tests", "v41-a5-smoke"}:
            assert "inputs.platform == ''" in str(aux_job.get("if", ""))
    job_if = str(job.get("if", ""))
    assert f"inputs.platform == '{platform}'" in job_if
    assert "inputs.platform == ''" in job_if
    if "changes" in job.get("needs", []):
        assert "!cancelled()" in job_if
        assert "needs.changes.outputs.docs_only != 'true'" in job_if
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


def test_daily_v41_a5_resolves_pypto_pin_from_v41_smoke(tmp_path):
    smoke_rev = CALLERS[("ci.yml", "v41-a5-smoke")]["with"]["pypto-revision"]
    match = re.fullmatch(
        r"\$\{\{ inputs\.pypto-revision \|\| '(HEAD|[a-f0-9]{40})' \}\}",
        smoke_rev,
    )
    assert match is not None
    expected_rev = match.group(1)

    workflow = yaml.safe_load((ROOT / ".github/workflows/daily_v41_a5.yml").read_text())
    steps = workflow["jobs"]["v41-performance"]["steps"]
    checkout = next(
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    )
    sparse_paths = set(checkout["with"]["sparse-checkout"].split())
    assert {".github/actions", ".github/workflows"} <= sparse_paths

    pin_step = next(step for step in steps if step.get("id") == "pypto-pin")
    daily_rev = CALLERS[("daily_v41_a5.yml", "v41-performance")]["with"]["pypto-revision"]
    assert daily_rev == "${{ steps.pypto-pin.outputs.pypto-revision }}"

    def run_pin(workspace):
        output_file = tmp_path / f"github_output_{workspace.name}"
        output_file.write_text("")
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", pin_step["run"]],
            env={
                "PATH": os.defpath,
                "GITHUB_WORKSPACE": str(workspace),
                "GITHUB_OUTPUT": str(output_file),
            },
            capture_output=True, text=True, timeout=15,
        )
        return result, output_file.read_text().splitlines()

    result, lines = run_pin(ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert lines == [f"pypto-revision={expected_rev}"]

    # Verify the parser isolates v41-a5-smoke from adjacent jobs and accepts HEAD.
    for smoke_pin in ("HEAD", "b" * 40):
        synth = tmp_path / f"synth_{smoke_pin}"
        workflows_dir = synth / ".github/workflows"
        workflows_dir.mkdir(parents=True)
        (workflows_dir / "ci.yml").write_text(
            "jobs:\n"
            "  unit-tests:\n"
            "    steps:\n"
            "      - uses: ./serving-ci/.github/actions/setup-ci-job\n"
            "        with:\n"
            f"          pypto-revision: ${{{{ inputs.pypto-revision || '{'a' * 40}' }}}}\n"
            "  v41-a5-smoke:\n"
            "    steps:\n"
            "      - uses: ./serving-ci/.github/actions/setup-ci-job\n"
            "        with:\n"
            f"          pypto-revision: ${{{{ inputs.pypto-revision || '{smoke_pin}' }}}}\n"
            "  other-job:\n"
            "    steps:\n"
            "      - uses: ./serving-ci/.github/actions/setup-ci-job\n"
            "        with:\n"
            f"          pypto-revision: ${{{{ inputs.pypto-revision || '{'c' * 40}' }}}}\n"
        )
        result, lines = run_pin(synth)
        assert result.returncode == 0, result.stdout + result.stderr
        assert lines == [f"pypto-revision={smoke_pin}"]

    # Missing pypto-revision in v41-a5-smoke must fail loudly rather than read another job.
    missing = tmp_path / "missing_pin"
    (missing / ".github/workflows").mkdir(parents=True)
    (missing / ".github/workflows/ci.yml").write_text(
        "jobs:\n"
        "  v41-a5-smoke:\n"
        "    steps:\n"
        "      - uses: ./serving-ci/.github/actions/setup-ci-job\n"
        "        with:\n"
        "          runtime-platform: a5\n"
        "  other-job:\n"
        "    steps:\n"
        "      - uses: ./serving-ci/.github/actions/setup-ci-job\n"
        "        with:\n"
        f"          pypto-revision: ${{{{ inputs.pypto-revision || '{'c' * 40}' }}}}\n"
    )
    result, lines = run_pin(missing)
    assert result.returncode != 0
    assert lines == []


@pytest.mark.parametrize(
    ("event_name", "pr_number", "changed_files", "gh_exit", "rows", "expected"),
    [
        ("pull_request", "1", "3", 0, ["docs/a.md\t", "mkdocs.yml\t", "AGENTS.md\t"], "true"),
        ("pull_request", "1", "1", 0, ["docs/new.md\tdocs/old.md"], "true"),
        ("pull_request", "1", "1", 0, ["docs/worker.md\tpypto_serving/worker.py"], "false"),
        ("pull_request", "1", "2", 0, ["docs/a.md\t", "pypto_serving/cli/main.py\t"], "false"),
        ("pull_request", "1", "1", 0, [".github/workflows/ci.yml\t"], "false"),
        ("pull_request", "1", "3001", 0, ["docs/a.md\t"], "false"),
        ("pull_request", "1", "2", 0, ["docs/a.md\t"], "false"),
        ("workflow_dispatch", "", "", 0, ["docs/a.md\t"], "false"),
        ("pull_request", "1", "1", 1, [], "false"),
    ],
)
def test_changes_job_classifies_docs_only_and_fails_open(
    tmp_path, event_name, pr_number, changed_files, gh_exit, rows, expected
):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    script = workflow["jobs"]["changes"]["steps"][0]["run"]
    tools = tmp_path / "tools"
    tools.mkdir()
    gh = tools / "gh"
    gh.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if os.environ['GH_EXIT'] != '0':\n"
        "    sys.exit(int(os.environ['GH_EXIT']))\n"
        "for line in os.environ['GH_ROWS'].splitlines():\n"
        "    if line:\n"
        "        print(line)\n"
    )
    gh.chmod(0o755)
    out = tmp_path / "github_output"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        env={
            "PATH": str(tools) + os.pathsep + os.defpath,
            "GITHUB_OUTPUT": str(out),
            "EVENT_NAME": event_name,
            "PR_NUMBER": pr_number,
            "CHANGED_FILES": changed_files,
            "REPO": "hw-native-sys/pypto-serving",
            "GH_EXIT": str(gh_exit),
            "GH_ROWS": "\n".join(rows),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert out.read_text().strip().splitlines() == [f"docs_only={expected}"]
