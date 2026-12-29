# Repository Guidelines

## Project Layout

PyPTO Serving is a local inference stack for Qwen3-14B and DeepSeek V4
generation on Ascend NPUs. Installable runtime code lives under
`pypto_serving/`, with CLI entry
points in `pypto_serving/cli/`, serving orchestration in
`pypto_serving/serving/`, and model integrations in `pypto_serving/model/`.
Runnable scripts and configuration stay under `examples/`. The `pypto-lib/`
submodule provides kernel sources used by the NPU executors. Unit and lint tests
live under `tests/`.

## Skills

Repository-local agent skills are stored canonically in `.agents/skills/`.
The `.claude/skills` and `.codex/skills` paths are symlinks to
`../.agents/skills`, so Claude-compatible and Codex-compatible tooling can use
the same skill definitions without duplicate files. When adding or updating a
skill, edit `.agents/skills/<skill-name>/SKILL.md`.

Shared portable skills (Git, PR, issue, taskboard, and profiling workflows)
are published as plugins from `hw-native-sys/pypto-skills`; they are not
vendored into this repository. Install the plugins needed for the current
agent and scenario.

Codex:

```bash
codex plugin marketplace add hw-native-sys/pypto-skills
codex plugin add pypto-developer@pypto-skills
codex plugin add pypto-user@pypto-skills
```

Claude Code:

```bash
claude plugin marketplace add hw-native-sys/pypto-skills
claude plugin install pypto-developer@pypto-skills
claude plugin install pypto-user@pypto-skills
```

Prefer repository-local skills for serving-specific workflows; use the
installed `pypto-developer` or `pypto-user` plugin skills for shared
cross-repository workflows.

## Development Commands

Initialize submodules after cloning:

```bash
git submodule update --init --recursive
python -m pip install --no-deps -e .
```

Run the main unit tests:

```bash
python -m pytest tests/unit
```

Run lint checks used by pre-commit:

```bash
python tests/lint/check_headers.py
python tests/lint/check_english_only.py
ruff check --config ruff.toml .
```

## Style And CI

Use Python 3.10-compatible code. Ruff is configured in `ruff.toml` with line
length 110, `target-version = "py310"`, `F` checks enabled, and `F841` ignored.
GitHub CI runs pre-commit plus the CLI and batching unit tests. Keep generated
artifacts such as `build_output/`, caches, and compiled files out of commits.

## Documentation

Keep model-specific deployment instructions (launch commands, topologies,
checkpoints, and per-model constraints) in the corresponding guide under
`docs/models/`. Keep feature guides under `docs/user-guide/` focused on
shared mechanisms, configuration, and lifecycle, linking to `docs/models/` for
per-model setup.

Avoid introducing new environment variables unless necessary; prefer CLI flags
or existing configuration fields. When adding or changing an operator-facing
environment variable, update `docs/cli-reference/environment-variables.md` in
the same PR.

## NPU Verification

Device verification usually runs through `task-submit`. Preserve the runtime
environment variables used by the examples unless the task explicitly changes
them:

```bash
task-submit --device auto --max-time 0 --run \
  "PTO2_RING_HEAP=536870912 PTO2_RING_TASK_WINDOW=131072 PTO2_RING_DEP_POOL=131072 \
  pypto-serving --model /data/linyifan/models/Qwen3-14B \
    --prompt 'Huawei is' \
    --platform a2a3 \
    --max-model-len 512 \
    --generate-config '{\"max_new_tokens\": 5}'"
```

Use `--profile` for timing reports.
