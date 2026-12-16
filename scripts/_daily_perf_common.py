# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared helpers for daily serving performance benchmark scripts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAMES = ("torch", "pypto", "simpler", "ptoas")
MODEL_ASSET_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def task_devices(counts: tuple[int, ...] = (16,)) -> tuple[int, ...]:
    raw = os.environ.get("TASK_DEVICE", "")
    try:
        devices = tuple(int(item) for item in raw.split(","))
    except ValueError as exc:
        raise ValueError(f"TASK_DEVICE must contain device IDs, got {raw!r}") from exc
    if len(devices) not in counts or len(set(devices)) != len(devices) or any(device < 0 for device in devices):
        raise ValueError(f"TASK_DEVICE requires a distinct device count in {counts}, got {raw!r}")
    return devices


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * percent) - 1)]


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def safe_revision(path: Path | str | None) -> str:
    if not path:
        return "unavailable"
    resolved = Path(path)
    if not resolved.exists():
        return "unavailable"
    try:
        return revision(resolved)
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def collect_runtime_metadata(
    model_dir: Path,
    *,
    prepacked_weights: str | None = None,
) -> dict[str, object]:
    package_versions: dict[str, str] = {}
    for package in PACKAGE_NAMES:
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = "unavailable"

    cann_root = os.environ.get("CANN_ROOT")
    cann_version_info: str | None = None
    if cann_root:
        for candidate in (Path(cann_root) / "version.info", Path(cann_root).parent / "version.info"):
            if candidate.is_file():
                cann_version_info = candidate.read_text(encoding="utf-8").strip()
                break

    model_asset_sha256 = {
        name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
        for name in MODEL_ASSET_FILES
        if (model_dir / name).is_file()
    }
    return {
        "python_version": sys.version,
        "package_versions": package_versions,
        "cann_root": cann_root or "unavailable",
        "cann_version_info": cann_version_info,
        "model_asset_sha256": model_asset_sha256,
        "prepacked_weights": prepacked_weights,
    }
