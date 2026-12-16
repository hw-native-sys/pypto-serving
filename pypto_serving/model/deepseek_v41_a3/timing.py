# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lightweight Host vs Model/Device step timing tracker for DeepSeek V4.1 A3."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


class A3StepTimingTracker:
    """Record per-step Host vs Device/Model wall-clock breakdowns to optional JSONL."""

    def __init__(self, *, role: str = "mixed", log_path: str | Path | None = None):
        env_path = os.environ.get("PYPTO_A3_TIMING_LOG")
        resolved = log_path if log_path is not None else env_path
        self.role = role
        self.pid = os.getpid()
        self.path: Path | None = None
        if resolved:
            p = Path(resolved).expanduser()
            if p.suffix == ".jsonl":
                self.path = p.with_name(f"{p.stem}.{self.pid}.jsonl")
            else:
                p.mkdir(parents=True, exist_ok=True)
                self.path = p / f"a3-timing-{role}.{self.pid}.jsonl"
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = self.path.open("a", encoding="utf-8") if self.path is not None else None
        self._step_id = 0
        self._t0 = time.perf_counter()

    def now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def record(self, phase: str, **fields: Any) -> None:
        if self._file is None:
            return
        with self._lock:
            if self._file is None:
                return
            self._step_id += 1
            entry = {
                "step_id": self._step_id,
                "role": self.role,
                "pid": self.pid,
                "phase": phase,
                **fields,
            }
            line = json.dumps(entry, separators=(",", ":")) + "\n"
            try:
                # Buffer writes to avoid per-step flush I/O overhead on the serving hot path;
                # close() flushes remaining buffered records cleanly.
                self._file.write(line)
            except OSError as exc:
                logger.warning("Disabling A3 timing sink %s after I/O error: %s", self.path, exc)
                try:
                    self._file.close()
                except OSError:
                    pass
                self._file = None

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.flush()
                    self._file.close()
                except OSError as exc:
                    logger.warning("Ignoring A3 timing sink close error for %s: %s", self.path, exc)
                finally:
                    self._file = None
