# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Process-level teardown for an operator-stopped PD model node."""

import asyncio
from collections import defaultdict
from contextlib import suppress
import ctypes
import logging
from multiprocessing import resource_tracker
import os
from pathlib import Path
import signal
from threading import Thread
import time

logger = logging.getLogger(__name__)
PR_SET_CHILD_SUBREAPER = 36
# Driver teardown on a fully loaded node can outlast the first 30 seconds.
PD_WORKER_REAP_TIMEOUT_SECONDS = 90.0
PD_TRACKER_STOP_TIMEOUT_SECONDS = 30.0


def adopt_orphan_workers():
    """Keep reparented SDK children inside this CLI process's ownership."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise ValueError("Mooncake transfer processes require Linux Python with pidfd support")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def _identity(pid):
    with suppress(FileNotFoundError, ProcessLookupError, PermissionError):
        fields = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(") ", 1)[1].split()
        return int(fields[1]), int(fields[19]), fields[0]
    return None


def _workers():
    children = defaultdict(list)
    for path in Path("/proc").iterdir():
        if path.name.isdecimal() and (identity := _identity(int(path.name))) is not None:
            parent, start, state = identity
            children[parent].append((int(path.name), start, state))
    # Let multiprocessing unlink its shared memory and semaphores when the
    # CLI and all owners close their tracker fds.
    tracker = resource_tracker._resource_tracker._pid
    parents = [os.getpid()]
    for parent in parents:
        for pid, start, state in children[parent]:
            if pid != tracker:
                parents.append(pid)
                yield pid, start, state


def _kill_workers():
    deadline = time.monotonic() + PD_WORKER_REAP_TIMEOUT_SECONDS
    signalled = set()
    while workers := tuple(_workers()):
        for pid, start, state in workers:
            if state == "Z":
                with suppress(ChildProcessError):
                    os.waitpid(pid, os.WNOHANG)
                continue
            if (pid, start) in signalled:
                continue
            with suppress(ProcessLookupError):
                fd = os.pidfd_open(pid)
                try:
                    identity = _identity(pid)
                    if identity is not None and identity[1] == start:
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                        signalled.add((pid, start))
                finally:
                    os.close(fd)
        if time.monotonic() >= deadline:
            remaining = [pid for pid, _, _ in _workers()]
            if remaining:
                raise RuntimeError(f"local PD workers did not exit: {remaining}")
            return
        time.sleep(.02)


def _stop_tracker():
    # os._exit bypasses interpreter cleanup. Close the last local writer
    # and reap our tracker before a container's PID 1 inherits it.
    tracker = resource_tracker._resource_tracker
    if tracker._pid is None:
        return
    stop = Thread(target=tracker._stop, daemon=True)
    stop.start()
    stop.join(PD_TRACKER_STOP_TIMEOUT_SECONDS)
    if stop.is_alive() or tracker._pid is not None:
        raise RuntimeError("local PD resource tracker did not exit")


def _exit_node(application):
    try:
        application.service.closing = True
        _kill_workers()
        if application.core is not None and application.core._cache_tiering is not None:
            application.core._cache_tiering.release_storage()
        _stop_tracker()
        logger.info("PD signal stop complete with local workers and DDR backing retired")
    except Exception:
        logger.exception("PD signal stop incomplete")
        os._exit(1)
    # Request tasks and blocked executor threads belong to this exiting node.
    os._exit(0)


def serve(application, host, port, *, access_log=False):
    import uvicorn
    from pypto_serving.serving.utils.env import graceful_shutdown_timeout_seconds

    if application.config.provider != "mooncake":
        return uvicorn.run(application.app, host=host, port=port, access_log=access_log)
    timeout = max(1, round(graceful_shutdown_timeout_seconds()))

    class NodeServer(uvicorn.Server):
        forcing = False

        def handle_exit(self, sig, frame):
            loop = asyncio.get_running_loop()
            if sig == signal.SIGTERM and not self.should_exit and not self.forcing:
                # Let Uvicorn drain HTTP and run lifespan, including Service.close().
                # Its own graceful timeout does not cover lifespan shutdown.
                self.should_exit = True
                loop.call_later(timeout, self.force_stop)
            else:
                loop.call_soon_threadsafe(self.force_stop)

        def force_stop(self):
            if not self.forcing:
                self.forcing = True
                _exit_node(application)

    config = uvicorn.Config(application.app, host=host, port=port, access_log=access_log,
                            timeout_graceful_shutdown=timeout)
    server = NodeServer(config)
    try:
        server.run()
    finally:
        if server.should_exit and application.engine_started:
            # Startup interrupted or lifespan teardown refused.
            server.force_stop()
