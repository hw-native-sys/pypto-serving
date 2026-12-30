# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep Fabric allocation ownership in the compute rank and route writes to the P data process."""

import logging
import os

from pypto_serving.tools.observe import record

from .a5_fabric import FabricDataProcess, FabricStore
from .hccs import FabricExportOwner
from .transfer import Region, TransferError

logger = logging.getLogger(__name__)


class A5Owner(FabricExportOwner):
    """Lend compute buffers to PD independently of the local offload consumer."""

    alignment = FabricStore.alignment

    def __init__(self, settings, rank):
        super().__init__(settings.boot, rank)
        self.settings = settings
        self.local_regions = []
        self.data = None

    def start(self, device):
        super().start(device)
        if self.settings.role == "prefill":
            self.data = FabricDataProcess(self.rank, device, self.settings.handoff_timeout)
            record(logger, "transfer.fabric.ready", rank=self.rank, device=device,
                   allocation_pid=os.getpid(), executor_pid=self.data.process.pid)

    def register(self, runtime, tensor, name):
        region = super().register(runtime, tensor, name)
        if self.data is None:
            return region
        # Keep P's handles local. The peer only sees a consistent sender identity.
        self.local_regions.append(region)
        return Region(self.boot, self.rank, name, region.extent, {"data_pid": self.data.pid})

    def call(self, operation, **payload):
        if operation == "prepare":
            if self.data is not None:
                self.data.channel.call("prepare", regions=tuple(self.local_regions))
            return
        if operation == "install":
            if self.data is None:
                validate_sender_pids(payload["regions"])
            else:
                self.data.channel.call("install", regions=payload["regions"])
            return
        if operation == "detach":
            if self.data is not None:
                self.data.channel.call("detach", peer=payload["peer"])
            return
        if operation == "write":
            observation = payload["observation"]
            copies = payload["copies"]
            try:
                result = self.data.channel.call("write", peer=payload["peer"], copies=copies)
            except TransferError as exc:
                record(logger, "transfer.write_error", **observation, error=str(exc), uncertain=exc.uncertain)
                raise
            record(logger, "transfer.write", **observation, bytes=sum(copy.length for copy in copies), **result)
            return result
        raise ValueError(f"unsupported A5 rank operation {operation!r}")

    def release(self):
        if self.data is not None and not self.data.stop_acknowledged:
            self.data.channel.call("release")
        super().release()
        self.local_regions.clear()

    def close(self, *, startup_failed=False):
        super().close(startup_failed=startup_failed)
        if self.data is not None:
            self.data.close(startup_failed=startup_failed)
            self.data = None


def validate_sender_pids(regions):
    pids = {}
    for region in regions:
        pid = region.handle.get("data_pid")
        if (type(pid) is not int or not 0 < pid < 1 << 31
                or pids.setdefault(region.rank, pid) != pid):
            raise ValueError("inconsistent Fabric sender process identity")
