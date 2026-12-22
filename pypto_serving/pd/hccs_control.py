# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Authenticate Fabric handle exchange and confirm unmap before dropping D leases."""

import asyncio
import logging
import os
from pathlib import Path
import ssl

from .protocol import receive, send

logger = logging.getLogger(__name__)


def _context(directory, server):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=directory / "ca.pem")
    ctx.load_cert_chain(directory / "cert.pem", directory / "key.pem")
    return ctx


class FabricPeers:
    """The D registry is a capability. Only configured, authenticated peers may receive it."""

    def __init__(self, service):
        root = os.environ.get("PYPTO_PD_HCCS_TLS_DIR")
        if not root:
            raise ValueError("HCCS requires PYPTO_PD_HCCS_TLS_DIR")
        self.service = service
        self.client = _context(Path(root), False)
        self.server = _context(Path(root), True)
        self.peers = set()

    def authenticate(self, peer, writer):
        endpoint = self.service.config.endpoint(peer.role, peer.node_id)
        names = writer.get_extra_info("peercert")["subjectAltName"]
        if not any(kind in ("DNS", "IP Address") and host == endpoint.host for kind, host in names):
            raise ValueError("HCCS certificate does not match configured peer")

    def installed(self, peer):
        # A successful install on P also retired any previous D generation.
        self.peers = {key for key in self.peers if key[0] != peer.node_id}
        self.peers.add(peer.key)

    async def detach(self, peer, target):
        service = self.service
        if tuple(target) != service.node.key:
            raise ValueError("stale HCCS detach target")
        if service.role == "prefill":
            # D is stopping independently. Retire the named generation under
            # the worker lock, without touching another D or a newer boot.
            await service.worker("detach", peer.key)
        self.peers.discard(peer.key)
        if not any(key[0] == peer.node_id for key in self.peers):
            service.verified_peers.discard(peer.node_id)

    async def _notify(self, key):
        service = self.service
        role = "decode" if service.role == "prefill" else "prefill"
        endpoint = service.config.endpoint(role, key[0])
        reader, writer = await asyncio.open_connection(endpoint.host, endpoint.control_port, ssl=self.client)
        try:
            await send(writer, dict(node=service.node, detach=key))
            if tuple((await receive(reader))["detached"]) != key:
                raise ValueError("stale HCCS detach acknowledgement")
            self.peers.discard(key)
        finally:
            writer.close()

    async def close(self):
        # P notifies D only after all local owners have unmapped. D must hear
        # that confirmation (or request it here) before releasing its exports.
        for key in tuple(self.peers):
            if key not in self.peers:
                continue
            try:
                await asyncio.wait_for(self._notify(key), self.service.config.handoff_timeout)
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError):
                if key not in self.peers:  # Simultaneous shutdown completed via the inbound path.
                    continue
                if self.service.role == "decode":
                    raise RuntimeError("cannot release Fabric exports without Prefill unmap confirmation")
                logger.warning("Prefill unmapped Fabric buffers but could not notify Decode %s", key[0])
