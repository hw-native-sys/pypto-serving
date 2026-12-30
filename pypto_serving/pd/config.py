# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Small deployment configuration; model and compute options remain Serving options."""

from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager
import logging
from pathlib import Path
import uuid

PROVIDERS = {
    "mooncake": ("pypto_serving.pd.transfer", "Mooncake"),
    "hccs": ("pypto_serving.pd.hccs", "HCCS"),
    "fabric_v2": ("pypto_serving.pd.a5_fabric", "FabricStore"),
}
DEFAULT_CAPACITY = 256
DEFAULT_PREFILL_HBM_ADMISSION_LIMIT = 8


def default_max_num_seqs(role):
    return {"prefill": 16, "decode": 72}[role]


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    node_id: str = ""
    control_port: int = 0
    transfer_hostname: str = ""

    def __post_init__(self):
        if not self.host or any(c in self.host for c in "/?#@"):
            raise ValueError("endpoint host must be a hostname or IP address")
        if type(self.control_port) is not int or not isinstance(self.transfer_hostname, str):
            raise ValueError("invalid control/transfer address")
        for port in (self.port, self.control_port or self.port + 10000):
            if type(port) is not int or not 0 < port < 65536:
                raise ValueError("endpoint port outside 1..65535")
        object.__setattr__(self, "node_id", self.node_id or f"{self.host}:{self.port}")
        object.__setattr__(self, "control_port", self.control_port or self.port + 10000)

    @property
    def url(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"


@dataclass(frozen=True)
class Config:
    prefill: tuple[Endpoint, ...]
    decode: tuple[Endpoint, ...]
    provider: str = "mooncake"
    policy: str = "round_robin"
    capacity: int = DEFAULT_CAPACITY
    handoff_timeout: float = 300.0
    request_timeout: float = 3600.0
    prefill_waiting_window: int = 5
    reservation_retry_position: int = 5
    decode_concurrency: int | None = None
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    log_enabled: bool = True
    log_root: str = "serving_log/pd_disag"
    decode_prefix_balance: bool = False
    prefill_inflight_limit: int | None = None
    prefill_hbm_admission_limit: int = DEFAULT_PREFILL_HBM_ADMISSION_LIMIT

    @property
    def http_connections(self):
        """Conservative generation/control budget; probes use their own pool."""
        p, d = len(self.prefill), len(self.decode)
        return self.capacity * (d * (p + d + 3) + p) + p + d

    def __post_init__(self):
        if type(self.decode_prefix_balance) is not bool:
            raise ValueError("decode_prefix_balance must be boolean")
        if self.provider not in PROVIDERS:
            raise ValueError(f"unsupported PD provider: {self.provider}")
        if self.policy != "round_robin":
            raise ValueError(f"unsupported PD policy: {self.policy}")
        nodes = self.prefill + self.decode
        if not self.prefill or not self.decode or len({n.node_id for n in nodes}) != len(nodes):
            raise ValueError("PD requires nonempty P/D pools with unique node IDs")
        if len({(n.host, n.port) for n in nodes}) != len(nodes):
            raise ValueError("node HTTP endpoints must be unique")
        if len({(n.host, n.control_port) for n in nodes}) != len(nodes):
            raise ValueError("node control endpoints must be unique")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be positive")
        if self.prefill_inflight_limit is not None and (
                type(self.prefill_inflight_limit) is not int or self.prefill_inflight_limit < 1):
            raise ValueError("prefill_inflight_limit must be a positive integer")
        if type(self.prefill_waiting_window) is not int or self.prefill_waiting_window < 1:
            raise ValueError("prefill_waiting_window must be a positive integer")
        if type(self.prefill_hbm_admission_limit) is not int or self.prefill_hbm_admission_limit < 1:
            raise ValueError("prefill_hbm_admission_limit must be a positive integer")
        if type(self.reservation_retry_position) is not int or self.reservation_retry_position < 1:
            raise ValueError("reservation_retry_position must be a positive integer")
        if self.decode_concurrency is not None and (
                type(self.decode_concurrency) is not int or self.decode_concurrency < 1):
            raise ValueError("decode_concurrency must be a positive integer")
        if not 0 < self.handoff_timeout <= self.request_timeout < float("inf"):
            raise ValueError("timeouts must be finite and request >= handoff > 0")
        if not self.run_id or Path(self.run_id).name != self.run_id or self.run_id in (".", ".."):
            raise ValueError("run_id must be one path component")

    @classmethod
    def load(cls, path):
        from pypto_serving.router.config import load_router_config

        return cls.from_router(load_router_config(path))

    @classmethod
    def from_router(cls, config):
        if not config.is_pd:
            raise ValueError("PD requires prefill/decode replicas")
        runtime = config.pd_options if config.pd_options is not None else {}
        logs = config.observability if config.observability is not None else {}
        if not isinstance(runtime, dict) or set(runtime) - {
                "provider", "policy", "capacity", "handoff_timeout", "request_timeout", "run_id",
                "prefill_waiting_window", "prefill_inflight_limit", "prefill_hbm_admission_limit",
                "reservation_retry_position",
                "decode_prefix_balance", "decode_concurrency"}:
            raise ValueError("invalid PD options")
        if not isinstance(logs, dict):
            raise ValueError("invalid observability options")
        if set(logs) - {"enabled", "root"} or type(logs.get("enabled", True)) is not bool:
            raise ValueError("invalid observability options")
        try:
            endpoints = {role: tuple(Endpoint(r.host, r.port, r.name, r.control_port, r.transfer_hostname)
                                    for r in config.replicas if r.role == role)
                         for role in ("prefill", "decode")}
            return cls(**runtime, **endpoints,
                log_enabled=logs.get("enabled", True), log_root=logs.get("root", "serving_log/pd_disag"),
            )
        except (TypeError, KeyError) as exc:
            raise ValueError(f"invalid PD configuration: {exc}") from exc

    def endpoint(self, role, node_id=None):
        if role not in ("prefill", "decode"):
            raise ValueError("role must be prefill or decode")
        nodes = getattr(self, role)
        selected = [n for n in nodes if node_id is None or n.node_id == node_id]
        if len(selected) != 1:
            raise ValueError("select one configured node with --pd-node-id")
        return selected[0]


@contextmanager
def log_context(config, role, node_id="router"):
    handler = None
    logger = logging.getLogger("pypto_serving.pd")
    if config.log_enabled:
        role = {"prefill": "p", "decode": "d"}.get(role, role)
        directory = Path(config.log_root) / config.run_id / role
        directory.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(directory / (uuid.uuid5(uuid.NAMESPACE_URL, node_id).hex[:12] + ".log"))
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    try:
        yield
    finally:
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
