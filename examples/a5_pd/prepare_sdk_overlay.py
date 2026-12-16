# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Expose the Fabric allocator through the pinned SDK's chip service."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"unexpected SDK source near {before.splitlines()[0]!r}")
    return source.replace(before, after)


# TODO: Drop this shim once PyPTO pins the updated Simpler and exposes its A5 Fabric V2 buffer APIs.
def patch_pypto(source):
    source = replace_once(source,
        "    startup_timeout_s: float | None = None,\n) -> Any:",
        "    startup_timeout_s: float | None = None,\n    chip_service_factories=None,\n) -> Any:")
    source = replace_once(source, '    return Worker(**worker_config)',
        '    if chip_service_factories:\n        worker_config["chip_service_factories"] = chip_service_factories\n'
        '    return Worker(**worker_config)')
    source = replace_once(source,
        "        startup_timeout_s: float | None = None,\n    ) -> None:\n        super().__init__()",
        "        startup_timeout_s: float | None = None,\n        chip_service_factories=None,\n"
        "    ) -> None:\n        super().__init__()")
    return replace_once(source,
        "                startup_timeout_s=startup_timeout_s,\n            )\n            from .tensor_arg",
        "                startup_timeout_s=startup_timeout_s,\n"
        "                chip_service_factories=chip_service_factories,\n            )\n            from .tensor_arg")


# TODO: After hw-native-sys/simpler#3482 lands, replace these hooks when Simpler supports
# A5 Fabric V2 exportable buffers with cross-host import, access grants and lifetime management.
def patch_simpler(source):
    # The opt-in uses the normal DEVICE_MALLOC provenance and free control path.
    source = replace_once(source, '_CHIP_SERVICE_ALLOC_REQUEST = struct.Struct("<QQI")',
                          '_CHIP_SERVICE_ALLOC_REQUEST = struct.Struct("<QQI?")')
    source = replace_once(source,
        "    def record(self, address: int, size: int, identity: CanonicalIdentity) -> None:\n"
        "        with self._lock:\n            self._allocations[address] = (size, identity)",
        "    def record(self, address: int, size: int, identity: CanonicalIdentity, release=None) -> None:\n"
        "        with self._lock:\n            self._allocations[address] = (size, identity)\n"
        "            if release is not None:\n                self._allocation_releases[address] = release")
    source = replace_once(source,
        "        self._pins: dict[str, BufferDescriptor] = {}\n        self._lock = threading.Lock()",
        "        self._pins: dict[str, BufferDescriptor] = {}\n        self._lock = threading.Lock()\n"
        "        self._allocation_releases = {}\n"
        "        self.allocate_exportable = None\n        self.free_exportable = None")
    source = replace_once(source,
        "            release(address)\n            self._allocations.pop(address, None)",
        "            self._allocation_releases.get(address, release)(address)\n"
        "            self._allocation_releases.pop(address, None)\n            self._allocations.pop(address, None)")
    source = replace_once(source,
        "                    nbytes, buffer_id, generation = _CHIP_SERVICE_ALLOC_REQUEST.unpack(view)\n"
        "                    identity = CanonicalIdentity(service_context.owner_instance_id, buffer_id, generation)\n"
        "                    ptr = cw.malloc(nbytes)\n                    service_context.record(ptr, nbytes, identity)",
        "                    nbytes, buffer_id, generation, exportable = _CHIP_SERVICE_ALLOC_REQUEST.unpack(view)\n"
        "                    identity = CanonicalIdentity(service_context.owner_instance_id, buffer_id, generation)\n"
        "                    allocate, release = cw.malloc, None\n"
        "                    if exportable:\n"
        "                        allocate = service_context.allocate_exportable\n"
        "                        release = service_context.free_exportable\n"
        "                        if not callable(allocate) or not callable(release):\n"
        "                            raise RuntimeError(\"chip service did not install its exportable allocator\")\n"
        "                    ptr = allocate(nbytes)\n"
        "                    service_context.record(ptr, nbytes, identity, release)")
    return replace_once(source,
        "                if exportable:\n"
        "                    ptr = self._allocate_exportable(identity, int(nbytes), int(worker_id))\n"
        "                elif worker_id in self._chip_service_factories:\n"
        "                    payload = _CHIP_SERVICE_ALLOC_REQUEST.pack(nbytes, identity.buffer_id, identity.generation)",
        "                service = self._chip_service_factories.get(worker_id)\n"
        "                if exportable and not getattr(service, \"allocates_exportable\", False):\n"
        "                    ptr = self._allocate_exportable(identity, int(nbytes), int(worker_id))\n"
        "                elif service is not None:\n"
        "                    payload = _CHIP_SERVICE_ALLOC_REQUEST.pack(\n"
        "                        nbytes, identity.buffer_id, identity.generation, exportable\n                    )")


def prepare(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "sdk"
        for package, filename, patch in (
            ("pypto", "runtime/distributed_runner.py", patch_pypto),
            ("simpler", "worker.py", patch_simpler),
        ):
            source = Path(find_spec(package).origin).parent
            target = staging / package
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
            path = target / filename
            text = patch(path.read_text())
            compile(text, str(path), "exec")
            path.write_text(text)
        staging.rename(output)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
