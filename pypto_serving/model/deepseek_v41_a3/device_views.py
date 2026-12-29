# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Typed device tensor views and NZ bank bindings for DeepSeek V4.1 A3."""

from __future__ import annotations

import math


def await_all_results(handles) -> None:
    """Wait for every non-None handle/future to finish, surfacing the first failure."""
    first_error: BaseException | None = None
    for handle in handles:
        if handle is None:
            continue
        try:
            handle.result()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def slice_device_tensor(allocation, *, shape: tuple[int, ...], dtype, byte_offset: int = 0):
    """Create a zero-copy typed DeviceTensor view into an existing device allocation."""
    from pypto.runtime import DeviceTensor

    if byte_offset < 0:
        raise ValueError("Device tensor view offset must be nonnegative")
    elem_bytes = dtype.itemsize if hasattr(dtype, "itemsize") else _torch_element_size(dtype)
    nbytes = math.prod(shape) * elem_bytes
    if byte_offset + nbytes > allocation.nbytes:
        raise ValueError(
            f"Device tensor view [{byte_offset}:{byte_offset + nbytes}] exceeds allocation "
            f"of {allocation.nbytes} bytes"
        )
    return DeviceTensor(
        allocation.data_ptr + byte_offset,
        shape,
        dtype,
        buffer=allocation.buffer,
        byte_offset=allocation.byte_offset + byte_offset,
    )


def _torch_element_size(dtype) -> int:
    import torch

    return torch.empty((), dtype=dtype).element_size()


def device_view(allocation, value, base_offset: int = 0):
    """Bind a contiguous typed view corresponding to a host slice inside a packed buffer."""
    offset = value.storage_offset() * value.element_size() - base_offset
    if offset < 0:
        raise ValueError("Resident tensor view begins before its allocation")
    return slice_device_tensor(
        allocation,
        shape=tuple(value.shape),
        dtype=value.dtype,
        byte_offset=offset,
    )


def stack_shards(shards):
    """Keep each rank's physical layout, including the local matrix axis of NZ banks."""
    from pypto.runtime import StackedDeviceTensor

    ranks = len(shards)
    return StackedDeviceTensor(shards, (ranks, *shards[0].shape), range(ranks))


def bind_program_args(callable_spec, bindings: dict[str, object]) -> tuple[object, ...]:
    """Order bound arguments strictly according to compiled L3Callable.param_names."""
    param_names = callable_spec.param_names
    if not param_names:
        raise RuntimeError(f"Compiled callable {callable_spec.name!r} has no param_names metadata")
    missing = [name for name in param_names if name not in bindings]
    if missing:
        raise KeyError(f"Missing arguments for {callable_spec.name}: {missing}")
    return tuple(bindings[name] for name in param_names)
