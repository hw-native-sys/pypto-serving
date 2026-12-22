# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Common ACL bindings and checked copy ranges for both Fabric providers."""

import ctypes as ct

from .transfer import TransferError


def acl_function(lib, name, *argtypes):
    function = getattr(lib, name)
    function.argtypes = argtypes
    function.restype = ct.c_int
    return function


def check_acl(status, operation, *, uncertain=False):
    if status:
        raise TransferError(f"{operation} returned {status}", uncertain=uncertain)


class CopyRange(ct.Structure):
    _fields_ = [("source", ct.c_size_t), ("destination", ct.c_size_t), ("length", ct.c_size_t)]


def _range(region, offset, length, aligned_size):
    base = region.handle["offset"]
    if (type(base) is not int or min(base, offset) < 0 or length <= 0
            or offset + length > region.extent or (base | offset) % 32 or (aligned_size and length % 32)):
        raise ValueError("Fabric copy outside aligned registered range")
    return region.handle["fabric"], base + offset, length


def copy_ranges(rank, local, remote, peer, copies, source, target, *, aligned_size=True):
    """Resolve a complete rank batch before the first native write."""
    segments = []
    for copy in copies:
        if copy.source_rank != rank:
            raise ValueError("Fabric source rank differs from data process")
        src = _range(local[copy.component], copy.source_offset, copy.length, aligned_size)
        dst = _range(remote[peer, copy.destination_rank, copy.component],
                     copy.destination_offset, copy.length, aligned_size)
        segments.append(CopyRange(source(*src), target(*dst), copy.length))
    return (CopyRange * len(segments))(*segments)
