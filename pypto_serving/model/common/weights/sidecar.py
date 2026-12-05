# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import struct
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

_PREPACKED_CACHE_SAMPLE_WINDOWS = 64
_PREPACKED_CACHE_SAMPLE_BYTES = 4 * 1024 * 1024


_PACKED_NP_DTYPE = {
    "F32": np.float32,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    # No numpy dtype matches these, so they are read as same-width integers and
    # reinterpreted with torch.Tensor.view below.
    "BF16": np.int16,
    "F16": np.int16,
}
_PACKED_VIEW_DTYPE = {"BF16": torch.bfloat16, "F16": torch.float16}


def _map_shared_prepacked_tensors(fd: int, names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Map the prepacked sidecar shared/read-only and return zero-copy tensors.

    Takes an already-open descriptor rather than a path: the caller validates
    metadata, fingerprint and residency against that same descriptor, and the
    sidecar is published with an atomic ``os.replace``, so re-opening the name
    here could map a different inode than the one that was validated. The
    mapping outlives the descriptor — closing an fd does not unmap it.

    ``safetensors`` has to hand PyTorch a *writable* buffer, so it maps the file
    ``MAP_PRIVATE`` (``rw-p``) — copy-on-write. The resident upload then reads
    those pages from the forked chip children, and the driver must break the
    copy-on-write of every page it pins for the H2D DMA: measured at 0.6 GB/s
    against 7.3 GB/s for the same bytes behind a shared mapping, which made the
    upload 90% of a warm start. A read-only shared mapping has no copy-on-write
    to break, and the file is opened ``O_RDONLY`` so it still cannot be written
    through. The returned tensors keep the mapping alive through the numpy base
    chain, so the caller does not have to hold it.
    """
    header_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
    header = json.loads(os.pread(fd, header_len, 8))
    mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)  # MAP_SHARED | PROT_READ

    data_start = 8 + header_len
    tensors: dict[str, torch.Tensor] = {}
    for name in names:
        spec = header[name]
        dtype = spec["dtype"]
        if dtype not in _PACKED_NP_DTYPE:
            raise ValueError(f"DeepSeekV4 packed weight {name} has unsupported dtype {dtype}")
        shape = tuple(int(dim) for dim in spec["shape"])
        count = 1
        for dim in shape:
            count *= dim
        begin, end = spec["data_offsets"]
        array = np.frombuffer(mapping, dtype=_PACKED_NP_DTYPE[dtype], count=count, offset=data_start + begin)
        if array.nbytes != end - begin:
            raise ValueError(
                f"DeepSeekV4 packed weight {name} declares {end - begin} bytes but {dtype}{shape} needs "
                f"{array.nbytes}"
            )
        with warnings.catch_warnings():
            # The mapping is read-only on purpose, so the tensor is non-writable.
            warnings.simplefilter("ignore")
            tensor = torch.from_numpy(array)
        if dtype in _PACKED_VIEW_DTYPE:
            tensor = tensor.view(_PACKED_VIEW_DTYPE[dtype])
        tensors[name] = tensor.reshape(shape)
    return tensors


def _sample_file_page_cache_residency(fd: int, path: Path) -> float | None:
    """Estimate Linux page-cache residency without reading the sampled pages.

    Samples the descriptor the caller will go on to validate and map, so the
    answer cannot describe a sidecar that a concurrent publish has since
    replaced. *path* is only used to name the file in diagnostics.
    """
    mapping: mmap.mmap | None = None
    anchor: ctypes.c_char | None = None
    result: float | None = None
    try:
        size = os.fstat(fd).st_size
        if size <= 0:
            result = 0.0
        else:
            mapping = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
            anchor = ctypes.c_char.from_buffer(mapping)
            base_address = ctypes.addressof(anchor)
            page_size = mmap.PAGESIZE
            sample_bytes = min(size, _PREPACKED_CACHE_SAMPLE_BYTES)
            if size <= _PREPACKED_CACHE_SAMPLE_WINDOWS * sample_bytes:
                offsets = (0,)
                sample_bytes = size
            else:
                last_offset = size - sample_bytes
                offsets = tuple(
                    ((index * last_offset // (_PREPACKED_CACHE_SAMPLE_WINDOWS - 1)) // page_size) * page_size
                    for index in range(_PREPACKED_CACHE_SAMPLE_WINDOWS)
                )

            mincore = ctypes.CDLL(None, use_errno=True).mincore
            mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
            mincore.restype = ctypes.c_int
            resident_pages = 0
            sampled_pages = 0
            for offset in offsets:
                length = min(sample_bytes, size - offset)
                page_count = (length + page_size - 1) // page_size
                residency = (ctypes.c_ubyte * page_count)()
                if mincore(
                    ctypes.c_void_p(base_address + offset),
                    ctypes.c_size_t(length),
                    residency,
                ):
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error), path)
                resident_pages += sum(value & 1 for value in residency)
                sampled_pages += page_count
            result = resident_pages / sampled_pages
    except (AttributeError, BufferError, OSError, ValueError):
        logger.warning("Could not inspect page-cache residency for %s", path, exc_info=True)
    finally:
        anchor = None
        if mapping is not None:
            try:
                mapping.close()
            except (BufferError, OSError):
                logger.warning("Could not close page-cache residency mapping for %s", path, exc_info=True)
                result = None
    return result
