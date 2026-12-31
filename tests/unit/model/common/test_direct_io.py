# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for shared direct safetensors I/O helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
from threading import Lock

import numpy as np
import pytest
import torch

from pypto_serving.model.common.weights.direct_io import (
    DirectSafetensorsPool,
    advise_nohugepage,
    pread_into_array,
    read_safetensors_header,
    single_torch_thread,
)


def _write_safetensors(path, tensors: dict[str, torch.Tensor]) -> None:
    dtype_map = {
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
    }
    header = {}
    chunks = []
    offset = 0
    for name, tensor in tensors.items():
        raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": dtype_map[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    encoded = json.dumps(header).encode("utf-8")
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        for chunk in chunks:
            file.write(chunk)


def test_pread_into_array_validation_and_short_read(tmp_path):
    path = tmp_path / "payload.bin"
    payload = np.arange(32, dtype=np.uint8)
    path.write_bytes(payload.tobytes())

    fd = os.open(path, os.O_RDONLY)
    try:
        out = np.empty(12, dtype=np.uint8)
        pread_into_array(fd, out, 8, 12, "slice")
        assert np.array_equal(out, payload[8:20])

        with pytest.raises(ValueError, match="negative safetensors read size"):
            pread_into_array(fd, out, 0, -1, "neg")

        non_contig = np.empty(24, dtype=np.uint8)[::2]
        with pytest.raises(ValueError, match="invalid pread destination buffer"):
            pread_into_array(fd, non_contig, 0, 4, "strided")

        readonly = np.zeros(8, dtype=np.uint8)
        readonly.flags.writeable = False
        with pytest.raises(ValueError, match="invalid pread destination buffer"):
            pread_into_array(fd, readonly, 0, 4, "readonly")

        with pytest.raises(ValueError, match="invalid pread destination buffer"):
            pread_into_array(fd, out, 0, 13, "overflow")

        with pytest.raises(EOFError, match="short safetensors tensor read"):
            pread_into_array(fd, out, 28, 8, "short")
    finally:
        os.close(fd)


def test_read_safetensors_header_cache_invalidation_and_validation(tmp_path):
    cache = {}
    lock = Lock()
    shard = tmp_path / "model.safetensors"
    _write_safetensors(shard, {"a": torch.arange(8, dtype=torch.int8)})

    fd = os.open(shard, os.O_RDONLY)
    try:
        header1, data_start1, size1 = read_safetensors_header(shard, fd, cache=cache, lock=lock)
        assert "a" in header1
        assert size1 == os.fstat(fd).st_size
        # Repeated call returns cached header object directly.
        header2, data_start2, size2 = read_safetensors_header(shard, fd, cache=cache, lock=lock)
        assert header2 is header1
        assert data_start2 == data_start1
        assert size2 == size1
        # Stricter max_header_bytes must still reject on cache hit.
        with pytest.raises(ValueError, match="invalid safetensors header size"):
            read_safetensors_header(shard, fd, max_header_bytes=16, cache=cache, lock=lock)
        # Must not mutate file offset.
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
    finally:
        os.close(fd)

    # Replace shard with different content/size and verify in-place overwrite.
    _write_safetensors(shard, {"b": torch.arange(16, dtype=torch.float32)})
    fd = os.open(shard, os.O_RDONLY)
    try:
        header3, _, _ = read_safetensors_header(shard, fd, cache=cache, lock=lock)
        assert "b" in header3 and "a" not in header3
        assert len(cache) == 1
    finally:
        os.close(fd)

    # Reject duplicate JSON keys.
    dup_shard = tmp_path / "dup.safetensors"
    dup_header = b'{"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}'
    dup_shard.write_bytes(struct.pack("<Q", len(dup_header)) + dup_header + b"\x00")
    fd = os.open(dup_shard, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="duplicate checkpoint metadata key"):
            read_safetensors_header(dup_shard, fd, cache=cache, lock=lock)
    finally:
        os.close(fd)

    # Reject short header prefix and oversized header length.
    short_shard = tmp_path / "short.safetensors"
    short_shard.write_bytes(b"\x01\x02")
    fd = os.open(short_shard, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="short safetensors header prefix"):
            read_safetensors_header(short_shard, fd, cache=cache, lock=lock)
    finally:
        os.close(fd)

    bad_len = tmp_path / "bad_len.safetensors"
    bad_len.write_bytes(struct.pack("<Q", 1024) + b"{}")
    fd = os.open(bad_len, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="invalid safetensors header size"):
            read_safetensors_header(bad_len, fd, max_header_bytes=64, cache=cache, lock=lock)
    finally:
        os.close(fd)


def test_direct_safetensors_pool_reuses_fd_and_closes_on_exit(tmp_path):
    shard = tmp_path / "shared.safetensors"
    tensors = {f"t{i}": torch.full((4, 8), i, dtype=torch.int8) for i in range(16)}
    _write_safetensors(shard, tensors)

    with DirectSafetensorsPool() as pool:
        fd0, _, _, _ = pool.open_shard(shard)
        with pytest.raises(ValueError, match="invalid safetensors header size"):
            pool.open_shard(shard, max_header_bytes=16)

        def _worker(idx: int):
            buf = np.empty((4, 8), dtype=np.uint8)
            entry, nbytes = pool.read_tensor_into(shard, f"t{idx}", buf)
            assert nbytes == 32
            assert entry["shape"] == [4, 8]
            return buf.view(np.int8).copy()

        with ThreadPoolExecutor(max_workers=8) as exec_pool:
            results = list(exec_pool.map(_worker, range(16)))
        assert len(pool._entries) == 1
        for i, arr in enumerate(results):
            assert np.array_equal(arr, tensors[f"t{i}"].numpy())

    # File descriptor must be closed after exiting the pool context.
    assert pool._entries == {}
    with pytest.raises(OSError):
        os.fstat(fd0)


def test_single_torch_thread_restores_previous_count():
    original = torch.get_num_threads()
    with single_torch_thread():
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == original


def test_advise_nohugepage_handles_small_and_large_tensors():
    advise_nohugepage(torch.empty(0, dtype=torch.int8))
    advise_nohugepage(torch.empty(1024, dtype=torch.int8))
    large = torch.empty((4 << 20) + 17, dtype=torch.uint8)
    advise_nohugepage(large)
    # Sliced/unaligned view spanning > 2 MiB must align inward safely.
    advise_nohugepage(large[3:])
