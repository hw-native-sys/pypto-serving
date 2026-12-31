# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared direct safetensors I/O helpers (pread, cached headers, fd pool)."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import errno
import json
import mmap
import os
from pathlib import Path
import sys
from threading import Lock
from typing import Iterator

import numpy as np
import torch

SAFETENSORS_HEADER_CACHE: dict[str, tuple[tuple[int, int, int, int, int], dict, int]] = {}
SAFETENSORS_HEADER_LOCK = Lock()
_MADV_NOHUGEPAGE = 15
_NOHUGEPAGE_MIN_BYTES = 2 << 20


def _load_libc_pread():
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        pread = libc.pread
        pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        pread.restype = ctypes.c_ssize_t
        return pread
    except (OSError, AttributeError):
        return None


def _load_libc_madvise():
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
        return madvise
    except (OSError, AttributeError):
        return None


_LIBC_PREAD = _load_libc_pread()
_LIBC_MADVISE = _load_libc_madvise()


def advise_nohugepage(tensor: torch.Tensor) -> None:
    """Best-effort MADV_NOHUGEPAGE hint on large CPU tensors to avoid THP compaction stalls."""
    if _LIBC_MADVISE is None or sys.platform != "linux" or tensor.nbytes < _NOHUGEPAGE_MIN_BYTES:
        return
    if tensor.device.type != "cpu":
        return
    page = mmap.PAGESIZE
    ptr = tensor.data_ptr()
    aligned_start = (ptr + page - 1) & ~(page - 1)
    aligned_end = (ptr + tensor.nbytes) & ~(page - 1)
    if aligned_end > aligned_start:
        _LIBC_MADVISE(aligned_start, aligned_end - aligned_start, _MADV_NOHUGEPAGE)


def _unique_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _pread_exact_bytes(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exactly *nbytes* from *fd* at *offset* without mutating the file offset."""
    chunks: list[bytes] = []
    remaining = nbytes
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            break
        chunks.append(chunk)
        got = len(chunk)
        pos += got
        remaining -= got
    return b"".join(chunks)


def pread_into_array(fd: int, buf: np.ndarray, offset: int, nbytes: int, name: str) -> None:
    """Read *nbytes* from *fd* at *offset* directly into *buf* without allocating."""
    if nbytes < 0:
        raise ValueError(f"negative safetensors read size: {name}")
    if not (buf.flags.c_contiguous and buf.flags.writeable and nbytes <= buf.nbytes):
        raise ValueError(f"invalid pread destination buffer: {name}")
    if _LIBC_PREAD is not None:
        base_ptr = buf.ctypes.data
        done = 0
        while done < nbytes:
            got = _LIBC_PREAD(fd, base_ptr + done, nbytes - done, offset + done)
            if got < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if got == 0:
                raise EOFError(f"short safetensors tensor read: {name}")
            done += got
        return
    view = memoryview(buf).cast("B")
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise EOFError(f"short safetensors tensor read: {name}")
        view[done:done + len(chunk)] = chunk
        done += len(chunk)


def read_safetensors_header(
    path: Path,
    fd: int,
    *,
    max_header_bytes: int = 100_000_000,
    cache: dict[str, tuple[tuple[int, int, int, int, int], dict, int]] | None = None,
    lock: Lock | None = None,
) -> tuple[dict, int, int]:
    """Return ``(header, data_start, file_size)`` using a stat-keyed cache and ``os.pread``."""
    st = os.fstat(fd)
    size = st.st_size
    path_key = str(path)
    stat_sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, size)
    target_cache = SAFETENSORS_HEADER_CACHE if cache is None else cache
    target_lock = SAFETENSORS_HEADER_LOCK if lock is None else lock
    with target_lock:
        cached = target_cache.get(path_key)
    if cached is not None and cached[0] == stat_sig:
        _, header, data_start = cached
        if not 0 < data_start - 8 <= min(max_header_bytes, size - 8):
            raise ValueError(f"invalid safetensors header size: {path}")
        return header, data_start, size

    prefix = _pread_exact_bytes(fd, 8, 0)
    if len(prefix) != 8:
        raise ValueError(f"short safetensors header prefix: {path}")
    length = int.from_bytes(prefix, "little")
    if not 0 < length <= min(max_header_bytes, size - 8):
        raise ValueError(f"invalid safetensors header size: {path}")
    raw_header = _pread_exact_bytes(fd, length, 8)
    if len(raw_header) != length:
        raise ValueError(f"short safetensors header payload: {path}")
    header = json.loads(raw_header, object_pairs_hook=_unique_json_pairs)
    data_start = 8 + length
    with target_lock:
        target_cache[path_key] = (stat_sig, header, data_start)
    return header, data_start, size


class DirectSafetensorsPool:
    """Thread-safe pool of open read-only safetensors shard file descriptors."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[Path, tuple[int, dict, int, int]] = {}

    def open_shard(
        self,
        path: Path,
        *,
        max_header_bytes: int = 64 * 1024 * 1024,
    ) -> tuple[int, dict, int, int]:
        """Return cached ``(fd, header, data_start, file_size)`` for *path*."""
        entry = self._entries.get(path)
        if entry is not None:
            _, _, data_start, size = entry
            if not 0 < data_start - 8 <= min(max_header_bytes, size - 8):
                raise ValueError(f"invalid safetensors header size: {path}")
            return entry
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None:
                _, _, data_start, size = entry
                if not 0 < data_start - 8 <= min(max_header_bytes, size - 8):
                    raise ValueError(f"invalid safetensors header size: {path}")
                return entry
            fd = os.open(path, os.O_RDONLY)
            try:
                header, data_start, size = read_safetensors_header(
                    path, fd, max_header_bytes=max_header_bytes,
                )
            except BaseException:
                os.close(fd)
                raise
            entry = (fd, header, data_start, size)
            self._entries[path] = entry
            return entry

    def read_tensor_into(
        self,
        path: Path,
        name: str,
        dst: np.ndarray,
        *,
        max_header_bytes: int = 64 * 1024 * 1024,
    ) -> tuple[dict, int]:
        """Read tensor *name* from *path* directly into preallocated *dst*."""
        fd, header, data_start, file_size = self.open_shard(path, max_header_bytes=max_header_bytes)
        entry = header[name]
        start, end = entry["data_offsets"]
        nbytes = end - start
        if start < 0 or nbytes < 0 or nbytes > dst.nbytes or data_start + end > file_size:
            raise ValueError(f"invalid safetensors range for {name}")
        pread_into_array(fd, dst, data_start + start, nbytes, name)
        return entry, nbytes

    def close(self) -> None:
        """Close every pooled file descriptor."""
        with self._lock:
            entries = self._entries
            self._entries = {}
        first_error: BaseException | None = None
        for fd, _, _, _ in entries.values():
            try:
                os.close(fd)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self) -> DirectSafetensorsPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@contextmanager
def single_torch_thread() -> Iterator[None]:
    """Temporarily set PyTorch intra-op threads to 1 to avoid OpenMP oversubscription."""
    previous = torch.get_num_threads()
    if previous == 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)
