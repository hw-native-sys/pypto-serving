# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host CPU OpenMP gatherer for DeepSeek V4.1 prefill Host Engram windows."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock

import numpy as np

from pypto_serving.tools.profile import profile_span

_LOG = logging.getLogger(__name__)

ENGRAM_HEAD_DIM = 256
ENGRAM_SCALE_DIM = 8
ENGRAM_HASH_COLS = 24
ENGRAM_K = ENGRAM_HEAD_DIM * ENGRAM_HASH_COLS  # 6144
ENGRAM_SCALE_K = ENGRAM_SCALE_DIM * ENGRAM_HASH_COLS  # 192
ENGRAM_PREFILL_SLOTS = 2

_CPP_SOURCE = r"""
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::vector<int> parse_cpu_list_file(const std::string &path) {
    std::ifstream f(path);
    std::string line;
    std::vector<int> cpus;
    if (!f || !std::getline(f, line)) return cpus;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto dash = tok.find('-');
        try {
            if (dash == std::string::npos) {
                cpus.push_back(std::stoi(tok));
            } else {
                int lo = std::stoi(tok.substr(0, dash));
                int hi = std::stoi(tok.substr(dash + 1));
                for (int c = lo; c <= hi; ++c) cpus.push_back(c);
            }
        } catch (...) {
        }
    }
    return cpus;
}

static std::vector<int> select_isolated_cpus(int nthreads) {
    // Pick highest-numbered CPUs evenly from each online NUMA node to stay
    // disjoint from low-numbered cores used by main asyncio and L2 workers.
    std::vector<std::vector<int>> per_node;
    for (int node = 0; node < 16; ++node) {
        auto cpus = parse_cpu_list_file(
            "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
        if (!cpus.empty()) per_node.push_back(std::move(cpus));
    }
    if (per_node.empty()) {
        auto all = parse_cpu_list_file("/sys/devices/system/cpu/online");
        if (!all.empty()) per_node.push_back(std::move(all));
    }
    std::vector<int> picked;
    if (per_node.empty()) return picked;
    int nodes = static_cast<int>(per_node.size());
    int per = (nthreads + nodes - 1) / nodes;
    for (int n = 0; n < nodes; ++n) {
        const auto &v = per_node[n];
        int take = std::min(per, static_cast<int>(v.size()));
        int start = static_cast<int>(v.size()) - take;
        for (int i = start; i < static_cast<int>(v.size()); ++i) {
            picked.push_back(v[i]);
        }
    }
    return picked;
}

}  // namespace

extern "C" int v41_engram_gather_prefill(
    int32_t *engram_ids,
    const int32_t *active_rows,
    const uint64_t *src_payload_ptrs,
    const uint64_t *src_scales_ptrs,
    const uint64_t *dst_payload_ptrs,
    const uint64_t *dst_scales_ptrs,
    int32_t ranks,
    int32_t capacity,
    int64_t shard_rows,
    int32_t slot,
    int32_t num_threads
) {
    if (ranks <= 0 || capacity <= 0 || shard_rows <= 0 || slot < 0 || slot >= 2) {
        return -1;
    }
    constexpr int32_t kHashCols = 24;
    constexpr size_t kHeadDim = 256;
    constexpr size_t kScaleDim = 8;
    constexpr size_t kEngramK = kHeadDim * kHashCols;
    constexpr size_t kScaleK = kScaleDim * kHashCols;

    if (num_threads <= 0) num_threads = 32;
    static std::vector<int> isolated_cpus = select_isolated_cpus(num_threads);

    // Build flat work list of (rank, layer, row) for active rows only.
    int32_t rank_offsets[65];
    if (ranks > 64) return -2;
    int32_t total_rows = 0;
    for (int32_t r = 0; r < ranks; ++r) {
        rank_offsets[r] = total_rows;
        int32_t ar = active_rows[r];
        if (ar < 0) ar = 0;
        if (ar > capacity) ar = capacity;
        total_rows += ar;
    }
    rank_offsets[ranks] = total_rows;

    const size_t flag_total = static_cast<size_t>(ranks) * 2 * static_cast<size_t>(capacity);
    std::vector<int32_t> active_flags(flag_total, 0);

    const int64_t total_work = static_cast<int64_t>(total_rows) * 2;
    if (total_work > 0) {
        int threads = num_threads;
        if (total_work < threads) threads = static_cast<int>(total_work);
        #pragma omp parallel num_threads(threads)
        {
            const int tid = omp_get_thread_num();
            if (tid > 0 && tid < static_cast<int>(isolated_cpus.size())) {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                CPU_SET(isolated_cpus[tid], &cpuset);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
            #pragma omp for schedule(static)
            for (int64_t w = 0; w < total_work; ++w) {
                const int32_t layer = static_cast<int32_t>(w / total_rows);
                const int32_t flat_row = static_cast<int32_t>(w % total_rows);
                int32_t r = 0;
                while (r + 1 < ranks && flat_row >= rank_offsets[r + 1]) {
                    ++r;
                }
                const int32_t row = flat_row - rank_offsets[r];
                const int32_t *row_ids = engram_ids +
                    ((static_cast<size_t>(r) * 2 + static_cast<size_t>(layer)) *
                     static_cast<size_t>(capacity) + static_cast<size_t>(row)) * kHashCols;
                const size_t dst_row = static_cast<size_t>(slot * 2 + layer) *
                    static_cast<size_t>(capacity) + static_cast<size_t>(row);
                uint8_t *dp = reinterpret_cast<uint8_t *>(dst_payload_ptrs[r]) + dst_row * kEngramK;
                uint8_t *ds = reinterpret_cast<uint8_t *>(dst_scales_ptrs[r]) + dst_row * kScaleK;

                uint64_t nz_acc = 0;
                for (int32_t h = 0; h < kHashCols; ++h) {
                    const int32_t idx = row_ids[h];
                    if (idx >= 0) {
                        const int64_t owner = static_cast<int64_t>(idx) / shard_rows;
                        const int64_t local = static_cast<int64_t>(idx) % shard_rows;
                        if (owner >= 0 && owner < ranks) {
                            const size_t srow = static_cast<size_t>(layer) * static_cast<size_t>(shard_rows) +
                                static_cast<size_t>(local);
                            const uint8_t *sp =
                                reinterpret_cast<const uint8_t *>(src_payload_ptrs[owner]) + srow * kHeadDim;
                            const uint8_t *ss =
                                reinterpret_cast<const uint8_t *>(src_scales_ptrs[owner]) + srow * kScaleDim;
                            std::memcpy(dp + static_cast<size_t>(h) * kHeadDim, sp, kHeadDim);
                            std::memcpy(ds + static_cast<size_t>(h) * kScaleDim, ss, kScaleDim);
                            const uint64_t *words = reinterpret_cast<const uint64_t *>(sp);
                            for (int j = 0; j < 32; ++j) nz_acc |= words[j];
                            continue;
                        }
                    }
                    std::memset(dp + static_cast<size_t>(h) * kHeadDim, 0, kHeadDim);
                    std::memset(ds + static_cast<size_t>(h) * kScaleDim, 0, kScaleDim);
                }
                active_flags[(static_cast<size_t>(r) * 2 + static_cast<size_t>(layer)) *
                             static_cast<size_t>(capacity) + static_cast<size_t>(row)] =
                    (nz_acc != 0) ? 1 : 0;
            }
        }
    }

    // Rewrite engram_ids header per rank: [0] = slot, [1..1+2*capacity) = row active flags.
    const size_t rank_id_stride = static_cast<size_t>(2) * static_cast<size_t>(capacity) * kHashCols;
    for (int32_t r = 0; r < ranks; ++r) {
        int32_t *rank_ids = engram_ids + static_cast<size_t>(r) * rank_id_stride;
        rank_ids[0] = slot;
        std::memcpy(
            rank_ids + 1,
            active_flags.data() + static_cast<size_t>(r) * 2 * static_cast<size_t>(capacity),
            static_cast<size_t>(2) * static_cast<size_t>(capacity) * sizeof(int32_t));
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return 0;
}
"""

_LIB_LOCK = Lock()
_LIB_HANDLE = None


def _load_gather_lib():
    global _LIB_HANDLE
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    with _LIB_LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        digest = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:12]
        cache_dir = Path(tempfile.gettempdir()) / f"pypto_v41_engram_gather_{os.getuid()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libv41_engram_gather_{digest}.so"
        if not so_path.is_file():
            tmp_src = cache_dir / f"gather_{digest}_{os.getpid()}.cpp"
            tmp_so = cache_dir / f"gather_{digest}_{os.getpid()}.so"
            try:
                tmp_src.write_text(_CPP_SOURCE, encoding="utf-8")
                subprocess.run(
                    ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "-pthread",
                     str(tmp_src), "-o", str(tmp_so)],
                    check=True,
                )
                os.replace(tmp_so, so_path)
            finally:
                tmp_src.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        lib.v41_engram_gather_prefill.argtypes = [
            ctypes.c_void_p,  # engram_ids
            ctypes.c_void_p,  # active_rows
            ctypes.c_void_p,  # src_payload_ptrs
            ctypes.c_void_p,  # src_scales_ptrs
            ctypes.c_void_p,  # dst_payload_ptrs
            ctypes.c_void_p,  # dst_scales_ptrs
            ctypes.c_int32,   # ranks
            ctypes.c_int32,   # capacity
            ctypes.c_int64,   # shard_rows
            ctypes.c_int32,   # slot
            ctypes.c_int32,   # num_threads
        ]
        lib.v41_engram_gather_prefill.restype = ctypes.c_int
        _LIB_HANDLE = lib
        return lib


def is_prefill_gathered_enabled() -> bool:
    return os.environ.get("PYPTO_V41_ENGRAM_PREFILL_GATHERED") == "1"


def _domain_buffer_addrs(domain, buffer_name: str, ranks: int) -> np.ndarray:
    native = domain._native
    offset, _ = native.buffer_range(buffer_name)
    addrs = np.empty(ranks, dtype=np.uint64)
    for rank in range(ranks):
        buf = native.member(rank).buffers[buffer_name].shm.buf
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        addrs[rank] = base_addr + offset
    return addrs


class PrefillEngramGatherer:
    """Gather Host Engram rows on isolated CPU cores into a pinned Host ping-pong domain."""

    def __init__(self, src_domain, dst_domain, *, ranks: int, shard_rows: int, capacity: int):
        self.ranks = int(ranks)
        self.shard_rows = int(shard_rows)
        self.capacity = int(capacity)
        self._lib = _load_gather_lib()
        self._src_payload = _domain_buffer_addrs(src_domain, "engram_payload", self.ranks)
        self._src_scales = _domain_buffer_addrs(src_domain, "engram_scales", self.ranks)
        self._dst_payload = _domain_buffer_addrs(dst_domain, "engram_payload", self.ranks)
        self._dst_scales = _domain_buffer_addrs(dst_domain, "engram_scales", self.ranks)
        raw_threads = os.environ.get("PYPTO_V41_ENGRAM_GATHER_THREADS", "32").strip()
        try:
            self._num_threads = max(1, int(raw_threads))
        except ValueError:
            self._num_threads = 32
        _LOG.info(
            "V4.1 prefill Host Engram CPU gatherer ready: ranks=%d capacity=%d shard_rows=%d threads=%d",
            self.ranks, self.capacity, self.shard_rows, self._num_threads,
        )

    def gather(self, engram_ids_tensor, step, topology, *, slot: int) -> None:
        with profile_span("v41.PrefillEngramGatherer.gather", cat="v41.engram", level="verbose"):
            active = np.zeros(self.ranks, dtype=np.int32)
            for req in step.requests:
                count = len(req.token_ids)
                for tp_rank in range(topology.tp):
                    rank = req.partition * topology.tp + tp_rank
                    active[rank] += count
            rc = self._lib.v41_engram_gather_prefill(
                engram_ids_tensor.data_ptr(),
                active.ctypes.data,
                self._src_payload.ctypes.data,
                self._src_scales.ctypes.data,
                self._dst_payload.ctypes.data,
                self._dst_scales.ctypes.data,
                self.ranks,
                self.capacity,
                self.shard_rows,
                int(slot),
                self._num_threads,
            )
            if rc != 0:
                raise RuntimeError(f"v41_engram_gather_prefill failed with code {rc}")
