// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace {
using Size = std::size_t;

Size number(py::handle value) {
    if (!PyLong_CheckExact(value.ptr())) throw py::value_error("expected integer");
    const auto n = PyLong_AsLongLong(value.ptr());
    if (PyErr_Occurred()) throw py::error_already_set();
    if (n < 0) throw py::value_error("negative transfer field");
    return n;
}

struct Range {
    Size src, dst, length;
};

// Order paired offsets together, then merge only where the same byte
// displacement holds. A partial last page leaves a gap even in reverse order.
struct Runs {
    std::vector<Range> rows;

    Runs(py::sequence src, py::sequence dst, py::tuple indices, bool rolling, Size stride, bool partial) {
        const Size ns = src.size(), nd = dst.size();
        if (!stride) throw py::value_error("empty page");
        rows.reserve(indices.size());
        for (auto item : indices) {
            auto p = py::cast<py::tuple>(item);
            const Size i = number(p[0]), n = partial ? number(p[1]) : stride;
            if (!ns || !nd || (!rolling && i >= std::min(ns, nd)) || !n || n > stride)
                throw py::value_error("logical cache block outside snapshot");
            const Size s = number(src[rolling ? i % ns : i]), d = number(dst[rolling ? i % nd : i]);
            if (std::max(s, d) >= SIZE_MAX / stride) throw py::value_error("invalid physical block");
            rows.push_back({s * stride, d * stride, n});
        }
        std::sort(rows.begin(), rows.end(), [](const Range &a, const Range &b) {
            return std::tie(a.src, a.dst, a.length) < std::tie(b.src, b.dst, b.length);
        });
        Size used = 0;
        for (auto r : rows) {
            if (used && rows[used - 1].src + rows[used - 1].length == r.src &&
                        rows[used - 1].dst + rows[used - 1].length == r.dst)
                rows[used - 1].length += r.length;
            else
                rows[used++] = r;
        }
        rows.resize(used);
    }

    void emit(py::list out, py::object copy, py::str name, int sr, int dr, Size layers,
              Size src_rows, Size dst_rows, Size bytes) const {
        if (!bytes || (layers && std::max(src_rows, dst_rows) > SIZE_MAX / bytes / layers))
            throw py::value_error("invalid physical geometry");
        for (auto r : rows) {
            if (r.src + r.length > src_rows || r.dst + r.length > dst_rows)
                throw py::value_error("physical block outside registered region");
        }
        for (Size i = 0; i < layers; ++i)
            for (auto r : rows)
                out.append(copy(name, sr, dr, (i * src_rows + r.src) * bytes,
                                (i * dst_rows + r.dst) * bytes, r.length * bytes));
    }
};

// Read Python attributes only once per copy. Resolve the bounds of a
// consecutive run of one component on one rank pair once, even for sparse KV.
template<class Lookup, class Visit>
void walk(py::sequence copies, Lookup lookup, Visit visit) {
    const py::str source("source_rank"), destination("destination_rank"), component("component");
    const py::str src("source_offset"), dst("destination_offset"), length("length");
    py::object field;
    Size sr = 0, dr = 0;
    for (auto c : copies) {
        const Size s = number(c.attr(source)), d = number(c.attr(destination));
        py::object name = c.attr(component);
        const bool changed = !field || s != sr || d != dr || !field.equal(name);
        if (changed) {
            field = name;
            sr = s;
            dr = d;
            lookup(sr, dr, field);
        }
        const Range r{number(c.attr(src)), number(c.attr(dst)), number(c.attr(length))};
        if (!r.length) throw py::value_error("zero copy length");
        visit(c, r, changed);
    }
}

bool fits(Size start, Size size, Size extent) {
    return start <= extent && size <= extent - start;
}

using Interval = std::pair<Size, Size>;
using Intervals = std::vector<Interval>;

// Both sides independently check the wire plan. Decode needs the union
// of written intervals; the sender needs the original per-rank copy lists.
py::dict inspect(py::sequence copies, py::function limits, bool split) {
    std::map<std::pair<Size, std::string>, Intervals> spans;
    py::dict result;
    py::list batch;
    Intervals *dest = nullptr;
    Size src = 0, dst = 0, page = 0, unit = 0;
    walk(copies, [&](Size sr, Size dr, py::handle field) {
        auto bounds = limits(sr, dr, field).cast<py::tuple>();
        src = number(bounds[0]); dst = number(bounds[1]);
        page = number(bounds[2]); unit = number(bounds[3]);
        if (!page || !unit) throw py::value_error("invalid physical layout");
        dest = &spans[{dr, py::cast<std::string>(field)}];
        if (split) {
            auto key = py::make_tuple(sr, dr);
            if (!result.contains(key)) result[key] = py::list();
            batch = result[key].cast<py::list>();
        }
    }, [&](py::handle c, Range r, bool) {
        if (!fits(r.src, r.length, src) || !fits(r.dst, r.length, dst) ||
            r.src % page || r.dst % page || r.length % unit)
            throw py::value_error("copy outside compatible physical layout");
        dest->emplace_back(r.dst, r.dst + r.length);
        if (split) batch.append(c);
    });
    for (auto &[key, intervals] : spans) {
        std::sort(intervals.begin(), intervals.end());
        py::list merged;
        auto [begin, end] = intervals.front();
        for (Size i = 1; i < intervals.size(); ++i) {
            auto [next, stop] = intervals[i];
            if (next < end) throw py::value_error("overlapping destination writes");
            if (next > end && !split) {
                merged.append(py::make_tuple(begin, end));
                begin = next;
            }
            end = stop;
        }
        if (!split) {
            merged.append(py::make_tuple(begin, end));
            result[py::make_tuple(key.first, key.second)] = py::tuple(merged);
        }
    }
    return result;
}

// CANN function addresses come from the local, typed ACL bindings. No
// device pointer, callback or descriptor is supplied by the remote peer.
using Copy = int (*)(void *, Size, const void *, Size, int, void *);
using Copy2D = int (*)(void *, Size, const void *, Size, Size, Size, int, void *);
using Sync = int (*)(void *);
struct Command : Range { bool first; };

struct Batch {
    std::vector<Command> commands;

    Batch(py::sequence copies, py::function resolve, bool aligned_length) {
        Size src = 0, dst = 0, src_size = 0, dst_size = 0;
        commands.reserve(copies.size());
        walk(copies, [&](Size sr, Size dr, py::handle field) {
            auto bases = resolve(sr, dr, field).cast<py::tuple>();
            src = number(bases[0]); dst = number(bases[1]);
            src_size = number(bases[2]); dst_size = number(bases[3]);
            if (!src || !dst || !fits(src, src_size, SIZE_MAX) || !fits(dst, dst_size, SIZE_MAX))
                throw py::value_error("invalid Fabric mapping");
        }, [&](py::handle, Range r, bool changed) {
            if (!fits(r.src, r.length, src_size) || !fits(r.dst, r.length, dst_size) ||
                (r.src | r.dst) % 32 || (aligned_length && r.length % 32))
                throw py::value_error("Fabric copy outside aligned registered range");
            r.src += src;
            r.dst += dst;
            commands.push_back({r, changed});
        });
    }

    // On A5, keep the verified 512 KiB synchronous D2D slices in the P data process.
    int submit_sync(Size copy) const {
        if (!copy) throw py::value_error("missing ACL operation");
        using Memcpy = int (*)(void *, Size, const void *, Size, int);
        constexpr int acl_memcpy_default = 4;
        constexpr Size max_bytes = 512u << 10;
        py::gil_scoped_release release;
        for (const auto &r : commands) {
            for (Size offset = 0; offset < r.length; offset += max_bytes) {
                const Size n = std::min(max_bytes, r.length - offset);
                int rc = reinterpret_cast<Memcpy>(copy)(reinterpret_cast<void *>(r.dst + offset), n,
                    reinterpret_cast<const void *>(r.src + offset), n, acl_memcpy_default);
                if (rc) return rc;
            }
        }
        return 0;
    }

    int submit(Size stream, Size copy, Size copy2d, Size sync) const {
        if (!copy || !copy2d || !sync) throw py::value_error("missing ACL operation");
        auto lane = reinterpret_cast<void *>(stream);
        constexpr int d2d = 3;
        py::gil_scoped_release release;
        for (Size i = 0; i < commands.size();) {
            const auto &r = commands[i];
            const Size n = r.length;
            auto src = reinterpret_cast<const void *>(r.src);
            auto dst = reinterpret_cast<void *>(r.dst);
            Size sp = 0, dp = 0, j = i + 1;
            if (j < commands.size() && n % 32 == 0) {
                sp = commands[j].src - r.src;
                dp = commands[j].dst - r.dst;
                if (n <= std::min(sp, dp) && std::max(sp, dp) <= (16u << 20)) {
                    while (j < commands.size() && !commands[j].first && commands[j].length == n &&
                           commands[j].src == r.src + (j - i) * sp && commands[j].dst == r.dst + (j - i) * dp)
                        ++j;
                }
            }
            if (j - i >= 3) {
                if (int rc = reinterpret_cast<Copy2D>(copy2d)(dst, dp, src, sp, n, j - i, d2d, lane)) return rc;
                i = j;
            } else {
                if (int rc = reinterpret_cast<Copy>(copy)(dst, n, src, n, d2d, lane)) return rc;
                ++i;
            }
        }
        return commands.empty() ? 0 : reinterpret_cast<Sync>(sync)(lane);
    }
};
}  // namespace

PYBIND11_MODULE(_pd_hccs, m) {
    py::class_<Runs>(m, "Runs")
        .def(py::init<py::sequence, py::sequence, py::tuple, bool, Size, bool>())
        .def("emit", &Runs::emit);
    m.def("inspect", &inspect);
    py::class_<Batch>(m, "Batch")
        .def(py::init<py::sequence, py::function, bool>(), py::arg("copies"), py::arg("resolve"),
             py::arg("aligned_length") = false)
        .def("submit_sync", &Batch::submit_sync)
        .def("submit", &Batch::submit);
}
