// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <acl/acl.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>
#include <unistd.h>

struct Span {
    uintptr_t device, host;
    size_t width, rows, pitch, region;
};
struct Copy {
    uintptr_t device, host;
    size_t width, rows, device_pitch, host_pitch;
};
struct Row {
    size_t region;
    uintptr_t device, host;
    size_t width;
    auto key() const { return std::tie(region, device, host, width); }
};
static uint64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" uint64_t prefault_read(const void *base, size_t bytes)
{
    auto p = static_cast<const volatile uint8_t *>(base);
    uint64_t value = 0;
    // A fresh consumer mapping may use base pages even with MADV_HUGEPAGE.
    const size_t page_bytes = static_cast<size_t>(getpagesize());
    for (size_t i = 0; i < bytes; i += page_bytes) {
        value += p[i];
    }
    if (bytes) {
        value += p[bytes - 1];
    }
    return value;
}
static std::vector<Row> ordered_rows(const Span *spans, size_t count)
{
    std::vector<Row> rows;
    rows.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto &s = spans[i];
        for (size_t r = 0; r < s.rows; ++r) {
            rows.push_back({s.region, s.device + r*s.pitch, s.host + r*s.width, s.width});
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.key() < b.key(); });
    return rows;
}

#ifdef PYPTO_A5_DDR_COPY
static std::vector<Copy> plan(const Span *spans, size_t count)
{
    const auto rows = ordered_rows(spans, count);
    std::vector<Copy> ranges;
    size_t previous_region = 0;
    for (const auto &row : rows) {
        if (!ranges.empty() && row.region == previous_region) {
            auto &last = ranges.back();
            if (last.device + last.width == row.device && last.host + last.width == row.host) {
                last.width += row.width;
                continue;
            }
        }
        ranges.push_back({row.device, row.host, row.width, 1, row.width, row.width});
        previous_region = row.region;
    }
    return ranges;
}

static int submit(const std::vector<Copy> &copies, aclrtMemcpyKind kind, bool store,
                  aclrtStream stream, size_t *submitted)
{
    size_t bytes = 0;
    for (const auto &copy : copies) bytes += copy.width;
    if (bytes <= (1U << 20) || copies.size() == 1) {
        for (const auto &copy : copies) {
            void *dst = reinterpret_cast<void *>(store ? copy.host : copy.device);
            void *src = reinterpret_cast<void *>(store ? copy.device : copy.host);
            ++*submitted;
            if (auto code = aclrtMemcpyAsync(dst, copy.width, src, copy.width, kind, stream)) return code;
        }
        return ACL_SUCCESS;
    }

    aclrtMemcpyBatchAttr attributes{};
    aclrtMemLocation host{}, device{};
    host.type = ACL_MEM_LOCATION_TYPE_HOST;
    device.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    int32_t device_id = 0;
    if (auto code = aclrtGetDevice(&device_id)) return code;
    device.id = device_id;
    attributes.srcLoc = store ? device : host;
    attributes.dstLoc = store ? host : device;

    constexpr size_t limit = 256;
    for (size_t start = 0; start < copies.size(); start += limit) {
        void *src[limit], *dst[limit];
        size_t widths[limit];
        const auto count = std::min(limit, copies.size() - start);
        for (size_t i = 0; i < count; ++i) {
            const auto &c = copies[start + i];
            src[i] = reinterpret_cast<void *>(store ? c.device : c.host);
            dst[i] = reinterpret_cast<void *>(store ? c.host : c.device);
            widths[i] = c.width;
        }
        size_t attribute_index = 0, failed = 0;
        ++*submitted;
        const auto code = aclrtMemcpyBatchAsync(dst, widths, src, widths, count, &attributes,
                                               &attribute_index, 1, &failed, stream);
        if (code) return code;
    }
    return ACL_SUCCESS;
}
#else
static std::vector<Copy> plan(const Span *spans, size_t count)
{
    std::vector<Copy> pages, runs;
    for (size_t i = 0; i < count; ++i) {
        const auto &s = spans[i];
        pages.push_back({s.device, s.host, s.width, s.rows, s.pitch, s.width});
    }
    const auto rows = ordered_rows(spans, count);
    for (size_t i = 0; i < rows.size();) {
        const auto a = rows[i];
        size_t end = i + 1, dp = a.width, hp = a.width;
        if (end < rows.size() && rows[end].region == a.region && rows[end].width == a.width &&
            rows[end].device >= a.device + a.width && rows[end].host >= a.host + a.width) {
            dp = rows[end].device - a.device;
            hp = rows[end].host - a.host;
            while (end < rows.size() && rows[end].region == a.region && rows[end].width == a.width &&
                   rows[end].device == a.device + (end-i)*dp && rows[end].host == a.host + (end-i)*hp) {
                ++end;
            }
        }
        runs.push_back({a.device, a.host, a.width, end-i, dp, hp});
        // More runs cannot improve a plan that already exceeds the page plan.
        if (runs.size() > pages.size()) return pages;
        i = end;
    }
    return runs.size() <= pages.size() ? runs : pages;
}
static int submit(const std::vector<Copy> &commands, aclrtMemcpyKind kind, bool store,
                  aclrtStream stream, size_t *submitted)
{
    for (const auto &c : commands) {
        void *dst = reinterpret_cast<void *>(store ? c.host : c.device);
        void *src = reinterpret_cast<void *>(store ? c.device : c.host);
        const size_t dp = c.rows == 1 ? c.width : (store ? c.host_pitch : c.device_pitch);
        const size_t sp = c.rows == 1 ? c.width : (store ? c.device_pitch : c.host_pitch);
        // Use the same 2D path for strided and contiguous spans over imported VMM.
        ++*submitted;
        if (auto code = aclrtMemcpy2dAsync(dst, dp, src, sp, c.width, c.rows, kind, stream)) return code;
    }
    return ACL_SUCCESS;
}
#endif

extern "C" int copy_cache_batch(const Span *spans, size_t count, int kind,
    aclrtStream stream, uint64_t *ticks, size_t *planned)
{
    ticks[0] = now();
    const auto commands = plan(spans, count);
    *planned = 0;
    const auto code = submit(commands, static_cast<aclrtMemcpyKind>(kind),
                             kind == ACL_MEMCPY_DEVICE_TO_HOST, stream, planned);
    ticks[1] = now();
    // Even an accepted prefix must be stopped before a failed batch can retire.
    const auto completed = aclrtSynchronizeStream(stream);
    ticks[2] = now();
    return code ? code : completed;
}
