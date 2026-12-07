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
#include <cstdint>
#include <limits>
#include <new>

namespace {
struct Descriptor {
    aclrtMemFabricHandle fabric;
    uint64_t extent;
    int64_t superpod;
};

struct Mapping {
    void *address = nullptr;
    aclrtDrvMemHandle physical = nullptr;
    bool mapped = false;
};

struct CopyRange {
    uintptr_t source;
    uintptr_t destination;
    size_t length;
};

int superpod_id(int64_t *pod) {
    int32_t device = -1;
    int status = aclrtGetDevice(&device);
    return status ? status : aclrtGetDeviceInfo(device, ACL_DEV_ATTR_SUPER_POD_ID, pod);
}

int release_mapping(Mapping *mapping) {
    if (mapping->mapped) {
        int status = aclrtUnmapMem(mapping->address);
        if (status) return status;
        mapping->mapped = false;
    }
    if (mapping->address) {
        int status = aclrtReleaseMemAddress(mapping->address);
        if (status) return status;
        mapping->address = nullptr;
    }
    if (mapping->physical) {
        int status = aclrtFreePhysical(mapping->physical);
        if (status) return status;
        mapping->physical = nullptr;
    }
    delete mapping;
    return 0;
}

int rollback_mapping(Mapping *mapping, Mapping **owner, int status) {
    int cleanup = release_mapping(mapping);
    if (cleanup) cleanup = release_mapping(mapping);
    if (!cleanup) return status;
    // A non-null owner on error keeps the unfinished rollback reachable.
    *owner = mapping;
    return cleanup;
}

int map_physical(Mapping *mapping, size_t extent) {
    int status = aclrtReserveMemAddress(&mapping->address, extent, 0, nullptr, 1);
    if (!status) status = aclrtMapMem(mapping->address, extent, 0, mapping->physical, 0);
    mapping->mapped = !status;
    return status;
}
}

extern "C" int pd_fabric_descriptor_size() {
    return sizeof(Descriptor);
}

extern "C" int pd_fabric_allocate(size_t used, Descriptor *out, void **address, Mapping **owner) {
    *owner = nullptr;
    Descriptor result{};
    int32_t device = -1;
    int status = aclrtGetDevice(&device);
    if (!status) status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_SUPER_POD_ID, &result.superpod);
    if (status || result.superpod < 0 || result.superpod >= UINT32_MAX) return status ? status : -1;
    // The IPC handle type of a generic Worker allocation cannot be exported as Fabric V2.
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    status = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
    if (status) return status;
    if (!used || !granularity || used > std::numeric_limits<size_t>::max() - (granularity - 1)) return -1;
    const auto extent = ((used + (granularity - 1)) / granularity) * granularity;
    auto *mapping = new (std::nothrow) Mapping();
    if (!mapping) return -1;
    status = aclrtMallocPhysical(&mapping->physical, extent, &prop, 0);
    if (!status) status = map_physical(mapping, extent);
    if (!status) {
        status = aclrtMemExportToShareableHandleV2(mapping->physical,
            ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, &result.fabric);
    }
    if (status) {
        return rollback_mapping(mapping, owner, status);
    }
    result.extent = extent;
    *out = result;
    *address = mapping->address;
    *owner = mapping;
    return 0;
}

extern "C" int pd_fabric_authorize(const Descriptor *input, int32_t *pids, size_t count) {
    Descriptor descriptor = *input;
    return aclrtMemSetPidToShareableHandleV2(&descriptor.fabric, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, pids, count);
}

extern "C" int pd_fabric_map(const Descriptor *input, void **address, size_t *extent, Mapping **out) {
    *out = nullptr;
    int64_t pod = -1;
    int status = superpod_id(&pod);
    if (status || pod != input->superpod || pod < 0 || pod >= UINT32_MAX ||
        !input->extent || input->extent > std::numeric_limits<size_t>::max()) {
        return status ? status : -1;
    }
    auto *mapping = new (std::nothrow) Mapping();
    if (!mapping) return -1;
    Descriptor descriptor = *input;
    status = aclrtMemImportFromShareableHandleV2(&descriptor.fabric, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0,
                                                &mapping->physical);
    if (!status) status = map_physical(mapping, input->extent);
    if (status) {
        return rollback_mapping(mapping, out, status);
    }
    *address = mapping->address;
    *extent = input->extent;
    *out = mapping;
    return 0;
}

extern "C" int pd_fabric_unmap(Mapping *mapping) {
    return release_mapping(mapping);
}

extern "C" int pd_fabric_memcpy(const CopyRange *ranges, size_t count) {
    // Readback on A5 Fabric V2 verified this size on both imported mappings.
    constexpr size_t maxCopyBytes = 512 * 1024;
    for (size_t i = 0; i < count; ++i) {
        const auto &range = ranges[i];
        for (size_t offset = 0; offset < range.length;) {
            const size_t size = std::min(maxCopyBytes, range.length - offset);
            int status = aclrtMemcpy(reinterpret_cast<void *>(range.destination + offset), size,
                reinterpret_cast<const void *>(range.source + offset), size, ACL_MEMCPY_DEFAULT);
            if (status) return status;
            offset += size;
        }
    }
    return 0;
}
