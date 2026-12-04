// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <cstdint>
#include <pto/pto-inst.hpp>

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    using namespace pto;
    auto *source = reinterpret_cast<__gm__ uint32_t *>(args[0]);
    auto *target = reinterpret_cast<__gm__ uint32_t *>(args[1]);
    const int64_t words = args[2] / sizeof(uint32_t);
    constexpr int width = 4096;
    using SpanShape = Shape<1, 1, 1, 1, DYNAMIC>;
    using SpanStride = pto::Stride<width, width, width, width, 1>;
    using Span = GlobalTensor<uint32_t, SpanShape, SpanStride>;
    using Region = Tile<TileType::Vec, uint32_t, 1, width, BLayout::RowMajor, -1, -1>;
    for (int64_t pos = 0; pos < words; pos += width) {
        const int active = words - pos < width ? words - pos : width;
        Region buffer(1, active);
        TASSIGN(buffer, 0);
        Span input(source + pos, SpanShape(1, 1, 1, 1, active), SpanStride());
        Span output(target + pos, SpanShape(1, 1, 1, 1, active), SpanStride());
        TLOAD(buffer, input);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(output, buffer);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    pipe_barrier(PIPE_ALL);
}
