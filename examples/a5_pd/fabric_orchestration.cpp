// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "orchestration_api.h"

namespace {
constexpr int CopiesPerSubmission = 16;
}

extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig pd_fabric_store_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 1 + 3 * CopiesPerSubmission};
}

__attribute__((visibility("default"))) void pd_fabric_store(const ChipTaskArgs &args) {
    for (unsigned i = 0; i < args.scalar(0) && i < CopiesPerSubmission; ++i) {
        CoreTaskArgs copy;
        for (unsigned j = 0; j < 3; ++j) {
            copy.add_scalar(args.scalar(1 + 3 * i + j));
        }
        rt_submit_aiv_task(0, copy);
    }
}
}
