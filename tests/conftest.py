# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest


@pytest.fixture(autouse=True)
def _reset_pd_diag_cache():
    from pypto_serving.observability import pd_diag

    pd_diag.refresh()
    yield


@pytest.fixture(scope="session")
def qwen38_engine():
    """Load the checkpoint once when accuracy and serving run together."""
    from tests.test_qwen38_accuracy import running_qwen38_engine

    with running_qwen38_engine() as running:
        yield running
