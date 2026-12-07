# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU contracts for borrowed V4.1 routed FP4 panel views."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pypto import DataType
from pypto.runtime import DeviceTensor, StackedDeviceTensor
from pypto.runtime.runtime_base import Worker

from pypto_serving.model.deepseek_v41.resident_resources import bind_routed_weight_panels


SOURCE_SHAPE = (2, 2, 256, 128)
PANEL_SHAPE = (2, 2, 1, 32768)


def _resident_weights(shape=SOURCE_SHAPE, dtype=torch.uint8):
    shards = []
    for rank in range(shape[0]):
        storage = torch.full((64 + torch.Size(shape[1:]).numel() *
                              torch.empty((), dtype=dtype).element_size(),), rank, dtype=torch.uint8)
        buffer = SimpleNamespace(base=storage.data_ptr(), nbytes=storage.numel(),
                                 tensor=lambda *args: None, storage=storage)
        shards.append(DeviceTensor(buffer.base + 64, shape[1:], dtype, buffer=buffer, byte_offset=64))
    return StackedDeviceTensor(shards, shape, (5, 2))


def _worker(weights):
    def require_owned(source, operation, *, worker_id):
        assert any(source is shard and worker_id == rank
                   for rank, shard in zip(weights.worker_ids, weights.shards, strict=True))

    worker = SimpleNamespace(_require_owned_resident_tensor=require_owned)
    worker.view_tensor = Mock(side_effect=partial(Worker.view_tensor, worker))
    return worker


def _program(name, shape, dtype=DataType.UINT8):
    info = SimpleNamespace(name=name, shape=shape, dtype=dtype)
    return SimpleNamespace(compiled=SimpleNamespace(_get_metadata=lambda: ([info], None, None)))


@pytest.mark.parametrize("name", ["routed_w1", "routed_w2", "routed_w3"])
def test_matching_panel_shape_reuses_resident_tensor(name):
    base = _resident_weights()
    worker = _worker(base)
    arguments = {name: base}

    bound = bind_routed_weight_panels(worker, _program(name, SOURCE_SHAPE), (name,), arguments)

    assert bound[name] is base
    assert arguments[name] is base
    worker.view_tensor.assert_not_called()


@pytest.mark.parametrize("name", ["routed_w1", "routed_w2", "routed_w3"])
def test_panel_reshape_borrows_each_rank_storage(name):
    base = _resident_weights()
    worker = _worker(base)
    arguments = {name: base}

    view = bind_routed_weight_panels(worker, _program(name, PANEL_SHAPE), (name,), arguments)[name]

    assert arguments[name] is base
    assert base.shape == SOURCE_SHAPE
    assert view is not base
    assert view.shape == PANEL_SHAPE
    assert view.dtype == torch.uint8
    assert view.worker_ids == base.worker_ids
    assert worker.view_tensor.call_count == len(base.shards)
    for call, rank, source, shard in zip(worker.view_tensor.call_args_list, base.worker_ids,
                                       base.shards, view.shards, strict=True):
        assert call.args[0] is source
        assert call.args[1] == PANEL_SHAPE[1:]
        assert call.kwargs == {"byte_offset": 0, "worker_id": rank}
        assert shard.shape == PANEL_SHAPE[1:]
        assert shard.buffer is source.buffer
        assert shard.data_ptr == source.data_ptr
        assert shard.byte_offset == source.byte_offset
        assert shard.nbytes == source.nbytes


@pytest.mark.parametrize("shape", [
    (1, 2, 1, 32768),
    (2, 1, 2, 32768),
    (2, 2, 2, 32768),
    (2, 2, 2, 16384),
    (2, 2, 32768),
])
def test_incompatible_panel_shape_is_rejected(shape):
    base = _resident_weights()
    worker = _worker(base)

    with pytest.raises(ValueError, match="routed_w1: incompatible resident FP4 panel view"):
        bind_routed_weight_panels(worker, _program("routed_w1", shape), ("routed_w1",), {"routed_w1": base})

    worker.view_tensor.assert_not_called()


@pytest.mark.parametrize("shape", [SOURCE_SHAPE, PANEL_SHAPE], ids=["reuse", "reshape"])
@pytest.mark.parametrize("source_dtype,expected_dtype", [
    (torch.int8, DataType.UINT8),
    (torch.uint8, DataType.INT8),
])
def test_incompatible_panel_dtype_is_rejected(shape, source_dtype, expected_dtype):
    base = _resident_weights(dtype=source_dtype)
    worker = _worker(base)

    with pytest.raises(ValueError, match="routed_w1: incompatible resident FP4 panel view"):
        bind_routed_weight_panels(worker, _program("routed_w1", shape, expected_dtype),
                                  ("routed_w1",), {"routed_w1": base})

    worker.view_tensor.assert_not_called()
