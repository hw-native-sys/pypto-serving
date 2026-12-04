# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.model.deepseek_dspark.prefill_activation import PrefillActivationUploads


def test_staging_clears_previous_groups_after_extent_changes(monkeypatch):
    uploads = PrefillActivationUploads((4, 8, 4, 2))
    uploads.host = torch.zeros(2, *uploads.shape)
    calls = []
    monkeypatch.setattr(uploads, "upload", lambda slot, rows: calls.append((slot, rows)))
    uploads.stage(0, SimpleNamespace(physical_tokens=8, groups=(0,), group_lengths=(8, 0),
                                     packed_offsets=(0,), embeddings=(torch.ones(8, 2),)), 2)
    uploads.stage(0, SimpleNamespace(physical_tokens=4, groups=(1,), group_lengths=(0, 3),
                                     packed_offsets=(0,), embeddings=(torch.full((3, 2), 2),)), 2)
    expected = torch.zeros(4, 4, 4, 2)
    expected[2:, :3].fill_(2)
    torch.testing.assert_close(uploads.staging_view(0, 4), expected)
    assert calls == [(0, 8), (0, 4)]


def test_compact_upload_offsets_and_cancelled_slot_drains_before_overwrite():
    uploads = PrefillActivationUploads((2, 8, 4, 2))
    uploads.host = torch.zeros(2, *uploads.shape)
    uploads.devices = [object(), object()]
    release = Event()
    entered = Event()
    payloads = {}

    def copy(op, payload, *, rank):
        assert op == "upload"
        slot, offset, size = payload
        payloads[slot, rank] = offset, size
        if slot == "0" and rank == 1:
            entered.set()
            assert release.wait(4)

    with ThreadPoolExecutor(max_workers=4) as pool:
        uploads.executor = pool
        uploads.owners = [(SimpleNamespace(call=lambda *a, r=rank: copy(*a, rank=r)), None)
                          for rank in range(2)]
        uploads.upload(0, 4)
        try:
            assert entered.wait(4)
            cancelled_slot_reuse = pool.submit(uploads.staging_view, 0, 8)
            with pytest.raises(TimeoutError):
                cancelled_slot_reuse.result(timeout=.02)
            uploads.upload(1, 8)
            assert uploads.device_tensor(1) is uploads.devices[1]
            assert not cancelled_slot_reuse.done()
        finally:
            release.set()
        assert cancelled_slot_reuse.result().shape == (2, 8, 4, 2)
    short = 4 * 4 * 2 * 4
    full = 2 * short
    assert payloads == {("0", 0): (0, short), ("0", 1): (short, short),
                        ("1", 0): (2 * full, full), ("1", 1): (3 * full, full)}


def test_uncertain_upload_cannot_dispatch_or_overwrite_its_source():
    uploads = PrefillActivationUploads((2, 8, 4, 2))
    unknown = Future()
    unknown.set_exception(RuntimeError("completion unknown"))
    uploads.pending[0].append(unknown)
    with pytest.raises(RuntimeError, match="completion unknown"):
        uploads.device_tensor(0)
    with pytest.raises(RuntimeError, match="completion unknown"):
        uploads.staging_view(0, 8)
    assert uploads.pending[0] == [unknown]
