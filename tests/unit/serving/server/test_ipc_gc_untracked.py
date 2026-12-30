# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import gc

import msgspec

from pypto_serving.pd.planner import Geometry
from pypto_serving.pd.protocol import (
    Binding,
    Completion,
    Component,
    Continuation,
    Contract,
    Copy,
    Node,
    Placement,
    Plan,
    Prefix,
    Topology,
    decode,
)
from pypto_serving.pd.transfer import Region
from pypto_serving.serving.server.ipc import (
    ControlCommand,
    ControlResult,
    DecodeRequest,
    NewRequestData,
    PrefillRequest,
    ProfileCommand,
    ProfileResult,
    ReleaseResult,
    ShutdownCommand,
    StepCommand,
    StepResult,
    decode_command,
    decode_control_result,
    decode_profile_result,
    decode_result,
    encode_command,
    encode_control_result,
    encode_profile_result,
    encode_result,
)


def test_ipc_structs_bypass_cyclic_gc_and_roundtrip():
    new_req = NewRequestData("r1", [1, 2, 3], 0.7, 0.9, 50)
    prefill = PrefillRequest("r1", [1, 2], 0, [0, 1])
    decode_req = DecodeRequest("r1", 4, 3, [0, 1])
    step_cmd = StepCommand([new_req], [prefill], [decode_req], ["r0"], step_id=7)
    shutdown_cmd = ShutdownCommand()
    profile_cmd = ProfileCommand(active=True, command_id=2)
    control_cmd = ControlCommand(command_id=3, operation="ping", payload=b"ok")
    step_res = StepResult(new_tokens={"r1": [9]}, step_id=7)
    release_res = ReleaseResult(request_ids=["r0"], step_id=7)
    profile_res = ProfileResult(active=True, command_id=2)
    control_res = ControlResult(command_id=3, payload=b"pong")

    for obj in (
        new_req,
        prefill,
        decode_req,
        step_cmd,
        shutdown_cmd,
        profile_cmd,
        control_cmd,
        step_res,
        release_res,
        profile_res,
        control_res,
    ):
        assert gc.is_tracked(obj) is False

    decoded_step = decode_command(encode_command(step_cmd))
    assert decoded_step == step_cmd
    assert gc.is_tracked(decoded_step) is False
    assert gc.is_tracked(decoded_step.decode_requests[0]) is False

    assert decode_command(encode_command(shutdown_cmd)) == shutdown_cmd
    assert decode_command(encode_command(profile_cmd)) == profile_cmd
    assert decode_command(encode_command(control_cmd)) == control_cmd
    assert decode_result(encode_result(step_res)) == step_res
    assert decode_result(encode_result(release_res)) == release_res
    assert decode_profile_result(encode_profile_result(profile_res)) == profile_res
    assert decode_control_result(encode_control_result(control_res)) == control_res


def test_pd_protocol_structs_bypass_cyclic_gc_and_roundtrip():
    comp = Component("kv", "c2a", "page")
    contract = Contract("v41", "dsv41", "v1", (comp,))
    topo = Topology.for_tp(4, 1)
    node = Node("d0", "decode", "boot1", contract, "reg", topo)
    binding = Binding("req1", ("p0", "b0", "r0"), ("d0", "boot1", "reg"), "abc")
    prefix = Prefix(128, 128, {"c2a": ("h0",)})
    cont = Continuation((1, 2, 3), {"max_new_tokens": 16}, None, None)
    placement = Placement("req1", 0, 0, {"c2a": (0, 1)})
    copy = Copy("kv", 0, 0, 0, 128, 128)
    plan = Plan(binding, "digest", 0, 0, 128, True, ((0, 0),), (copy,), ((0, "kv"),), first_token=5)
    completion = Completion("pdig", ((0, "kv"),))
    geom = Geometry("kv", (0, 1), 16, 128, 64, "bf16")
    region = Region("boot1", 0, "kv", 4096, {"fd": 1})

    for obj in (
        comp,
        contract,
        topo,
        node,
        binding,
        prefix,
        cont,
        placement,
        copy,
        plan,
        completion,
        geom,
        region,
    ):
        assert gc.is_tracked(obj) is False

    decoded_plan = decode(msgspec.msgpack.decode(msgspec.msgpack.encode(plan)), Plan)
    assert decoded_plan == plan
    assert gc.is_tracked(decoded_plan) is False
    assert gc.is_tracked(decoded_plan.copies[0]) is False
