# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind the packed A3 ABI to the single graph owned by a PD worker."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import torch


@contextmanager
def open_role_session(role, args, devices, weights, engram, request_slots):
    from models.deepseek_v4_1_flash_a3.config import FLASH
    from models.deepseek_v4_1_flash_a3.device_views import resident_graph_argument
    from models.deepseek_v4_1_flash_a3.host import prepare_resident_inputs
    from models.deepseek_v4_1_flash_a3.packed import PackedSession
    from models.deepseek_v4_1_flash_a3.replay import DecodeInputs
    from models.deepseek_v4_1_flash_a3.utils import DECODE_CACHE_NAMES, prepare_decode_inputs
    from pypto.backend import BackendType
    from pypto.ir import DistributedConfig
    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
    from pypto.runtime import DeviceTensor, ExecutionMode, RunConfig
    from pypto.runtime.distributed_runner import DistributedWorker

    decode = role == "decode"
    capacity = args.decode_capacity if decode else args.capacity
    directory = args.decode_runtime_dir if decode else args.runtime_dir
    config = RunConfig(backend_type=BackendType.Ascend910B, execution_mode=ExecutionMode.ONBOARD,
                       distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
                       ring_heap=(4 << 30, 4 << 30, 2 << 30, 1 << 30), ring_dep_pool=131072)
    program = DistributedCompiledProgram.from_dir(directory, backend_type=config.backend_type,
        execution_mode=config.execution_mode, distributed_config=config.distributed_config)
    params = list(program._get_metadata()[0])
    names = [p.name.removesuffix("__ssa_v0") for p in params]
    reserve = names[-1] == "execute_layers"
    if reserve:
        params.pop()
        names.pop()

    native = prepare_resident_inputs(weights, [], capacity, max_seq_len=args.context_capacity,
                                     engram=engram, request_slots=request_slots)
    caches = {name: native[name] for name in DECODE_CACHE_NAMES.values()}
    rope = (native["freqs_cos"], native["freqs_sin"])
    template = prepare_decode_inputs(native) if decode else native
    inputs = {name: template[name] for name in names if name in template and name not in caches
              and name not in ("freqs_cos", "freqs_sin")}
    host_io = {"logits": torch.empty((1, FLASH.vocab_size), dtype=torch.float32).share_memory_()}
    for name, cache in caches.items():
        host_io["reset_" + name] = cache[0, 0].clone().share_memory_()
    counts = {}
    images = None
    if decode:
        images = DecodeInputs(inputs)
        counts = {name: torch.zeros(len(devices), dtype=torch.int32).share_memory_()
                  for name in ("moe_num_tokens", "attention_num_tokens")}
    else:
        for name, field in inputs.items():
            host_io["prefill_" + name] = torch.empty((2, *field.shape), dtype=field.dtype).share_memory_()

    inherited = [*counts.values(), *host_io.values()]
    if images is not None:
        inherited.append(images.images)
    # PackedSession reads the native table shapes from slot zero even in Decode.
    host_io["idle_inputs"] = (native if decode else inputs, inputs if decode else {})
    outputs = {"x_hc_out": ((capacity, FLASH.hc_mult, FLASH.hidden_size), torch.float32),
               "attn_hc_out": ((capacity, FLASH.hc_mult, FLASH.hidden_size), torch.float32),
               "pre_mix_out": ((capacity, FLASH.hc_mult), torch.float32),
               "logits": ((16, FLASH.vocab_size), torch.float32), "sampled_ids": ((16, 8), torch.int32)}
    with DistributedWorker([program], config, persistent=True, reset_persistent_windows=False,
                           inherited_host_tensors=inherited) as runtime:
        ranks = []
        native_ranks = []
        for rank in range(len(devices)):
            local = {name: runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)
                     for name, value in caches.items()}
            native_ranks.append(local)
            fields = images.bind(runtime, rank) if decode else {}
            handles = {}
            for name in names:
                if name in counts:
                    continue
                if name in local:
                    tensor = local[name]
                elif name in DECODE_CACHE_NAMES:
                    value = local[DECODE_CACHE_NAMES[name]]
                    shape = (value.shape[0] * value.shape[1], *value.shape[2:])
                    tensor = DeviceTensor(value.data_ptr, shape, value.dtype, buffer=value.buffer)
                elif name in weights.tensor_layouts:
                    tensor = runtime.alloc_tensor(*weights.tensor_layouts[name], worker_id=rank)
                elif name in outputs:
                    tensor = runtime.alloc_tensor(*outputs[name], worker_id=rank)
                elif name in fields:
                    tensor = fields[name]
                else:
                    value = template[name]
                    tensor = runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)
                handles[name] = tensor
            ranks.append(handles)

        with ThreadPoolExecutor(max_workers=8) as uploads:
            futures = [uploads.submit(weights.upload, runtime, rank, handles) for rank, handles in enumerate(ranks)]
            for future in futures:
                future.result()
        arguments = {name: resident_graph_argument([r[name] for r in ranks], tuple(range(len(devices))), param)
                     for name, param in zip(names, params, strict=True) if name not in counts}
        arguments.update(counts)
        if reserve:
            runtime.run(program, *(arguments[name] for name in names), 0, config=config)
            names.append("execute_layers")
            arguments["execute_layers"] = 1
        index = int(decode)
        graphs = SimpleNamespace(runtime=runtime, config=config, programs={index: program}, names={index: names},
                                 arguments={index: arguments}, ranks={0: native_ranks, index: ranks},
                                 weights=weights, engram=engram, host_cache=[caches] * len(devices),
                                 host_io=host_io, decode_inputs=images, rope_tables=rope)
        class RolePackedSession(PackedSession):
            prepared_groups = None

            def advance_prepared(self, phase, queries, groups):
                self.prepared_groups = groups
                try:
                    return self.advance_batch(phase, queries)
                finally:
                    self.prepared_groups = None

            def _inputs(self, group, index, capacity):
                if group and self.prepared_groups is not None:
                    dp = group[0][0].handle.dp
                    return self.prepared_groups[dp].bind(self, group, bool(index))
                return super()._inputs(group, index, capacity)

        packed = RolePackedSession(graphs, request_slots, args.context_capacity, (args.capacity, args.decode_capacity))
        try:
            yield packed
        finally:
            packed.failed = True
            for record in packed.history.values():
                engram.history.pop(record.handle, None)
