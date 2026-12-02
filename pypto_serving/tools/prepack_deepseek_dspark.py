# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Write an optional DSpark target weight sidecar from a W8A8 checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
import os
import stat
import struct
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO

import torch

from pypto_serving.model.deepseek_dspark.prepacked import (
    DTYPE_CODES,
    FORMAT,
    PREFILL_PREFIX,
    layout_fingerprint,
)
from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore
from pypto_serving.tools.prepack_deepseek_v4 import _load_inputs

_WRITE_CHUNK_BYTES = 64 << 20


def _write_sidecar(
    output: BinaryIO,
    tensors: Mapping[str, torch.Tensor],
    *,
    source_fingerprint: str,
    tp_size: int,
) -> None:
    # Safetensors uses consecutive little-endian payloads. Lay out wider dtypes
    # first to keep each tensor aligned without leaving gaps in the buffer.
    if sys.byteorder != "little":
        raise ValueError("DSpark prepacking requires a little-endian host")
    ordered_names = sorted(tensors, key=lambda name: -tensors[name].element_size())
    header = {}
    layout = {}
    offset = 0
    for name in ordered_names:
        tensor = tensors[name]
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"DSpark packed weight {name} must be a contiguous CPU tensor")
        dtype, shape = DTYPE_CODES[tensor.dtype], tuple(tensor.shape)
        end = offset + tensor.nbytes
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        layout[name] = (dtype, shape)
        offset = end
    header["__metadata__"] = {
        "format": FORMAT,
        "source_fingerprint": source_fingerprint,
        "tp_size": str(tp_size),
        "layout_fingerprint": layout_fingerprint(layout),
    }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    output.write(struct.pack("<Q", len(encoded)))
    output.write(encoded)

    # A byte view avoids serializing the entire bank (or a single giant
    # routed-expert slab) into another allocation.
    for name in ordered_names:
        data = memoryview(tensors[name].view(torch.uint8).reshape(-1).numpy())
        for start in range(0, len(data), _WRITE_CHUNK_BYTES):
            output.write(data[start : start + _WRITE_CHUNK_BYTES])


def build_sidecar(model_dir: Path, *, ranks: int, tp_size: int, output: Path) -> None:
    """Pack the online target layout and atomically publish a new file."""
    if os.path.lexists(output):
        raise FileExistsError(f"DSpark prepacked weights already exist at {output}")
    config, weight_map = _load_inputs(model_dir)
    num_layers = int(config["num_hidden_layers"])
    ratios = tuple(int(value) for value in config["compress_ratios"][:num_layers])
    if num_layers <= 0 or len(ratios) != num_layers:
        raise ValueError("compress_ratios must contain an entry for each hidden layer")
    if ranks <= 0 or tp_size not in (1, 2, 4) or ranks % tp_size:
        raise ValueError("DSpark rank count must be a positive multiple of TP (1, 2 or 4)")
    store = DSparkWeightStore(model_dir=model_dir, weight_map=weight_map)
    layout = {
        "ranks": ranks,
        "n_routed_experts": int(config.get("n_routed_experts", 256)),
        "compress_ratios": ratios,
        "num_hash_layers": int(config.get("num_hash_layers", 3)),
    }
    started = time.perf_counter()
    source_fingerprint = store.packed_stacked_layer_weights_fingerprint(**layout)
    output_mode = 0o666
    for shard_name in set(weight_map.values()):
        output_mode &= stat.S_IMODE((model_dir / shard_name).stat().st_mode)
    weights = store.load_stacked_layer_weights(**layout, tp_size=tp_size, use_prepacked=False)
    tensors = {
        **weights.tensors,
        **{f"{PREFILL_PREFIX}{name}": tensor for name, tensor in weights.prefill_tensors.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            _write_sidecar(temporary, tensors, source_fingerprint=source_fingerprint, tp_size=tp_size)
            temporary.flush()
            os.fsync(temporary.fileno())
        if store.packed_stacked_layer_weights_fingerprint(**layout) != source_fingerprint:
            raise ValueError("DSpark source shards changed during prepacking")
        os.chmod(temporary_path, output_mode)
        # A same-filesystem link publishes the completed file atomically and
        # fails if another writer has already published this output name.
        os.link(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Wrote {output} ({output.stat().st_size / (1 << 30):.3f} GiB) in {time.perf_counter() - started:.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="DeepSeek V4 Flash W8A8 checkpoint directory")
    parser.add_argument("--ranks", type=int, choices=(8, 16), required=True, help="Serving expert parallel ranks")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=4, help="Serving tensor parallel group size")
    parser.add_argument("--output", type=Path, required=True, help="new sidecar path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    build_sidecar(args.model_dir, ranks=args.ranks, tp_size=args.tp, output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
