# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only JIT precompilation for DeepSeek V4.1 A3 W8A8 serving programs."""

from __future__ import annotations

import argparse
from pathlib import Path

from .lib_loader import (
    build_a3_run_config,
    compile_a3_programs,
    load_w8a8_modules,
    select_fused_dspark_capacity,
    supports_fused_dspark,
)
from .weights import AttentionFormat


def precompile_v41_a3_programs(
    *,
    checkpoint: str | Path | None = None,
    input_dtype: str = "I8",
    rms_norm_eps: float = 1e-6,
    routed_weight_dtype: str = "I8",
    tp_size: int = 4,
    dp_size: int = 4,
    ep_size: int = 16,
    request_slots: int = 12,
    decode_capacity: int = 16,
    phases: tuple[str, ...] = ("prefill", "decode"),
    dspark: bool = False,
    capture_prefill_tail: bool = False,
    engram_storage: str = "host",
    fused_moe: bool | None = None,
    lib_root: str | Path | None = None,
    pypto_build_dir: str | None = None,
) -> dict[str, object]:
    """Compile A3 prefill/decode and optional DSpark L3 programs on CPU into PyPTO's JIT cache."""
    attention_format = (
        AttentionFormat.read(checkpoint)
        if checkpoint is not None
        else AttentionFormat(
            input_dtype=input_dtype,
            rms_norm_eps=rms_norm_eps,
            routed_weight_dtype=routed_weight_dtype,
        )
    )
    include_context = bool(dspark or capture_prefill_tail)
    include_drafter = bool(dspark and "decode" in phases)
    include_fused_dspark = supports_fused_dspark(
        speculative=dspark,
        has_decode="decode" in phases,
        tp_size=tp_size,
        engram_storage=engram_storage,
    )
    if include_fused_dspark:
        effective_decode_cap = select_fused_dspark_capacity(request_slots, tp_size=tp_size)
    else:
        effective_decode_cap = 80 if (dspark and "decode" in phases) else decode_capacity
    modules = load_w8a8_modules(
        attention_format=attention_format,
        tp_size=tp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        request_slots=request_slots,
        decode_capacity=effective_decode_cap,
        capture_decode_taps=include_drafter,
        phases=phases,
        include_dspark_context=include_context,
        include_dspark_drafter=include_drafter,
        include_fused_dspark=include_fused_dspark,
        engram_storage=engram_storage,
        fused_moe=fused_moe,
        lib_root=lib_root,
    )
    run_config = build_a3_run_config(
        device_ids=list(range(ep_size)),
        pypto_build_dir=pypto_build_dir,
        include_prefill="prefill" in phases,
        routed_int4=bool(
            getattr(modules.get("config"), "ROUTED_INT4", attention_format.routed_weight_dtype == "I4")
        ),
    )
    return compile_a3_programs(
        modules,
        run_config=run_config,
        phases=phases,
        tp_size=tp_size,
        include_dspark_context=include_context,
        include_dspark_drafter=include_drafter,
        include_fused_dspark=include_fused_dspark,
        canonicalize_devices=True,
        warmup=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--input-dtype", choices=["I8", "BF16"], default="I8")
    parser.add_argument("--rms-norm-eps", type=float, default=1e-6)
    parser.add_argument("--routed-dtype", choices=["I8", "I4"], default="I8")
    parser.add_argument("--tp", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--dp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=16)
    parser.add_argument("--request-slots", type=int, default=12)
    parser.add_argument("--decode-capacity", type=int, choices=[16, 32, 80], default=16)
    parser.add_argument("--phase", choices=["all", "prefill", "decode"], default="all")
    parser.add_argument("--dspark", action="store_true", help="Compile DSpark K=5 speculative programs")
    parser.add_argument(
        "--engram-storage",
        choices=("host", "device"),
        default="host",
        help="Engram table lookup placement for A3 (default: host).",
    )
    parser.add_argument(
        "--capture-prefill-tail",
        action="store_true",
        help="Compile DSpark context stage for PD Prefill tail capture",
    )
    parser.add_argument(
        "--fused-moe",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable FusedDeepMoE for decode-only precompilation (default: PYPTO_V41_A3_FUSED_MOE).",
    )
    parser.add_argument("--lib-root", type=Path, default=None)
    parser.add_argument("--build-dir", type=str, default=None)
    args = parser.parse_args(argv)
    phases = ("prefill", "decode") if args.phase == "all" else (args.phase,)
    precompile_v41_a3_programs(
        checkpoint=args.checkpoint,
        input_dtype=args.input_dtype,
        rms_norm_eps=args.rms_norm_eps,
        routed_weight_dtype=args.routed_dtype,
        tp_size=args.tp,
        dp_size=args.dp,
        ep_size=args.ep,
        request_slots=args.request_slots,
        decode_capacity=args.decode_capacity,
        phases=phases,
        dspark=args.dspark,
        capture_prefill_tail=args.capture_prefill_tail,
        engram_storage=args.engram_storage,
        fused_moe=args.fused_moe,
        lib_root=args.lib_root,
        pypto_build_dir=args.build_dir,
    )


if __name__ == "__main__":
    main()
