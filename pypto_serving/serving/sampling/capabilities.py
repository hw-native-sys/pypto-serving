# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sampling capabilities shared by request admission and worker routing."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SamplingCapabilities:
    prefill_stop_mask: Literal["host", "device"] = "host"
    decode_stop_mask: Literal["host", "device"] = "host"
    honor_min_tokens: bool = True
    top_p_on_device: bool = False
    supports_top_k: bool = True
    supports_stochastic_speculation: bool = False
    constraint_mode: Literal["none", "host", "device"] = "none"

    def stop_mask_on_device(self, phase: Literal["prefill", "decode"]) -> bool:
        return getattr(self, f"{phase}_stop_mask") == "device"

    def validate(self, config=None, *, top_k: int | None = None) -> None:
        """Reject sampling options unsupported by this executor path."""
        effective_top_k = top_k if config is None else getattr(config, "top_k", None)
        if effective_top_k is not None and not self.supports_top_k:
            raise ValueError("top_k is not supported by this model")


def sampling_capabilities(executor_cls: str, num_speculative_tokens: int) -> SamplingCapabilities:
    """Declare the stop-mask path for each serving executor configuration."""
    if executor_cls == "PyptoDeepSeekV4DSparkExecutor":
        return SamplingCapabilities(
            prefill_stop_mask="device", decode_stop_mask="device", constraint_mode="device",
        )
    if executor_cls == "PyptoDeepSeekV4Executor":
        # The V4 MTP fused sampler does not yet accept a stop-token mask.
        return SamplingCapabilities(honor_min_tokens=num_speculative_tokens == 0)
    if executor_cls in ("PyptoDeepSeekV41Executor", "PyptoDeepSeekV41A3Executor"):
        return SamplingCapabilities(
            honor_min_tokens=num_speculative_tokens == 0,
            top_p_on_device=executor_cls == "PyptoDeepSeekV41Executor",
            supports_top_k=False,
            supports_stochastic_speculation=num_speculative_tokens > 0,
            constraint_mode=(
                "host"
                if (
                    executor_cls == "PyptoDeepSeekV41A3Executor"
                    or num_speculative_tokens == 0
                )
                else "none"
            ),
        )
    if executor_cls in ("PyptoQwen14BExecutor", "PyptoGlm53Executor", "PyptoQwen38Executor"):
        return SamplingCapabilities()
    raise ValueError(f"sampling capabilities are not declared for {executor_cls!r}")
