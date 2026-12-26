# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable `ParameterGroup` definitions shared across Ampere/Ada recipes.

Keep this module free of PyTorch, Triton, FlashInfer, and CUDA imports so CLI
help, checkpoint resolution, and memory planning run without a GPU runtime.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterGroup, ParameterScope, param

from .components.capabilities import AMPERE_ADA_CAPABILITIES


@dataclass(frozen=True)
class KvCacheDtypeParameters(ParameterGroup):
    """KV cache precision selector (BF16 or FP8) for Ampere (SM80/SM86) and Ada (SM89)."""

    default_group: ClassVar[str | None] = "memory options"

    dtype: str = param(
        "bf16",
        flag="--kv-cache-dtype",
        choices=("bf16", "fp8"),
        scope=ParameterScope.COMBINE,
        default_label="bf16",
        help="KV cache precision (bf16 or fp8 on SM80/SM86/SM89 via FlashInfer FA2)",
        status_label=lambda v: f"KV {v}",
    )
    supported_dtypes: tuple[str, ...] = ("bf16", "fp8")
    fp8_rank_costs_fn: Callable[[Any, ParameterContext], tuple[int, int]] | None = None

    def validate(self, context: ParameterContext) -> None:
        if self.dtype not in self.supported_dtypes:
            raise UsageError(
                f"--kv-cache-dtype {self.dtype!r} is not supported; expected one of {self.supported_dtypes}"
            )
        if self.dtype == "fp8" and context.gpus:
            if not all(gpu.capability in AMPERE_ADA_CAPABILITIES for gpu in context.gpus):
                raise UsageError(
                    "--kv-cache-dtype fp8 requires Ampere or Ada (SM80, SM86, or SM89)"
                )

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        if self.dtype != "fp8":
            return costs
        if self.fp8_rank_costs_fn is not None:
            state_row_bytes, page_bytes = self.fp8_rank_costs_fn(costs, context)
            return replace(costs, state_row_bytes=state_row_bytes, page_bytes=page_bytes)
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes // 2,
            page_bytes=costs.page_bytes // 2,
        )


__all__ = [
    "KvCacheDtypeParameters",
    "ParameterGroup",
]
