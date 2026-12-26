# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 RMS normalization backed by ``b12x.norm.torch_rmsnorm``."""

from __future__ import annotations

import torch
from b12x.norm import torch_rmsnorm
from b12x.preparation import PreparedCall

from ignition.preparation.tuning import declare


class PreparedTorchRMSNorm:
    """Caller-owned BF16 RMSNorm with Torch-compatible FP32 reduction order."""

    def __init__(self, source, weight, output, *, eps, session, name):
        self.weight, self.output = weight, output
        self.eps = torch.finfo(torch.float32).eps if eps is None else float(eps)
        query = torch_rmsnorm.query_from_call(source, weight, out=output, eps=self.eps)
        self.plan = torch_rmsnorm.plan(query, device=source.device)
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, weight, out=output, eps=self.eps),
                        output=output,
                    ),
                ),
            ),
        )

    def functional(self, *, session):
        del session
        self.output_layout = (
            tuple(self.output.shape),
            tuple(self.output.stride()),
            self.output.dtype,
        )
        self.output = None
        return self

    def __call__(self, source):
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(
                shape, stride, dtype=dtype, device=source.device
            )
        torch.ops.b12x.torch_rmsnorm(
            source, self.weight, output, self.eps, self.plan.handle
        )
        return output


__all__ = ["PreparedTorchRMSNorm"]
