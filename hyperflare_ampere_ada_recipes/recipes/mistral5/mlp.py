# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 clamped squared-ReLU MLPs and projection dispatch for Mistral 5 on Ampere and Ada."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_ampere_ada_recipes.components.capabilities import require_ampere_or_ada
from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight, TrellisProjection
from hyperflare_ampere_ada_recipes.components.linear import DenseLinearWeight, PreparedDenseLinear

if TYPE_CHECKING:
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_scale * libdevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``relu(scale * tanh(x.float() / scale)).square().to(x.dtype)``."""
    if not x.is_contiguous():
        raise ValueError("clamped_relu2 requires a contiguous input tensor")
    if clamp_scale <= 0.0:
        raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
    if out is None:
        out = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
            raise ValueError("clamped_relu2 output must match input shape, dtype, device, and contiguity")
    num_elements = x.numel()
    if num_elements == 0:
        return out
    if not x.is_cuda:
        clamped = float(clamp_scale) * torch.tanh(x.float() * (1.0 / float(clamp_scale)))
        out.copy_(torch.relu(clamped).square().to(x.dtype))
        return out
    block_size = 1024
    grid = (triton.cdiv(num_elements, block_size), 1, 1)
    args = (x, out, num_elements, float(clamp_scale), 1.0 / float(clamp_scale))
    options = dict(BLOCK_SIZE=block_size, num_warps=4)
    if torch.compiler.is_compiling():
        launch_triton(_clamped_relu2_kernel, None, args, grid, **options)
    else:
        _clamped_relu2_kernel[grid](*args, **options)
    return out


@weight_container(("parts",))
@dataclass(frozen=True)
class GroupedLinearWeights:
    """Logical group of projections written into contiguous column slices of one output buffer."""

    parts: tuple[EXL3TrellisWeight | DenseLinearWeight | torch.Tensor, ...]
    widths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.parts or len(self.parts) != len(self.widths):
            raise ValueError("GroupedLinearWeights requires matching nonempty parts and widths")
        if any(type(w) is not int or w <= 0 for w in self.widths):
            raise ValueError(f"GroupedLinearWeights widths must be positive integers, got {self.widths!r}")

    @property
    def out_features(self) -> int:
        return sum(self.widths)


@weight_container(("w1", "w2"))
@dataclass(frozen=True)
class UngatedMLPWeights:
    """TP=1 weights for one Mistral 5 dense FFN or shared expert."""

    w1: EXL3TrellisWeight | DenseLinearWeight | torch.Tensor
    w2: EXL3TrellisWeight | DenseLinearWeight | torch.Tensor


class BoundDenseLinear(PreparedDenseLinear):
    """Zero-copy ``PreparedDenseLinear`` adapter bound to a caller-owned output buffer.

    References ``weight.detach().t()`` directly via cuBLAS transpose instead of
    duplicating transposed copies across graph capacities, keeping all weight
    bytes inside the single persistent tensor tracked by ``Mistral5Weights``.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight: DenseLinearWeight | torch.Tensor,
        output: torch.Tensor,
        *,
        name: str = "dense",
    ) -> None:
        spec = weight if isinstance(weight, DenseLinearWeight) else DenseLinearWeight(weight=weight)
        if source.ndim != 2 or output.ndim != 2:
            raise ValueError(f"{name}: BoundDenseLinear requires 2D source and output tensors")
        if source.shape[1] != spec.in_features or output.shape != (source.shape[0], spec.out_features):
            raise ValueError(
                f"{name}: shape mismatch source={tuple(source.shape)} "
                f"weight={(spec.out_features, spec.in_features)} output={tuple(output.shape)}"
            )
        if source.dtype != spec.dtype or output.dtype != spec.dtype:
            raise ValueError(
                f"{name}: dtype mismatch source={source.dtype} weight={spec.dtype} output={output.dtype}"
            )
        if source.device != spec.weight.device or output.device != spec.weight.device:
            raise ValueError(f"{name}: source, weight, and output must share one device")
        if spec.weight.device.type == "cuda":
            require_ampere_or_ada(
                torch.cuda.get_device_capability(spec.weight.device),
                context=name,
            )

        self.name = name
        self.in_features = spec.in_features
        self.out_features = spec.out_features
        self.dtype = spec.dtype
        self.device = spec.weight.device
        self.weight_t = spec.weight.detach().t()
        self.bias = None if spec.bias is None else spec.bias.detach().contiguous()
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self.plan = None

    def functional(self, *, session: PreparationSession | None = None) -> BoundDenseLinear:
        del session
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                tuple(self.output.stride()),
                self.output.dtype,
            )
            self.output = None
        return self

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if output is None:
            if self.output is not None:
                dst = self.output
            else:
                assert self._output_layout is not None
                shape, stride, dtype = self._output_layout
                dst = torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
        else:
            dst = output
        if not dst.is_contiguous():
            raise ValueError(
                f"{self.name}: BoundDenseLinear requires a contiguous output tensor, "
                f"got shape={tuple(dst.shape)} stride={tuple(dst.stride())}"
            )
        return super().__call__(source, output=dst)


class PreparedGroupedProjection:
    """Dispatch a ``GroupedLinearWeights`` tuple into contiguous column slices of one output buffer."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: GroupedLinearWeights,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        activation_mode: str = "auto",
    ) -> None:
        if output.ndim != 2 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError(
                f"{name}: grouped output shape {tuple(output.shape)} does not match "
                f"{(source.shape[0], weight.out_features)}"
            )
        self.name = name
        self.widths = weight.widths
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        parts = []
        offset = 0
        for idx, (part_w, width) in enumerate(zip(weight.parts, weight.widths, strict=True)):
            dst_slice = output[:, offset : offset + width]
            parts.append(
                prepare_projection(
                    source,
                    part_w,
                    dst_slice,
                    session=session,
                    name=f"{name}.part{idx}",
                    workspace=workspace,
                    activation_mode=activation_mode,
                )
            )
            offset += width
        self.parts = tuple(parts)
        self.plan = None

    def functional(self, *, session: PreparationSession) -> PreparedGroupedProjection:
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                tuple(self.output.stride()),
                self.output.dtype,
            )
            self.output = None
            for part in self.parts:
                part.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if output is None:
            if self.output is not None:
                dst = self.output
            else:
                assert self._output_layout is not None
                shape, stride, dtype = self._output_layout
                dst = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            dst = output
        offset = 0
        for part, width in zip(self.parts, self.widths, strict=True):
            part(source, output=dst[:, offset : offset + width])
            offset += width
        return dst


def prepare_projection(
    source: torch.Tensor,
    weight: EXL3TrellisWeight | GroupedLinearWeights | DenseLinearWeight | torch.Tensor,
    output: torch.Tensor,
    *,
    session: PreparationSession,
    name: str,
    workspace: ScratchArena | torch.Tensor | None = None,
    activation_mode: str = "auto",
) -> TrellisProjection | PreparedGroupedProjection | BoundDenseLinear:
    """Prepare an EXL3 trellis, grouped EXL3, or dense BF16 projection."""
    if isinstance(weight, EXL3TrellisWeight):
        return TrellisProjection(
            source,
            weight,
            output,
            session=session,
            name=name,
            workspace=workspace,
            activation_mode=activation_mode,
        )
    if isinstance(weight, GroupedLinearWeights):
        return PreparedGroupedProjection(
            source,
            weight,
            output,
            session=session,
            name=name,
            workspace=workspace,
            activation_mode=activation_mode,
        )
    if isinstance(weight, (DenseLinearWeight, torch.Tensor)):
        return BoundDenseLinear(source, weight, output, name=name)
    raise TypeError(
        f"{name}: unsupported projection weight type {type(weight).__name__}; "
        "expected EXL3TrellisWeight, GroupedLinearWeights, DenseLinearWeight, or torch.Tensor"
    )


@dataclass(frozen=True)
class UngatedMLPScratch:
    """Caller-owned BF16 scratch buffers for one ``PreparedUngatedMLP`` call."""

    projected: torch.Tensor
    intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        intermediate: int,
        device: torch.device | str,
        *,
        buffers=None,
    ) -> UngatedMLPScratch:
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("UngatedMLPScratch dimensions must be positive integers")

        def make(width: int) -> torch.Tensor:
            if buffers is None:
                return torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
            return buffers.zeros((tokens, width), torch.bfloat16)

        return cls(make(intermediate), make(intermediate), make(hidden))

    def rows(self, tokens: int) -> UngatedMLPScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("UngatedMLPScratch rows exceed allocated capacity")
        return UngatedMLPScratch(
            self.projected[:tokens],
            self.intermediate[:tokens],
            self.output[:tokens],
        )


class PreparedUngatedMLP:
    """Prepared BF16 non-gated clamped squared-ReLU MLP for dense FFNs and shared experts."""

    def __init__(
        self,
        source: torch.Tensor,
        w1_weight: EXL3TrellisWeight | DenseLinearWeight | torch.Tensor,
        w2_weight: EXL3TrellisWeight | DenseLinearWeight | torch.Tensor,
        projected: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        activation_mode: str = "auto",
    ) -> None:
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale!r}")
        if (
            source.ndim != 2
            or projected.ndim != 2
            or projected.shape[0] != source.shape[0]
            or output.shape != source.shape
            or intermediate.shape != projected.shape
            or any(
                t.dtype != torch.bfloat16 or t.device != source.device or not t.is_contiguous()
                for t in (source, projected, intermediate, output)
            )
        ):
            raise ValueError("PreparedUngatedMLP buffers require matching contiguous BF16 rows")

        self.clamp_scale = float(clamp_scale)
        self.inv_clamp_scale = 1.0 / self.clamp_scale
        self.projected: torch.Tensor | None = projected
        self.intermediate: torch.Tensor | None = intermediate
        self.output: torch.Tensor | None = output
        self._functional_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        self.w1 = prepare_projection(
            source,
            w1_weight,
            projected,
            session=session,
            name=f"{name}.w1",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.w2 = prepare_projection(
            intermediate,
            w2_weight,
            output,
            session=session,
            name=f"{name}.w2",
            workspace=workspace,
            activation_mode=activation_mode,
        )

        num_elements = projected.numel()
        self._act_block = 1024
        self._act_grid = (triton.cdiv(num_elements, self._act_block), 1, 1) if num_elements > 0 else (0, 1, 1)
        self._act_options = dict(BLOCK_SIZE=self._act_block, num_warps=4)
        self._act_compiled = (
            prepare_triton(
                _clamped_relu2_kernel,
                (projected, intermediate, num_elements, self.clamp_scale, self.inv_clamp_scale),
                self._act_grid,
                **self._act_options,
            ).compiled
            if num_elements > 0 and source.is_cuda
            else None
        )

    def functional(self, *, session: PreparationSession) -> PreparedUngatedMLP:
        """Move intermediate and projection storage to invocation-local allocations."""
        if self._functional_layout is None:
            assert self.projected is not None
            self._functional_layout = (
                tuple(self.projected.shape),
                tuple(self.projected.stride()),
                self.projected.dtype,
            )
            self.w1.functional(session=session)
            self.w2.functional(session=session)
            self.projected = self.intermediate = self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        proj = self.w1(source)
        if self._functional_layout is not None:
            shape, stride, dtype = self._functional_layout
            inter = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        else:
            assert self.intermediate is not None
            inter = self.intermediate
        num_elements = proj.numel()
        if num_elements > 0:
            if source.is_cuda and self._act_compiled is not None:
                args = (proj, inter, num_elements, self.clamp_scale, self.inv_clamp_scale)
                launch_triton(
                    _clamped_relu2_kernel,
                    self._act_compiled,
                    args,
                    self._act_grid,
                    **self._act_options,
                )
            else:
                clamped_relu2(proj, self.clamp_scale, out=inter)
        return self.w2(inter) if output is None else self.w2(inter, output=output)


__all__ = [
    "BoundDenseLinear",
    "GroupedLinearWeights",
    "PreparedGroupedProjection",
    "PreparedUngatedMLP",
    "UngatedMLPScratch",
    "UngatedMLPWeights",
    "clamped_relu2",
    "prepare_projection",
]
