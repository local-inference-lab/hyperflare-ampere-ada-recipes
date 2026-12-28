# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe linear projections for Ampere (SM80/SM86) and Ada (SM89).

Provides reusable prepared linear operators backed by cuBLAS/cuBLASLt for
unquantized BF16/FP16 weights and by ``humming-kernels`` for Ampere
(W4A16/W8A16/W8A8/W4A8/MXFP4/NVFP4) and Ada (plus native FP8 E4M3/E5M2)
quantized weights:

- ``DenseLinearWeight`` / ``PreparedDenseLinear``: pre-transposed persistent
  BF16/FP16 projections dispatched with zero runtime allocation into
  caller-owned output buffers.
- ``HummingLinearWeight`` / ``PreparedHummingLinear``: ``humming-kernels``
  projections whose weight repacking, SM8x heuristic selection, cubin
  compilation, and persistent split-K/stream-K lock allocation finish during
  preparation before CUDA graph capture.
- ``prepare_linear``: unified factory dispatching by weight representation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ignition.preparation.rebuild_manifest import weight_container

from .capabilities import require_ampere_or_ada, sm_version, supports_native_fp8

_DENSE_DTYPES = (torch.bfloat16, torch.float16)
_FP8_HUMMING_DTYPE_STRS = frozenset({"float8e4m3", "float8e5m2"})
_DEFAULT_LOCK_ELEMENTS = 131_072


@weight_container(("weight", "bias"))
@dataclass(frozen=True)
class DenseLinearWeight:
    """Unquantized BF16/FP16 linear weight ``[out_features, in_features]`` with optional bias."""

    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.weight.ndim != 2:
            raise ValueError(f"DenseLinearWeight expects 2D [out, in] weight, got shape {tuple(self.weight.shape)}")
        if self.weight.dtype not in _DENSE_DTYPES:
            raise ValueError(
                f"DenseLinearWeight expects dtype in {_DENSE_DTYPES}, got {self.weight.dtype}"
            )
        if self.weight.shape[0] <= 0 or self.weight.shape[1] <= 0:
            raise ValueError(f"DenseLinearWeight dimensions must be positive, got {tuple(self.weight.shape)}")
        if self.bias is not None:
            if self.bias.ndim != 1 or self.bias.shape[0] != self.weight.shape[0]:
                raise ValueError(
                    f"DenseLinearWeight bias must have shape ({self.weight.shape[0]},), got {tuple(self.bias.shape)}"
                )
            if self.bias.dtype != self.weight.dtype:
                raise ValueError(
                    f"DenseLinearWeight bias dtype {self.bias.dtype} must match weight dtype {self.weight.dtype}"
                )

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype


@dataclass(frozen=True)
class HummingLinearWeight:
    """Quantized linear checkpoint tensors and schema targeting ``humming-kernels``."""

    shape_n: int
    shape_k: int
    weight: torch.Tensor
    weight_scale: torch.Tensor
    weight_schema: Any
    input_schema: Any | None = None
    weight_scale_2: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    input_scale: torch.Tensor | None = None
    input_scale_2: torch.Tensor | None = None
    torch_dtype: torch.dtype = torch.bfloat16
    pad_n_to_multiple: int = 1
    pad_k_to_multiple: int = 1
    hadamard_block_size: int | None = None
    already_transformed: bool = False

    def __post_init__(self) -> None:
        if self.shape_n <= 0 or self.shape_k <= 0:
            raise ValueError(
                f"HummingLinearWeight shape_n and shape_k must be positive, got ({self.shape_n}, {self.shape_k})"
            )
        if self.torch_dtype not in _DENSE_DTYPES:
            raise ValueError(
                f"HummingLinearWeight torch_dtype must be in {_DENSE_DTYPES}, got {self.torch_dtype}"
            )
        if self.pad_n_to_multiple <= 0 or self.pad_k_to_multiple <= 0:
            raise ValueError("pad_n_to_multiple and pad_k_to_multiple must be positive integers")
        if self.hadamard_block_size is not None and (
            self.hadamard_block_size <= 0 or (self.hadamard_block_size & (self.hadamard_block_size - 1)) != 0
        ):
            raise ValueError(
                f"hadamard_block_size must be a positive power of two, got {self.hadamard_block_size!r}"
            )
        if self.bias is not None and (self.bias.ndim != 1 or self.bias.shape[0] != self.shape_n):
            raise ValueError(
                f"HummingLinearWeight bias must have shape ({self.shape_n},), got {tuple(self.bias.shape)}"
            )

    def raw_tensors(self) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {
            "weight": self.weight,
            "weight_scale": self.weight_scale,
        }
        for name in ("weight_scale_2", "zero_point", "bias", "input_scale", "input_scale_2"):
            value = getattr(self, name)
            if value is not None:
                tensors[name] = value
        return tensors


def validate_humming_capability_contract(
    *,
    a_dtype_str: str,
    b_dtype_str: str,
    c_dtype_str: str,
    shape_n: int,
    shape_k: int,
    capability: tuple[int, int],
    context: str = "Humming GEMM",
) -> None:
    """Validate that a Humming layer precision contract is legal on the target SM80/SM86/SM89 GPU."""
    cap = require_ampere_or_ada(capability, context=context)
    if shape_n <= 0 or shape_k <= 0:
        raise ValueError(f"{context}: shape_n ({shape_n}) and shape_k ({shape_k}) must be positive")
    if c_dtype_str not in ("bfloat16", "float16"):
        raise ValueError(f"{context}: output dtype must be bfloat16 or float16, got {c_dtype_str!r}")
    if a_dtype_str in _FP8_HUMMING_DTYPE_STRS and not supports_native_fp8(cap):
        raise ValueError(
            f"{context}: native FP8 activation dtype {a_dtype_str!r} requires Ada SM89, "
            f"got Ampere SM{cap[0]}{cap[1]}"
        )
    if not b_dtype_str:
        raise ValueError(f"{context}: weight dtype must be non-empty")


@weight_container(("weight_t", "bias"))
class PreparedDenseLinear:
    """CUDA-graph-safe cuBLAS/cuBLASLt BF16/FP16 linear projection into caller-owned output."""

    def __init__(
        self,
        weight: DenseLinearWeight | torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        persist: bool = True,
    ) -> None:
        if isinstance(weight, torch.Tensor):
            spec = DenseLinearWeight(weight=weight, bias=bias)
        elif isinstance(weight, DenseLinearWeight):
            if bias is not None and weight.bias is not None:
                raise ValueError("bias provided both on DenseLinearWeight and as an argument")
            spec = DenseLinearWeight(weight=weight.weight, bias=bias if bias is not None else weight.bias)
        else:
            raise TypeError(f"expected DenseLinearWeight or torch.Tensor, got {type(weight).__name__}")

        self.in_features = spec.in_features
        self.out_features = spec.out_features
        self.dtype = spec.dtype
        self.device = spec.weight.device
        if self.device.type == "cuda":
            require_ampere_or_ada(
                torch.cuda.get_device_capability(self.device),
                context="PreparedDenseLinear",
            )

        weight_t = spec.weight.detach().t().contiguous()
        bias_t = None if spec.bias is None else spec.bias.detach().contiguous()
        if persist and self.device.type == "cuda":
            from ignition.preparation.persistent import persistent_copy

            self.weight_t = persistent_copy(weight_t)
            self.bias = None if bias_t is None else persistent_copy(bias_t)
        else:
            self.weight_t = weight_t
            self.bias = bias_t

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if source.ndim < 2 or source.shape[-1] != self.in_features:
            raise ValueError(
                f"PreparedDenseLinear expected input [..., {self.in_features}], got {tuple(source.shape)}"
            )
        if source.dtype != self.dtype or source.device != self.device:
            raise ValueError(
                f"PreparedDenseLinear expected ({self.dtype}, {self.device}), got ({source.dtype}, {source.device})"
            )
        x2d = source.reshape(-1, self.in_features)
        expected_shape = (*source.shape[:-1], self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedDenseLinear output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedDenseLinear requires contiguous output storage")
            out = output
        out2d = out.view(-1, self.out_features)
        if out2d.shape[0] == 0:
            return out
        if self.bias is None:
            torch.mm(x2d, self.weight_t, out=out2d)
        else:
            torch.addmm(self.bias, x2d, self.weight_t, out=out2d)
        return out


def _normalize_humming_schemas_and_tensors(
    *,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any | None,
    raw_tensors: dict[str, torch.Tensor],
    num_experts: int | None,
    pad_n_to_multiple: int,
    pad_k_to_multiple: int,
    has_bias: bool,
    torch_dtype: torch.dtype,
    device: torch.device,
    capability: tuple[int, int],
    already_transformed: bool,
    context: str,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Convert checkpoint schema/tensors to Humming layout, validate capability, and repack."""
    from humming.schema import BaseInputSchema, BaseWeightSchema, HummingInputSchema, HummingWeightSchema
    from humming.transform import (
        prepare_fp16_e8m0_scale,
        prepare_layer_config,
        transform_humming_tensors,
    )

    w_schema = BaseWeightSchema.from_dict(weight_schema) if isinstance(weight_schema, Mapping) else weight_schema
    if input_schema is None:
        i_schema: Any = HummingInputSchema()
    elif isinstance(input_schema, Mapping):
        i_schema = BaseInputSchema.from_dict(input_schema)
    else:
        i_schema = input_schema

    tensors = dict(raw_tensors)
    if not already_transformed:
        humming_in_schema = i_schema.to_humming_schema(torch_dtype)
        input_dtype = humming_in_schema.a_dtype
        convert_symmetric_integer = input_dtype is None or input_dtype.is_floating_point_type
        if not isinstance(w_schema, HummingWeightSchema):
            w_schema, weight_tensors = w_schema.convert_humming(
                tensors=tensors,
                shape_n_stacks=[shape_n],
                shape_k_stacks=[shape_k],
                param_dtype=torch_dtype,
                num_experts=num_experts,
                device=device,
                convert_symmetric_integer=convert_symmetric_integer,
                allow_inplace=False,
            )
            tensors = {**tensors, **weight_tensors}
        if not isinstance(i_schema, HummingInputSchema):
            i_schema, input_tensors = i_schema.convert_humming(
                tensors=tensors,
                shape_n_stacks=[shape_n],
                shape_k_stacks=[shape_k],
                param_dtype=torch_dtype,
                num_experts=num_experts,
                device=device,
                allow_inplace=False,
            )
            tensors = {**tensors, **input_tensors}
        if convert_symmetric_integer:
            w_schema, sym_tensors = w_schema.convert_symmetric_integer_weight(
                tensors, allow_inplace=False
            )
            tensors = {**tensors, **sym_tensors}

    layer_config = prepare_layer_config(
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=w_schema,
        input_schema=i_schema,
        num_experts=num_experts,
        pad_n_to_multiple=pad_n_to_multiple,
        pad_k_to_multiple=pad_k_to_multiple,
        has_bias=has_bias,
        torch_dtype=torch_dtype,
        device=device,
        tensors=tensors,
        allow_inplace=False,
    )
    validate_humming_capability_contract(
        a_dtype_str=layer_config.a_dtype.dtype_str,
        b_dtype_str=layer_config.b_dtype.dtype_str,
        c_dtype_str=layer_config.c_dtype.dtype_str,
        shape_n=layer_config.shape_n,
        shape_k=layer_config.shape_k,
        capability=capability,
        context=context,
    )
    if layer_config.sm_version is not None and int(layer_config.sm_version) != sm_version(capability):
        raise ValueError(
            f"{context}: sm_version {layer_config.sm_version} does not match device SM{capability[0]}{capability[1]}"
        )

    if not already_transformed:
        layer_config, tensors = prepare_fp16_e8m0_scale(layer_config, tensors)
        tensors = transform_humming_tensors(
            layer_config,
            tensors,
            already_padded=False,
            allow_inplace=False,
        )
    return layer_config, tensors


@weight_container(
    ("weight", "weight_scale", "weight_scale_2", "zero_point", "bias", "input_scale", "input_scale_2")
)
class PreparedHummingLinear:
    """CUDA-graph-safe ``humming-kernels`` dense linear projection for SM80, SM86, and SM89."""

    def __init__(
        self,
        weight: HummingLinearWeight,
        *,
        device: torch.device | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        tuning_config: dict[str, Any] | list[Any] | None = None,
        locks: torch.Tensor | None = None,
        lock_elements: int = _DEFAULT_LOCK_ELEMENTS,
        warmup_tokens: int = 1,
    ) -> None:
        from humming.config import ComputeConfig, GemmType
        from humming.kernel.humming import HummingKernel
        from humming.tune import get_heuristics_config
        from ignition.preparation.persistent import persistent_copy, persistent_empty

        if not isinstance(weight, HummingLinearWeight):
            raise TypeError(f"expected HummingLinearWeight, got {type(weight).__name__}")
        target_device = torch.device(weight.weight.device if device is None else device)
        if target_device.type != "cuda":
            raise ValueError(f"PreparedHummingLinear requires a CUDA device, got {target_device}")

        capability = require_ampere_or_ada(
            torch.cuda.get_device_capability(target_device),
            context="PreparedHummingLinear",
        )
        raw_tensors = {
            k: v.to(device=target_device) for k, v in weight.raw_tensors().items()
        }
        layer_config, transformed = _normalize_humming_schemas_and_tensors(
            shape_n=weight.shape_n,
            shape_k=weight.shape_k,
            weight_schema=weight.weight_schema,
            input_schema=weight.input_schema,
            raw_tensors=raw_tensors,
            num_experts=None,
            pad_n_to_multiple=weight.pad_n_to_multiple,
            pad_k_to_multiple=weight.pad_k_to_multiple,
            has_bias=weight.bias is not None,
            torch_dtype=weight.torch_dtype,
            device=target_device,
            capability=capability,
            already_transformed=weight.already_transformed,
            context="PreparedHummingLinear",
        )

        self.device = target_device
        self.capability = capability
        self.in_features = int(weight.shape_k)
        self.out_features = int(weight.shape_n)
        self.dtype = weight.torch_dtype
        self.hadamard_block_size = weight.hadamard_block_size
        self.layer_config = layer_config
        self.layer_config_str = layer_config.to_str()

        self.weight = persistent_copy(transformed["weight"].contiguous())
        self.weight_scale = persistent_copy(transformed["weight_scale"].contiguous())
        self.weight_scale_2 = (
            None if transformed.get("weight_scale_2") is None
            else persistent_copy(transformed["weight_scale_2"].contiguous())
        )
        self.zero_point = (
            None if transformed.get("zero_point") is None
            else persistent_copy(transformed["zero_point"].contiguous())
        )
        self.bias = (
            None if transformed.get("bias") is None
            else persistent_copy(transformed["bias"].contiguous())
        )
        self.input_scale = (
            None if transformed.get("input_scale") is None
            else persistent_copy(transformed["input_scale"].contiguous())
        )
        self.input_scale_2 = (
            None if transformed.get("input_scale_2") is None
            else persistent_copy(transformed["input_scale_2"].contiguous())
        )

        compute_cfg = ComputeConfig(
            use_f16_accum=bool(use_f16_accum),
            use_batch_invariant=bool(use_batch_invariant),
            use_m_major_input_scale=bool(use_m_major_input_scale),
            gemm_type=GemmType.DENSE,
        )
        self.compute_config = compute_cfg
        self.compute_config_str = compute_cfg.to_str()
        self.use_m_major_input_scale = bool(use_m_major_input_scale)

        if tuning_config is None:
            resolved_tuning = get_heuristics_config(
                layer_config=layer_config,
                use_f16_accum=compute_cfg.use_f16_accum,
                use_batch_invariant=compute_cfg.use_batch_invariant,
                use_m_major_input_scale=compute_cfg.use_m_major_input_scale,
                gemm_type=GemmType.DENSE,
                device=target_device,
            )
        else:
            resolved_tuning = tuning_config
        self.tuning_config = resolved_tuning
        self._prepared_configs = HummingKernel.prepare_kernels(
            self.layer_config_str,
            self.compute_config_str,
            resolved_tuning,
            device=target_device,
        )

        if locks is not None:
            if locks.dtype != torch.int32 or locks.device != target_device:
                raise ValueError("PreparedHummingLinear locks must be an int32 tensor on the target CUDA device")
            self.locks = locks
            self._owns_locks = False
        else:
            if lock_elements <= 0:
                raise ValueError("lock_elements must be positive")
            self.locks = persistent_empty((lock_elements,), torch.int32, target_device)
            self.locks.zero_()
            self._owns_locks = True

        if warmup_tokens > 0:
            x_warm = torch.zeros((warmup_tokens, self.in_features), dtype=self.dtype, device=target_device)
            o_warm = torch.zeros((warmup_tokens, self.out_features), dtype=self.dtype, device=target_device)
            self(x_warm, output=o_warm)
            torch.cuda.synchronize(target_device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.locks,) if self._owns_locks else ()

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        from humming.forward import may_process_input
        from humming.ops.launcher import launch_kernel

        if source.ndim < 2 or source.shape[-1] != self.in_features:
            raise ValueError(
                f"PreparedHummingLinear expected input [..., {self.in_features}], got {tuple(source.shape)}"
            )
        if source.device != self.device:
            raise ValueError(
                f"PreparedHummingLinear expected device {self.device}, got {source.device}"
            )
        if not source.is_contiguous():
            raise ValueError("PreparedHummingLinear requires contiguous input storage")
        x2d = source.view(-1, self.in_features)
        expected_shape = (*source.shape[:-1], self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedHummingLinear output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedHummingLinear requires contiguous output storage")
            out = output
        out2d = out.view(-1, self.out_features)
        if out2d.shape[0] == 0:
            return out

        input_scale = self.input_scale
        input_scale_2 = self.input_scale_2
        should_quantize = self.layer_config.input_quant_mode.should_quantize
        is_quantized_input = x2d.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        should_transform = self.hadamard_block_size is not None and self.hadamard_block_size > 1
        if not is_quantized_input and (should_quantize or should_transform):
            group_scales = input_scale if self.layer_config.input_quant_mode.has_group_scale else None
            token_scales = input_scale_2 if self.layer_config.input_quant_mode.has_secondary_scale else input_scale
            x2d, group_scales, token_scales = may_process_input(
                self.layer_config,
                x2d,
                group_scales=group_scales,
                token_scales=token_scales,
                hadamard_block_size=self.hadamard_block_size,
                m_major_scale=self.use_m_major_input_scale,
                use_pdl=False,
            )
            input_scale = group_scales if self.layer_config.input_quant_mode.has_group_scale else token_scales
            input_scale_2 = token_scales if self.layer_config.input_quant_mode.has_secondary_scale else None

        launch_kernel(
            configs=self._prepared_configs,
            inputs=x2d,
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_scale_2=self.weight_scale_2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            zero_point=self.zero_point,
            bias=self.bias,
            outputs=out2d,
            locks=self.locks,
        )
        return out


def prepare_linear(
    weight: DenseLinearWeight | HummingLinearWeight | torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    **kwargs: Any,
) -> PreparedDenseLinear | PreparedHummingLinear:
    """Prepare a cuBLAS dense linear or ``humming-kernels`` quantized linear projection."""
    if isinstance(weight, HummingLinearWeight):
        if bias is not None:
            raise ValueError("pass bias on HummingLinearWeight rather than as a separate keyword")
        return PreparedHummingLinear(weight, **kwargs)
    if isinstance(weight, (DenseLinearWeight, torch.Tensor)):
        return PreparedDenseLinear(weight, bias=bias, **kwargs)
    raise TypeError(
        f"unsupported linear weight type {type(weight).__name__}; expected torch.Tensor, "
        "DenseLinearWeight, or HummingLinearWeight"
    )
