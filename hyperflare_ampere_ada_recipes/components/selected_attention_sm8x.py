# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 selected-position paged GQA/MQA attention and FP8 block-128 KV writer.

Provides:
- ``_SelectedPositionPagedForwardKernel``: Ampere/Ada CuTe DSL selected-position
  paged attention supporting BF16 KV and FP8 E4M3FN KV (both per-tensor descale
  and per-128 power-of-two block-scaled FP8 caches), using software/Ada FP8
  widening (``fp8_sw.fp8x4_e4m3_to_bfloat2x2_sm8x``), SM8x packed BF16 multiply
  (``fp8_sw.bfloat2_mul_sm8x``), nested 2-argument ``fmax``, ``arch=80`` softmax
  reductions, and non-cluster CTA launches.
- ``_SparseGqaMergeKernel``: FP32 split-softmax partial merger to BF16 output
  with optional per-head sigmoid output gating and LSE output.
- ``write_fp8_block128_kv``: Triton per-128 power-of-two FP8 paged KV cache
  writer using software FP8 quantization on SM80/SM86 and native ``tl.float8e4nv``
  on SM89.
- ``PreparedSelectedAttention``: session-managed, CUDA-graph-safe wrapper
  matching Mistral 5's Sparse MQA attention and MTP drafter interfaces.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
import operator
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches,
    compile_only_launches_enabled,
    launch_triton,
    load_programs,
    program_keys,
    record_program,
    register_native_triton_jit,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.packed import broadcast_f32_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.attention import paged
from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import warp_mma_gemm
from b12x.attention._shared.contiguous.softmax import Softmax
from b12x.attention._shared.cute import ops as cute_ops
from b12x.attention._shared.cute.ops import fmax as _fmax2
from b12x.attention.paged._selected_forward_config import (
    HEAD_DIM as _HEAD_DIM,
    MAX_SPLITS as _NUM_SPLITS,
    MIN_SELECTION_WIDTH as _MIN_SELECTION_WIDTH,
    SELECTION_WIDTH as _SELECTION_WIDTH,
    is_page_token_head_layout as _is_page_token_head_layout,
)
from b12x.attention.qsa import split_row_limit
from b12x.preparation import (
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    Plan,
    PreparedCall,
    TuningContract,
)
from b12x.preparation.types import plan_from_handle, require_prepared
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer

from .fp8_sw import (
    bfloat2_mul_sm8x,
    f32_to_e4m3fn_u8,
    fp8x4_e4m3_to_bfloat2x2_sm8x,
    uses_software_fp8,
)

COMPONENT_ID = "flare_sm8x.selected_gqa"

_THREADS = 128
_LOG2_E = 1.4426950408889634
_FP8_BLOCK128_GROUP = 128
_FP8_E4M3_MAX = 448.0
_FP32_MAX = float(torch.finfo(torch.float32).max)
_MIN_DIRECT_CTAS = 64

_LOCK = RLock()
_KERNEL_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
_MERGE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_MERGE_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_KERNEL_CACHE, mirrors=(_WARMED,), lock=_LOCK)
register_program_cache(_MERGE_CACHE, mirrors=(_MERGE_WARMED,), lock=_LOCK)


# ---------------------------------------------------------------------------
# Triton FP8 block-128 paged KV writer (SM80/SM86 software, SM89 native)
# ---------------------------------------------------------------------------


@triton.jit
def _max_propagate_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["page_size", "total_slots", "amax_floor"])
def _write_fp8_block128_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_u8_ptr,
    value_cache_u8_ptr,
    key_scales_ptr,
    value_scales_ptr,
    slots_ptr,
    key_tok_stride,
    key_head_stride,
    value_tok_stride,
    value_head_stride,
    k_cache_page_stride,
    k_cache_tok_stride,
    k_cache_head_stride,
    v_cache_page_stride,
    v_cache_tok_stride,
    v_cache_head_stride,
    k_scale_page_stride,
    k_scale_tok_stride,
    k_scale_head_stride,
    v_scale_page_stride,
    v_scale_tok_stride,
    v_scale_head_stride,
    page_size,
    total_slots,
    amax_floor,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    SOFTWARE_FP8: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    total_slots_i64 = total_slots.to(tl.int64)
    if slot < 0 or slot >= total_slots_i64:
        return

    page_size_i64 = page_size.to(tl.int64)
    page = slot // page_size_i64
    page_off = slot - page * page_size_i64
    cols = tl.arange(0, GROUP)
    amax_floor_f32 = amax_floor.to(tl.float32)

    k_src_base = (
        key_ptr
        + token * key_tok_stride.to(tl.int64)
        + kv_head * key_head_stride.to(tl.int64)
    )
    k_dst_base = (
        key_cache_u8_ptr
        + page * k_cache_page_stride.to(tl.int64)
        + page_off * k_cache_tok_stride.to(tl.int64)
        + kv_head * k_cache_head_stride.to(tl.int64)
    )
    k_scale_base = (
        key_scales_ptr
        + page * k_scale_page_stride.to(tl.int64)
        + page_off * k_scale_tok_stride.to(tl.int64)
        + kv_head * k_scale_head_stride.to(tl.int64)
    )
    for group in tl.static_range(HEAD_DIM // GROUP):
        x = tl.load(k_src_base + group * GROUP + cols).to(tl.float32)
        amax = tl.maximum(
            tl.reduce(tl.abs(x), axis=0, combine_fn=_max_propagate_nan),
            amax_floor_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
        scale = amax / 448.0
        tl.static_assert(scale.dtype == tl.float32)
        scale_bits = scale.to(tl.uint32, bitcast=True)
        rounded = ((scale_bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        scale = tl.where(scale == scale, rounded, scale)
        quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        scaled_x = tl.clamp(
            x * quant_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL
        )
        if SOFTWARE_FP8:
            quant_u8 = f32_to_e4m3fn_u8(scaled_x)
        else:
            quant_u8 = scaled_x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(k_dst_base + group * GROUP + cols, quant_u8)
        tl.store(k_scale_base + group, scale)

    v_src_base = (
        value_ptr
        + token * value_tok_stride.to(tl.int64)
        + kv_head * value_head_stride.to(tl.int64)
    )
    v_dst_base = (
        value_cache_u8_ptr
        + page * v_cache_page_stride.to(tl.int64)
        + page_off * v_cache_tok_stride.to(tl.int64)
        + kv_head * v_cache_head_stride.to(tl.int64)
    )
    v_scale_base = (
        value_scales_ptr
        + page * v_scale_page_stride.to(tl.int64)
        + page_off * v_scale_tok_stride.to(tl.int64)
        + kv_head * v_scale_head_stride.to(tl.int64)
    )
    for group in tl.static_range(HEAD_DIM // GROUP):
        x = tl.load(v_src_base + group * GROUP + cols).to(tl.float32)
        amax = tl.maximum(
            tl.reduce(tl.abs(x), axis=0, combine_fn=_max_propagate_nan),
            amax_floor_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
        scale = amax / 448.0
        tl.static_assert(scale.dtype == tl.float32)
        scale_bits = scale.to(tl.uint32, bitcast=True)
        rounded = ((scale_bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        scale = tl.where(scale == scale, rounded, scale)
        quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        scaled_x = tl.clamp(
            x * quant_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL
        )
        if SOFTWARE_FP8:
            quant_u8 = f32_to_e4m3fn_u8(scaled_x)
        else:
            quant_u8 = scaled_x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(v_dst_base + group * GROUP + cols, quant_u8)
        tl.store(v_scale_base + group, scale)


register_native_triton_jit(_max_propagate_nan, _write_fp8_block128_kv_kernel)


def _kv_write_kernel_args(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> tuple[tuple[int, int], tuple[object, ...], dict[str, object]]:
    num_tokens, kv_heads, head_dim = map(int, key.shape)
    num_pages, page_size = int(key_cache.shape[0]), int(key_cache.shape[1])
    grid = (num_tokens, kv_heads)
    args = (
        key,
        value,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        key_scales,
        value_scales,
        slots,
        int(key.stride(0)),
        int(key.stride(1)),
        int(value.stride(0)),
        int(value.stride(1)),
        int(key_cache.stride(0)),
        int(key_cache.stride(1)),
        int(key_cache.stride(2)),
        int(value_cache.stride(0)),
        int(value_cache.stride(1)),
        int(value_cache.stride(2)),
        int(key_scales.stride(0)),
        int(key_scales.stride(1)),
        int(key_scales.stride(2)),
        int(value_scales.stride(0)),
        int(value_scales.stride(1)),
        int(value_scales.stride(2)),
        page_size,
        num_pages * page_size,
        _FP8_E4M3_MAX * float(scale_floor),
    )
    dev_for_cap = None if key.device.type == "meta" else key.device
    kwargs: dict[str, object] = {
        "HEAD_DIM": head_dim,
        "GROUP": _FP8_BLOCK128_GROUP,
        "SOFTWARE_FP8": uses_software_fp8(dev_for_cap),
        "num_warps": 1,
    }
    return grid, args, kwargs


@torch.library.custom_op(
    "flare_sm8x::write_fp8_block128_kv",
    mutates_args=("key_cache", "value_cache", "key_scales", "value_scales"),
)
def _write_fp8_block128_kv_op(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> None:
    if int(key.shape[0]) == 0:
        return
    grid, args, kwargs = _kv_write_kernel_args(
        key,
        value,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        slots,
        scale_floor,
    )
    _write_fp8_block128_kv_kernel[grid](*args, **kwargs)


@_write_fp8_block128_kv_op.register_fake
def _write_fp8_block128_kv_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> None:
    del key, value, key_cache, value_cache, key_scales, value_scales, slots, scale_floor


def write_fp8_block128_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize BF16/FP16 K/V rows into per-128 power-of-two FP8 paged caches on SM80/SM86/SM89."""
    scale_floor_f = float(scale_floor)
    if (
        not math.isfinite(scale_floor_f)
        or scale_floor_f < 0.0
        or _FP8_E4M3_MAX * scale_floor_f > _FP32_MAX
    ):
        raise ValueError(
            "scale_floor must be finite, non-negative, and satisfy "
            f"448.0 * scale_floor <= {_FP32_MAX}, got {scale_floor!r}"
        )
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must have shape [tokens, kv_heads, head_dim]")
    if tuple(key.shape) != tuple(value.shape):
        raise ValueError(
            f"key and value shapes must match, got {tuple(key.shape)} and {tuple(value.shape)}"
        )
    if key.dtype not in (torch.bfloat16, torch.float16) or value.dtype != key.dtype:
        raise TypeError(
            f"key and value must have matching BF16/FP16 dtype, got {key.dtype} and {value.dtype}"
        )
    if int(key.stride(-1)) != 1 or int(value.stride(-1)) != 1:
        raise ValueError("key and value must have unit inner stride")

    num_tokens, kv_heads, head_dim = map(int, key.shape)
    if kv_heads <= 0 or head_dim <= 0 or head_dim % _FP8_BLOCK128_GROUP != 0:
        raise ValueError(
            f"kv_heads must be positive and head_dim must be a positive multiple of {_FP8_BLOCK128_GROUP}, "
            f"got kv_heads={kv_heads}, head_dim={head_dim}"
        )

    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "key_cache and value_cache must have shape [pages, page_size, kv_heads, head_dim]"
        )
    if tuple(key_cache.shape) != tuple(value_cache.shape):
        raise ValueError("key_cache and value_cache shapes must match")
    pages, page_size, cache_kv_heads, cache_dim = map(int, key_cache.shape)
    if (
        pages <= 0
        or page_size <= 0
        or cache_kv_heads != kv_heads
        or cache_dim != head_dim
    ):
        raise ValueError(
            f"cache shape {tuple(key_cache.shape)} does not match key shape {tuple(key.shape)}"
        )
    if (
        key_cache.dtype != torch.float8_e4m3fn
        or value_cache.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("key_cache and value_cache must be torch.float8_e4m3fn")
    if not (
        _is_page_token_head_layout(key_cache)
        and _is_page_token_head_layout(value_cache)
    ):
        raise ValueError(
            "key_cache and value_cache must have unit inner stride and non-overlapping rows"
        )

    expected_scale_shape = (pages, page_size, kv_heads, head_dim // _FP8_BLOCK128_GROUP)
    for scales, name in ((key_scales, "key_scales"), (value_scales, "value_scales")):
        if scales.dtype != torch.float32:
            raise TypeError(f"{name} must be torch.float32, got {scales.dtype}")
        if tuple(scales.shape) != expected_scale_shape:
            raise ValueError(
                f"{name} must have shape {expected_scale_shape}, got {tuple(scales.shape)}"
            )
        if not _is_page_token_head_layout(scales):
            raise ValueError(
                f"{name} must have unit inner stride and non-overlapping rows"
            )

    if slots.ndim != 1 or int(slots.shape[0]) != num_tokens:
        raise ValueError(
            f"slots must have shape ({num_tokens},), got {tuple(slots.shape)}"
        )
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"slots must be int32 or int64, got {slots.dtype}")
    if not slots.is_contiguous():
        raise ValueError("slots must be contiguous")

    tensors = (key, value, key_cache, value_cache, key_scales, value_scales, slots)
    device = key.device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all write_fp8_block128_kv tensors must share one device")

    if compile_only_launches_enabled():
        if num_tokens == 0:
            return
        grid, args, kwargs = _kv_write_kernel_args(
            key,
            value,
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            slots,
            scale_floor_f,
        )
        launch_triton(_write_fp8_block128_kv_kernel, grid, *args, **kwargs)
        return

    if not key.is_cuda:
        raise ValueError("write_fp8_block128_kv requires CUDA tensors")
    if num_tokens == 0:
        return
    _write_fp8_block128_kv_op(
        key,
        value,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        slots,
        scale_floor_f,
    )


# ---------------------------------------------------------------------------
# SM80/SM86/SM89 CuTe DSL helpers
# ---------------------------------------------------------------------------


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _exp2_approx(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _output_gate_stride(gate: torch.Tensor | None, output: torch.Tensor) -> int:
    if gate is None:
        return -1
    if (
        gate.ndim != 2
        or gate.shape[0] < output.shape[0]
        or gate.shape[1] != output.shape[1]
        or gate.dtype != torch.bfloat16
        or gate.device != output.device
        or gate.stride(1) != 1
        or gate.stride(0) < gate.shape[1]
    ):
        raise ValueError(
            "output_gate must be BF16 [rows, q_heads] with unit head stride on the output device"
        )
    return int(gate.stride(0))


@cute.jit
def _gated_output(
    value: Float32,
    gate: cute.Pointer,
    row: Int64,
    head: Int64,
    gate_stride: cutlass.Constexpr[int],
) -> BFloat16:
    rounded = BFloat16(value)
    if const_expr(gate_stride >= 0):
        logit = Float32(gate[row * Int64(gate_stride) + head])
        scale = BFloat16(
            Float32(1.0) / (Float32(1.0) + cute.math.exp(-logit, fastmath=True))
        )
        rounded = BFloat16(Float32(rounded) * Float32(scale))
    return rounded


@dsl_user_op
def _pointer_as_int64(pointer, offset, *, loc=None, ip=None) -> Int64:
    element_pointer = pointer + offset
    return Int64(llvm.ptrtoint(T.i64(), element_pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _ld_global_nc_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one float32 via read-only cache with side effects to prevent speculative hoisting."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_load_128b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# SM80/SM86/SM89 selected-position paged forward and merge CuTe DSL kernels
# ---------------------------------------------------------------------------


class _SelectedPositionPagedForwardKernel:
    """SM80/SM86/SM89 paged-forward attention over caller-selected logical K/V positions.

    Supports BF16 KV and FP8 E4M3FN KV (both per-tensor descale and per-128
    block-scaled FP8 caches) using BF16 Tensor Cores.
    """

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        direct_output: bool,
        return_lse: bool,
        kv_warps: int,
        page_size: int,
        key_strides: tuple[int, int, int],
        value_strides: tuple[int, int, int],
        selection_width: int = _SELECTION_WIDTH,
        head_dim: int = _HEAD_DIM,
        selection_groups: int = 1,
        first_position: int = -1,
        gate_stride: int = -1,
        kv_is_fp8_block128: bool = False,
        key_scale_strides: tuple[int, int, int] | None = None,
        value_scale_strides: tuple[int, int, int] | None = None,
    ) -> None:
        self.q_heads = int(q_heads)
        self.head_dim = int(head_dim)
        self.gate_stride = int(gate_stride)
        if self.head_dim not in (192, 256):
            raise ValueError("selected-position attention requires head_dim 192 or 256")
        self.selection_groups = int(selection_groups)
        if self.selection_groups not in (1, int(kv_heads)):
            raise ValueError("selection groups must be one or the number of KV heads")
        self.first_position = int(first_position)
        self.circular = self.first_position >= 0
        self.selection_width = int(selection_width)
        if self.selection_width < _MIN_SELECTION_WIDTH and not self.circular:
            raise ValueError("selected-position capacity must cover the QSA selection")
        self.kv_heads = int(kv_heads)
        self.heads_per_kv = self.q_heads // self.kv_heads
        self.kv_is_fp8 = bool(kv_is_fp8)
        self.kv_is_fp8_block128 = bool(kv_is_fp8_block128)
        if self.kv_is_fp8_block128 and not self.kv_is_fp8:
            raise ValueError("kv_is_fp8_block128 requires kv_is_fp8")
        if self.kv_is_fp8_block128 and self.head_dim % 128 != 0:
            raise ValueError("kv_is_fp8_block128 requires head_dim divisible by 128")
        if self.kv_is_fp8_block128 and self.circular:
            raise ValueError(
                "circular window attention does not support block-scaled KV caches"
            )
        if self.kv_is_fp8_block128:
            if key_scale_strides is None or value_scale_strides is None:
                raise ValueError(
                    "block-scaled selected-position forward requires key_scale_strides and value_scale_strides"
                )
            (
                self.key_scale_page_stride,
                self.key_scale_token_stride,
                self.key_scale_head_stride,
            ) = map(int, key_scale_strides)
            (
                self.value_scale_page_stride,
                self.value_scale_token_stride,
                self.value_scale_head_stride,
            ) = map(int, value_scale_strides)
            self.shared_scale_strides = tuple(map(int, key_scale_strides)) == tuple(
                map(int, value_scale_strides)
            )
        else:
            self.key_scale_page_stride = 0
            self.key_scale_token_stride = 0
            self.key_scale_head_stride = 0
            self.value_scale_page_stride = 0
            self.value_scale_token_stride = 0
            self.value_scale_head_stride = 0
            self.shared_scale_strides = True
        self.direct_output = bool(direct_output)
        self.return_lse = bool(return_lse)
        self.kv_warps = int(kv_warps)
        if self.kv_warps not in (1, 2, 4):
            raise ValueError(
                "selected-position paged forward requires 1, 2, or 4 KV warps"
            )
        self.tile_n = 16 * self.kv_warps
        self.page_size = int(page_size)
        if self.page_size <= 0:
            raise ValueError(
                "selected-position paged forward page_size must be positive"
            )
        self.key_page_stride, self.key_token_stride, self.key_head_stride = map(
            int, key_strides
        )
        (
            self.value_page_stride,
            self.value_token_stride,
            self.value_head_stride,
        ) = map(int, value_strides)
        self.shared_cache_strides = not self.circular and tuple(
            map(int, key_strides)
        ) == tuple(map(int, value_strides))
        self.qk_warps = 1 if self.heads_per_kv <= 16 else 2
        self.qk_n_warps = (
            4
            if (self.kv_warps == 4 or (self.kv_warps == 2 and self.kv_is_fp8))
            else 1
        )
        if self.qk_n_warps == 4 and self.tile_n not in (32, 64):
            raise ValueError(
                f"4-warp QK^T requires tile_n in (32, 64), got {self.tile_n}"
            )
        self.pv_warps = self.qk_warps * 4
        self.tile_m = self.qk_warps * 16
        self.threads = self.pv_warps * 32
        self.share_kv_smem = self.qk_n_warps > 1 and (
            self.kv_warps == 4 or self.kv_is_fp8
        )

    def _tiled_mma_qk(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, self.qk_n_warps, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _tiled_mma_pv(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 4, 1),
            permutation_mnk=(self.tile_m, _HEAD_DIM, 16),
        )

    @cute.jit
    def _load_fp8_vector_to_bf16_shared(
        self,
        source: cute.Pointer,
        source_base: Int64,
        destination: cute.Tensor,
        token: Int32,
        dimension_base: Int32,
    ) -> None:
        x0 = Uint32(0)
        x1 = Uint32(0)
        x2 = Uint32(0)
        x3 = Uint32(0)
        if source_base >= Int64(0):
            if const_expr(self.circular):
                address = source_base + dimension_base.to(Int64)
            else:
                address = _pointer_as_int64(
                    source, source_base + dimension_base.to(Int64)
                )
            x0, x1, x2, x3 = ld_global_nc_v4_u32(address)
        y00, y01 = fp8x4_e4m3_to_bfloat2x2_sm8x(x0)
        y10, y11 = fp8x4_e4m3_to_bfloat2x2_sm8x(x1)
        y20, y21 = fp8x4_e4m3_to_bfloat2x2_sm8x(x2)
        y30, y31 = fp8x4_e4m3_to_bfloat2x2_sm8x(x3)
        destination0 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx((token, dimension_base), destination.layout)
        )
        destination1 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx(
                (token, dimension_base + Int32(8)),
                destination.layout,
            )
        )
        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _issue_fp8_tile_loads(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        scales: cute.Pointer,
        scale_bases: cute.Tensor,
        thread: Int32,
    ):
        vectors_per_row = _HEAD_DIM // 16
        iters = self.tile_n * vectors_per_row // self.threads
        loaded = []
        coords = []
        for vector_iter in cutlass.range_constexpr(iters):
            linear_vector = thread + Int32(vector_iter * self.threads)
            token = linear_vector // Int32(vectors_per_row)
            dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
            src_base = Int64(bases[token])
            if dimension_base >= Int32(self.head_dim):
                src_base = Int64(-1)
            x0 = Uint32(0)
            x1 = Uint32(0)
            x2 = Uint32(0)
            x3 = Uint32(0)
            sf = Float32(0.0)
            if src_base >= Int64(0):
                address = _pointer_as_int64(source, src_base + dimension_base.to(Int64))
                x0, x1, x2, x3 = ld_global_nc_v4_u32(address)
                if const_expr(self.kv_is_fp8_block128):
                    scale_base = Int64(scale_bases[token])
                    scale_address = _pointer_as_int64(
                        scales, scale_base + (dimension_base >> Int32(7)).to(Int64)
                    )
                    sf = _ld_global_nc_f32(scale_address)
            if const_expr(self.kv_is_fp8_block128):
                loaded.append((x0, x1, x2, x3, sf))
            else:
                loaded.append((x0, x1, x2, x3))
            coords.append((token, dimension_base))
        return loaded, coords

    @cute.jit
    def _store_fp8_tile_to_bf16_shared(
        self,
        loaded,
        coords,
        destination: cute.Tensor,
    ) -> None:
        for vector_iter in cutlass.range_constexpr(len(loaded)):
            if const_expr(self.kv_is_fp8_block128):
                x0, x1, x2, x3, sf = loaded[vector_iter]
            else:
                x0, x1, x2, x3 = loaded[vector_iter]
            token, dimension_base = coords[vector_iter]
            y00, y01 = fp8x4_e4m3_to_bfloat2x2_sm8x(x0)
            y10, y11 = fp8x4_e4m3_to_bfloat2x2_sm8x(x1)
            y20, y21 = fp8x4_e4m3_to_bfloat2x2_sm8x(x2)
            y30, y31 = fp8x4_e4m3_to_bfloat2x2_sm8x(x3)
            if const_expr(self.kv_is_fp8_block128):
                sf_bf2 = broadcast_f32_to_bfloat2(sf)
                y00 = bfloat2_mul_sm8x(y00, sf_bf2)
                y01 = bfloat2_mul_sm8x(y01, sf_bf2)
                y10 = bfloat2_mul_sm8x(y10, sf_bf2)
                y11 = bfloat2_mul_sm8x(y11, sf_bf2)
                y20 = bfloat2_mul_sm8x(y20, sf_bf2)
                y21 = bfloat2_mul_sm8x(y21, sf_bf2)
                y30 = bfloat2_mul_sm8x(y30, sf_bf2)
                y31 = bfloat2_mul_sm8x(y31, sf_bf2)
            destination0 = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx((token, dimension_base), destination.layout)
            )
            destination1 = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx(
                    (token, dimension_base + Int32(8)),
                    destination.layout,
                )
            )
            st_shared_v4_u32(destination0, y00, y01, y10, y11)
            st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _load_fp8_tile_to_bf16_shared(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        scales: cute.Pointer,
        scale_bases: cute.Tensor,
        destination: cute.Tensor,
        thread: Int32,
        tile: Int32,
        request_id: Int64,
        query_position: Int64,
        continuation: tuple[object, ...],
    ) -> None:
        if const_expr(not self.circular):
            loaded, coords = self._issue_fp8_tile_loads(
                source, bases, scales, scale_bases, thread
            )
            self._store_fp8_tile_to_bf16_shared(loaded, coords, destination)
        else:
            vectors_per_row = _HEAD_DIM // 16
            iters = self.tile_n * vectors_per_row // self.threads
            for vector_iter in cutlass.range_constexpr(iters):
                linear_vector = thread + Int32(vector_iter * self.threads)
                token = linear_vector // Int32(vectors_per_row)
                dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
                src_base = Int64(bases[token])
                if dimension_base >= Int32(self.head_dim):
                    src_base = Int64(-1)
                candidate = False
                if src_base >= Int64(0):
                    position = (
                        query_position
                        - Int64(self.selection_width - 1)
                        + tile.to(Int64) * Int64(self.tile_n)
                        + token.to(Int64)
                    )
                    candidate = position >= continuation[2][request_id].to(Int64)
                if candidate:
                    for half in cutlass.range_constexpr(2):
                        dimension = dimension_base + Int32(half * 8)
                        address = src_base + dimension.to(Int64) * Int64(2)
                        words = ld_global_nc_v4_u32(address)
                        dest = shared_ptr_to_u32(
                            destination.iterator
                            + cute.crd2idx((token, dimension), destination.layout)
                        )
                        st_shared_v4_u32(dest, *words)
                else:
                    self._load_fp8_vector_to_bf16_shared(
                        source,
                        src_base,
                        destination,
                        token,
                        dimension_base,
                    )

    @cute.jit
    def _issue_bf16_tile_cp_async(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        destination: cute.Tensor,
        thread: Int32,
    ) -> None:
        vectors_per_row = _HEAD_DIM // 8
        for vector_iter in cutlass.range_constexpr(
            self.tile_n * vectors_per_row // self.threads
        ):
            linear_vector = thread + Int32(vector_iter * self.threads)
            token = linear_vector // Int32(vectors_per_row)
            vector = linear_vector % Int32(vectors_per_row)
            dimension_base = vector * Int32(8)
            src_base = Int64(bases[token])
            valid = (src_base >= Int64(0)) & (dimension_base < Int32(self.head_dim))
            safe_base = Int64(cutlass.select_(valid, src_base, Int64(0)))
            dest = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx((token, dimension_base), destination.layout)
            )
            if const_expr(self.circular):
                address = safe_base + dimension_base.to(Int64) * Int64(2)
            else:
                address = _pointer_as_int64(
                    source, safe_base + dimension_base.to(Int64)
                )
            _cp_async_load_128b_zfill(
                dest,
                address,
                cutlass.select_(valid, Int32(16), Int32(0)),
            )
        cute.arch.cp_async_commit_group()

    def _shared_layouts(
        self,
    ) -> tuple[
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
    ]:
        head_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                _HEAD_DIM,
            ),
            BFloat16,
        )
        probability_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_n,
            ),
            BFloat16,
        )
        query_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_m, _HEAD_DIM),
            order=(0, 1),
        )
        key_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, _HEAD_DIM),
            order=(0, 1),
        )
        value_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, _HEAD_DIM),
            order=(0, 1),
        )
        probability_layout = cute.tile_to_shape(
            probability_layout_atom,
            (self.tile_m, self.tile_n),
            order=(0, 1),
        )
        return query_layout, key_layout, value_layout, probability_layout

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        continuation: tuple,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        query_layout, key_layout, value_layout, probability_layout = (
            self._shared_layouts()
        )
        tiled_mma_qk = self._tiled_mma_qk()
        tiled_mma_pv = self._tiled_mma_pv()
        self.kernel(
            query,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            block_table,
            request_ids,
            selected_positions,
            query_positions,
            partial_output,
            partial_lse,
            output,
            output_gate,
            continuation,
            num_cache_pages,
            table_batch,
            table_width,
            softmax_scale,
            splits,
            query_layout,
            key_layout,
            value_layout,
            probability_layout,
            tiled_mma_qk,
            tiled_mma_pv,
        ).launch(
            grid=(rows, self.kv_heads, splits),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _mma_selected_tile(
        self,
        tile: Int32,
        row: Int32,
        kv_head: Int32,
        request_id: Int64,
        request_valid,
        query_position: Int64,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        key_scales: cute.Pointer,
        value_scales: cute.Pointer,
        block_table: cute.Pointer,
        selected_positions: cute.Pointer,
        continuation: tuple,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
        value_scale_bases: cute.Tensor,
        shared_query: cute.Tensor,
        shared_key: cute.Tensor,
        shared_value: cute.Tensor,
        shared_probability: cute.Tensor,
        shared_row_scale: cute.Tensor,
        shared_qk_scratch: cute.Tensor,
        score_scale: Float32,
        num_cache_pages: Int64,
        table_width: Int64,
        thread: Int32,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        register_query: cute.Tensor,
        register_key: cute.Tensor,
        register_probability: cute.Tensor,
        register_value: cute.Tensor,
        copy_query: cute.TiledCopy,
        copy_key: cute.TiledCopy,
        copy_probability: cute.TiledCopy,
        copy_value: cute.TiledCopy,
        copy_source_query: cute.Tensor,
        copy_source_key: cute.Tensor,
        copy_source_probability: cute.Tensor,
        copy_source_value: cute.Tensor,
        accumulator_output: cute.Tensor,
        softmax: Softmax,
        is_first: cutlass.Constexpr,
    ) -> None:
        column = thread
        if column < Int32(self.tile_n):
            selected_column = tile * Int32(self.tile_n) + column
            valid = request_valid & (selected_column < Int32(self.selection_width))
            key_base = Int64(-1)
            value_base = Int64(-1)
            if const_expr(self.circular):
                candidate_key, candidate_value, starts, begins, states = continuation
                if valid:
                    logical_position = (
                        query_position
                        - Int64(self.selection_width - 1)
                        + selected_column.to(Int64)
                    )
                    valid = (logical_position >= Int64(self.first_position)) & (
                        query_position >= Int64(self.first_position)
                    )
                    start = starts[request_id].to(Int64)
                    state = states[request_id].to(Int64)
                    valid = valid & (state > Int64(0)) & (state < num_cache_pages)
                    if valid:
                        if logical_position < start:
                            offset = (
                                state * Int64(self.key_page_stride)
                                + (logical_position % Int64(self.page_size))
                                * Int64(self.key_token_stride)
                                + kv_head.to(Int64) * Int64(self.key_head_stride)
                            )
                            key_base = _pointer_as_int64(key_cache, offset)
                            offset = (
                                state * Int64(self.value_page_stride)
                                + (logical_position % Int64(self.page_size))
                                * Int64(self.value_token_stride)
                                + kv_head.to(Int64) * Int64(self.value_head_stride)
                            )
                            value_base = _pointer_as_int64(value_cache, offset)
                        else:
                            token = (
                                begins[request_id].to(Int64) + logical_position - start
                            )
                            offset = (
                                token * Int64(self.kv_heads) + kv_head.to(Int64)
                            ) * Int64(self.head_dim)
                            key_base = _pointer_as_int64(candidate_key, offset)
                            value_base = _pointer_as_int64(candidate_value, offset)
            else:
                logical_position = Int64(-1)
                if valid:
                    selection_row = row.to(Int64) * Int64(self.selection_groups)
                    if const_expr(self.selection_groups > 1):
                        selection_row += kv_head.to(Int64)
                    selected_offset = selection_row * Int64(
                        self.selection_width
                    ) + selected_column.to(Int64)
                    logical_position = selected_positions[selected_offset].to(Int64)
                    valid = (logical_position >= Int64(0)) & (
                        logical_position <= query_position
                    )

                physical_page = Int64(-1)
                page_offset = Int64(0)
                if valid:
                    logical_page = logical_position // Int64(self.page_size)
                    valid = logical_page < table_width
                    if valid:
                        table_offset = request_id * table_width + logical_page
                        physical_page = block_table[table_offset].to(Int64)
                        valid = (physical_page >= Int64(0)) & (
                            physical_page < num_cache_pages
                        )
                        page_offset = logical_position % Int64(self.page_size)

                key_base = Int64(-1)
                value_base = Int64(-1)
                key_scale_base = Int64(-1)
                value_scale_base = Int64(-1)
                if valid:
                    key_base = (
                        physical_page * Int64(self.key_page_stride)
                        + page_offset * Int64(self.key_token_stride)
                        + kv_head.to(Int64) * Int64(self.key_head_stride)
                    )
                    if const_expr(self.shared_cache_strides):
                        value_base = key_base
                    else:
                        value_base = (
                            physical_page * Int64(self.value_page_stride)
                            + page_offset * Int64(self.value_token_stride)
                            + kv_head.to(Int64) * Int64(self.value_head_stride)
                        )
                    if const_expr(self.kv_is_fp8_block128):
                        key_scale_base = (
                            physical_page * Int64(self.key_scale_page_stride)
                            + page_offset * Int64(self.key_scale_token_stride)
                            + kv_head.to(Int64) * Int64(self.key_scale_head_stride)
                        )
                        if const_expr(self.shared_scale_strides):
                            value_scale_base = key_scale_base
                        else:
                            value_scale_base = (
                                physical_page * Int64(self.value_scale_page_stride)
                                + page_offset * Int64(self.value_scale_token_stride)
                                + kv_head.to(Int64)
                                * Int64(self.value_scale_head_stride)
                            )
                if const_expr(self.kv_is_fp8_block128):
                    key_scale_bases[column] = key_scale_base
                    if const_expr(not self.shared_scale_strides):
                        value_scale_bases[column] = value_scale_base
            key_bases[column] = key_base
            if const_expr(not self.shared_cache_strides):
                value_bases[column] = value_base
        cute.arch.sync_threads()

        if const_expr(not self.kv_is_fp8):
            if const_expr(self.share_kv_smem):
                self._issue_bf16_tile_cp_async(key_cache, key_bases, shared_key, thread)
                cute.arch.cp_async_wait_group(0)
            else:
                vectors_per_row = _HEAD_DIM // 8
                for vector_iter in cutlass.range_constexpr(
                    self.tile_n * vectors_per_row // self.threads
                ):
                    linear_vector = thread + Int32(vector_iter * self.threads)
                    token = linear_vector // Int32(vectors_per_row)
                    vector = linear_vector % Int32(vectors_per_row)
                    dimension_base = vector * Int32(8)
                    key_base = Int64(key_bases[token])
                    value_base = key_base
                    if const_expr(not self.shared_cache_strides):
                        value_base = Int64(value_bases[token])
                    key_valid = (key_base >= Int64(0)) & (
                        dimension_base < Int32(self.head_dim)
                    )
                    value_valid = (value_base >= Int64(0)) & (
                        dimension_base < Int32(self.head_dim)
                    )
                    safe_key_base = Int64(
                        cutlass.select_(key_valid, key_base, Int64(0))
                    )
                    safe_value_base = Int64(
                        cutlass.select_(value_valid, value_base, Int64(0))
                    )
                    key_destination = shared_ptr_to_u32(
                        shared_key.iterator
                        + cute.crd2idx((token, dimension_base), shared_key.layout)
                    )
                    value_destination = shared_ptr_to_u32(
                        shared_value.iterator
                        + cute.crd2idx((token, dimension_base), shared_value.layout)
                    )
                    key_address = Int64(0)
                    value_address = Int64(0)
                    if const_expr(self.circular):
                        key_address = safe_key_base + dimension_base.to(Int64) * Int64(
                            2
                        )
                        value_address = safe_value_base + dimension_base.to(
                            Int64
                        ) * Int64(2)
                    else:
                        key_address = _pointer_as_int64(
                            key_cache, safe_key_base + dimension_base.to(Int64)
                        )
                        value_address = _pointer_as_int64(
                            value_cache, safe_value_base + dimension_base.to(Int64)
                        )
                    _cp_async_load_128b_zfill(
                        key_destination,
                        key_address,
                        cutlass.select_(key_valid, Int32(16), Int32(0)),
                    )
                    _cp_async_load_128b_zfill(
                        value_destination,
                        value_address,
                        cutlass.select_(value_valid, Int32(16), Int32(0)),
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
        else:
            self._load_fp8_tile_to_bf16_shared(
                key_cache,
                key_bases,
                key_scales,
                key_scale_bases,
                shared_key,
                thread,
                tile,
                request_id,
                query_position,
                continuation,
            )
            if const_expr(not self.share_kv_smem):
                self._load_fp8_tile_to_bf16_shared(
                    value_cache,
                    key_bases if const_expr(self.shared_cache_strides) else value_bases,
                    value_scales,
                    key_scale_bases
                    if const_expr(self.shared_scale_strides)
                    else value_scale_bases,
                    shared_value,
                    thread,
                    tile,
                    request_id,
                    query_position,
                    continuation,
                )
        cute.arch.sync_threads()

        if const_expr(self.qk_n_warps == 1):
            if thread < Int32(self.qk_warps * 32):
                accumulator_score = cute.make_rmem_tensor(
                    tiled_mma_qk.get_slice(thread).partition_shape_C(
                        (self.tile_m, self.tile_n)
                    ),
                    Float32,
                )
                accumulator_score.fill(0.0)
                warp_mma_gemm(
                    tiled_mma_qk,
                    accumulator_score,
                    register_query,
                    register_key,
                    copy_source_query,
                    copy_source_key,
                    copy_query,
                    copy_key,
                    A_in_regs=not is_first,
                )
                score_mn = layout_utils.reshape_acc_to_mn(accumulator_score)
                score_coordinates = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(thread).partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_n))
                    )
                )
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                        coordinate = score_coordinates[m, n]
                        if (coordinate[0] >= Int32(self.heads_per_kv)) | (
                            Int64(key_bases[coordinate[1]]) < Int64(0)
                        ):
                            score_mn[m, n] = -Float32.inf

                row_scale = softmax.online_softmax(
                    accumulator_score,
                    is_first=is_first,
                    check_inf=True,
                )
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                        coordinate = score_coordinates[m, n]
                        shared_probability[coordinate[0], coordinate[1]] = BFloat16(
                            score_mn[m, n]
                        )
                    if score_coordinates[m, 0][1] == Int32(0):
                        shared_row_scale[score_coordinates[m, 0][0]] = row_scale[m]
        else:
            accumulator_score = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C(
                    (self.tile_m, self.tile_n)
                ),
                Float32,
            )
            accumulator_score.fill(0.0)
            warp_mma_gemm(
                tiled_mma_qk,
                accumulator_score,
                register_query,
                register_key,
                copy_source_query,
                copy_source_key,
                copy_query,
                copy_key,
                A_in_regs=not is_first,
            )
            score_mn = layout_utils.reshape_acc_to_mn(accumulator_score)
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                    coordinate = score_coordinates[m, n]
                    if (coordinate[0] >= Int32(self.heads_per_kv)) | (
                        Int64(key_bases[coordinate[1]]) < Int64(0)
                    ):
                        score_mn[m, n] = -Float32.inf

            n_warp = score_coordinates[0, 0][1] // Int32(8)
            is_group_leader = (score_coordinates[0, 0][1] % Int32(8)) == Int32(0)
            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                if const_expr(cute.size(score_mn.shape[1]) == 2):
                    pair_max = _fmax2(Float32(score_mn[m, 0]), Float32(score_mn[m, 1]))
                    if const_expr(is_first):
                        warp_max = pair_max
                    else:
                        warp_max = _fmax2(Float32(softmax.row_max[m]), pair_max)
                else:
                    acc_row = score_mn[m, None].load()
                    warp_max = cute_ops.fmax_reduce(
                        acc_row,
                        init_val=(
                            softmax.row_max[m] if const_expr(not is_first) else None
                        ),
                        arch=80,
                    )
                warp_max = cute.arch.warp_reduction_max(warp_max, threads_in_group=4)
                if is_group_leader:
                    shared_qk_scratch[n_warp, score_coordinates[m, 0][0]] = warp_max
            cute.arch.sync_threads()

            v_bases_eff = (
                key_bases if const_expr(self.shared_cache_strides) else value_bases
            )
            if const_expr(self.share_kv_smem and not self.kv_is_fp8):
                self._issue_bf16_tile_cp_async(
                    value_cache, v_bases_eff, shared_value, thread
                )
            v_fp8_loaded = None
            v_fp8_coords = None
            if const_expr(self.share_kv_smem and self.kv_is_fp8 and not self.circular):
                v_fp8_loaded, v_fp8_coords = self._issue_fp8_tile_loads(
                    value_cache,
                    v_bases_eff,
                    value_scales,
                    key_scale_bases
                    if const_expr(self.shared_scale_strides)
                    else value_scale_bases,
                    thread,
                )

            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                row_id = score_coordinates[m, 0][0]
                m01 = _fmax2(
                    Float32(shared_qk_scratch[0, row_id]),
                    Float32(shared_qk_scratch[1, row_id]),
                )
                m23 = _fmax2(
                    Float32(shared_qk_scratch[2, row_id]),
                    Float32(shared_qk_scratch[3, row_id]),
                )
                row_max_cur = _fmax2(m01, m23)
                row_max_prev = softmax.row_max[m]
                softmax.row_max[m] = row_max_cur
                row_max_safe = Float32(
                    cutlass.select_(
                        row_max_cur == -Float32.inf, Float32(0.0), row_max_cur
                    )
                )
                row_max_scaled = row_max_safe * score_scale
                acc_row = score_mn[m, None].load()
                acc_row_exp = cute.math.exp2(
                    acc_row * score_scale - row_max_scaled,
                    fastmath=True,
                )
                scale_m = Float32(1.0)
                if const_expr(is_first):
                    softmax.row_sum[m] = cute_ops.fadd_reduce(
                        acc_row_exp, init_val=None, arch=80
                    )
                else:
                    scale_m = cute.math.exp2(
                        (row_max_prev - row_max_safe) * score_scale,
                        fastmath=True,
                    )
                    softmax.row_sum[m] = cute_ops.fadd_reduce(
                        acc_row_exp,
                        init_val=softmax.row_sum[m] * scale_m,
                        arch=80,
                    )
                score_mn[m, None].store(acc_row_exp)
                for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                    coordinate = score_coordinates[m, n]
                    shared_probability[coordinate[0], coordinate[1]] = BFloat16(
                        score_mn[m, n]
                    )
                if score_coordinates[m, 0][1] == Int32(0):
                    shared_row_scale[row_id] = scale_m
            if const_expr(self.share_kv_smem and self.kv_is_fp8):
                if const_expr(not self.circular):
                    self._store_fp8_tile_to_bf16_shared(
                        v_fp8_loaded, v_fp8_coords, shared_value
                    )
                else:
                    self._load_fp8_tile_to_bf16_shared(
                        value_cache,
                        v_bases_eff,
                        value_scales,
                        key_scale_bases
                        if const_expr(self.shared_scale_strides)
                        else value_scale_bases,
                        shared_value,
                        thread,
                        tile,
                        request_id,
                        query_position,
                        continuation,
                    )

        if const_expr(self.share_kv_smem and not self.kv_is_fp8):
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, _HEAD_DIM))
            )
        )
        if const_expr(not is_first):
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
        warp_mma_gemm(
            tiled_mma_pv,
            accumulator_output,
            register_probability,
            register_value,
            copy_source_probability,
            copy_source_value,
            copy_probability,
            copy_value,
        )
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        continuation: tuple,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        splits: Int32,
        query_layout: cute.ComposedLayout,
        key_layout: cute.ComposedLayout,
        value_layout: cute.ComposedLayout,
        probability_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
    ) -> None:
        row_idx, kv_head_idx, split_idx = cute.arch.block_idx()
        thread_idx, _, _ = cute.arch.thread_idx()
        thread = Int32(thread_idx)
        split = Int32(split_idx)
        kv_head = Int32(kv_head_idx)
        row = Int32(row_idx)
        request_id = request_ids[row].to(Int64)
        query_position = query_positions[row].to(Int64)
        request_valid = (request_id >= Int64(0)) & (request_id < table_batch)

        k_scale = Float32(1.0)
        v_scale = Float32(1.0)
        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
            k_scale = Float32(k_descale[0])
            v_scale = Float32(v_descale[0])

        allocator = cutlass.utils.SmemAllocator()
        shared_query = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=query_layout,
            byte_alignment=1024,
        )
        shared_key = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=key_layout,
            byte_alignment=1024,
        )
        shared_value = (
            shared_key
            if const_expr(self.share_kv_smem)
            else allocator.allocate_tensor(
                element_type=BFloat16,
                layout=value_layout,
                byte_alignment=1024,
            )
        )
        shared_probability = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=probability_layout,
            byte_alignment=1024,
        )
        shared_row_scale = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_m,), stride=(1,)),
            byte_alignment=16,
        )
        shared_qk_scratch = (
            allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout(
                    (self.qk_n_warps, self.tile_m), stride=(self.tile_m, 1)
                ),
                byte_alignment=16,
            )
            if const_expr(self.qk_n_warps > 1)
            else shared_row_scale
        )
        key_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.tile_n,), stride=(1,)),
            byte_alignment=16,
        )
        value_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.tile_n,), stride=(1,)),
            byte_alignment=16,
        )
        key_scale_bases = (
            allocator.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((self.tile_n,), stride=(1,)),
                byte_alignment=16,
            )
            if const_expr(self.kv_is_fp8_block128)
            else key_bases
        )
        value_scale_bases = (
            allocator.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((self.tile_n,), stride=(1,)),
                byte_alignment=16,
            )
            if const_expr(self.kv_is_fp8_block128 and not self.shared_scale_strides)
            else key_scale_bases
        )

        first_query_head = kv_head * Int32(self.heads_per_kv)
        if (_pointer_as_int64(query, Int64(0)) & Int64(15)) == Int64(0):
            for vector_iter in cutlass.range_constexpr(
                self.tile_m * _HEAD_DIM // (8 * self.threads)
            ):
                vector = thread + Int32(vector_iter * self.threads)
                local_head = vector // Int32(_HEAD_DIM // 8)
                dimension = (vector % Int32(_HEAD_DIM // 8)) * Int32(8)
                valid = (local_head < Int32(self.heads_per_kv)) & (
                    dimension < Int32(self.head_dim)
                )
                query_offset = (
                    row.to(Int64) * Int64(self.q_heads)
                    + (first_query_head + local_head).to(Int64)
                ) * Int64(self.head_dim) + dimension.to(Int64)
                query_offset = cutlass.select_(valid, query_offset, Int64(0))
                destination = shared_ptr_to_u32(
                    shared_query.iterator
                    + cute.crd2idx((local_head, dimension), shared_query.layout)
                )
                _cp_async_load_128b_zfill(
                    destination,
                    _pointer_as_int64(query, query_offset),
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        else:
            query_element = thread
            while query_element < Int32(self.tile_m * _HEAD_DIM):
                local_head = query_element // Int32(_HEAD_DIM)
                dimension = query_element - local_head * Int32(_HEAD_DIM)
                query_value = Float32(0.0)
                if (local_head < Int32(self.heads_per_kv)) & (
                    dimension < Int32(self.head_dim)
                ):
                    query_head = first_query_head + local_head
                    query_offset = (
                        row.to(Int64) * Int64(self.q_heads) + query_head.to(Int64)
                    ) * Int64(self.head_dim) + dimension.to(Int64)
                    query_value = Float32(query[query_offset])
                shared_query[local_head, dimension] = BFloat16(query_value)
                query_element += Int32(self.threads)
        cute.arch.sync_threads()

        qk_thread = (
            thread
            if const_expr(self.qk_n_warps > 1)
            else thread % Int32(self.qk_warps * 32)
        )
        thread_mma_qk = tiled_mma_qk.get_slice(qk_thread)
        thread_mma_pv = tiled_mma_pv.get_slice(thread)
        register_query = thread_mma_qk.make_fragment_A(
            thread_mma_qk.partition_A(shared_query)
        )
        register_key = thread_mma_qk.make_fragment_B(
            thread_mma_qk.partition_B(shared_key)
        )
        shared_value_transposed = layout_utils.transpose_view(shared_value)
        register_probability = thread_mma_pv.make_fragment_A(
            thread_mma_pv.partition_A(shared_probability)
        )
        register_value = thread_mma_pv.make_fragment_B(
            thread_mma_pv.partition_B(shared_value_transposed)
        )
        copy_atom_query_key = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            BFloat16,
        )
        key_num_matrices = 2 if (self.tile_n // self.qk_n_warps) == 8 else 4
        copy_atom_key = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=key_num_matrices),
            BFloat16,
        )
        copy_atom_value = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            BFloat16,
        )
        copy_query = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_qk
        ).get_slice(qk_thread)
        copy_key = cute.make_tiled_copy_B(copy_atom_key, tiled_mma_qk).get_slice(
            qk_thread
        )
        copy_probability = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_pv
        ).get_slice(thread)
        copy_value = cute.make_tiled_copy_B(copy_atom_value, tiled_mma_pv).get_slice(
            thread
        )
        copy_source_query = copy_query.partition_S(shared_query)
        copy_source_key = copy_key.partition_S(shared_key)
        copy_source_probability = copy_probability.partition_S(shared_probability)
        copy_source_value = copy_value.partition_S(shared_value_transposed)
        accumulator_output = cute.make_rmem_tensor(
            thread_mma_pv.partition_shape_C((self.tile_m, _HEAD_DIM)),
            Float32,
        )
        accumulator_output.fill(0.0)
        score_layout = thread_mma_qk.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        ).layout
        score_mn_layout = layout_utils.convert_layout_acc_mn(score_layout)
        score_scale = Float32(softmax_scale * Float32(_LOG2_E))
        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
            score_scale *= k_scale
        softmax = Softmax.create(
            score_scale,
            cute.size(score_mn_layout.shape[0]),
            arch=80,
        )
        softmax.reset()

        tile_count = Int32((self.selection_width + self.tile_n - 1) // self.tile_n)
        tiles_per_split = (tile_count - split + splits - Int32(1)) // splits
        self._mma_selected_tile(
            split,
            row,
            kv_head,
            request_id,
            request_valid,
            query_position,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            block_table,
            selected_positions,
            continuation,
            key_bases,
            value_bases,
            key_scale_bases,
            value_scale_bases,
            shared_query,
            shared_key,
            shared_value,
            shared_probability,
            shared_row_scale,
            shared_qk_scratch,
            score_scale,
            num_cache_pages,
            table_width,
            thread,
            tiled_mma_qk,
            tiled_mma_pv,
            register_query,
            register_key,
            register_probability,
            register_value,
            copy_query,
            copy_key,
            copy_probability,
            copy_value,
            copy_source_query,
            copy_source_key,
            copy_source_probability,
            copy_source_value,
            accumulator_output,
            softmax,
            is_first=True,
        )
        for local_tile in cutlass.range(tiles_per_split - Int32(1), unroll=1):
            tile = split + (Int32(local_tile) + Int32(1)) * splits
            self._mma_selected_tile(
                tile,
                row,
                kv_head,
                request_id,
                request_valid,
                query_position,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                selected_positions,
                continuation,
                key_bases,
                value_bases,
                key_scale_bases,
                value_scale_bases,
                shared_query,
                shared_key,
                shared_value,
                shared_probability,
                shared_row_scale,
                shared_qk_scratch,
                score_scale,
                num_cache_pages,
                table_width,
                thread,
                tiled_mma_qk,
                tiled_mma_pv,
                register_query,
                register_key,
                register_probability,
                register_value,
                copy_query,
                copy_key,
                copy_probability,
                copy_value,
                copy_source_query,
                copy_source_key,
                copy_source_probability,
                copy_source_value,
                accumulator_output,
                softmax,
                is_first=False,
            )

        if const_expr(self.qk_n_warps == 1):
            if thread < Int32(self.qk_warps * 32):
                output_scale = softmax.finalize()
                score_coordinates = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(qk_thread).partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_n))
                    )
                )
                if score_coordinates[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        local_head = score_coordinates[m, 0][0]
                        scale = output_scale[m]
                        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
                            scale *= v_scale
                        shared_row_scale[local_head] = scale
                        if const_expr(
                            not self.direct_output or self.return_lse
                        ) and local_head < Int32(self.heads_per_kv):
                            query_head = first_query_head + local_head
                            lse_offset = (
                                row.to(Int64) * splits.to(Int64) + split.to(Int64)
                            ) * Int64(self.q_heads) + query_head.to(Int64)
                            partial_lse[lse_offset] = Float32(softmax.row_sum[m])
        else:
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(qk_thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            n_warp = score_coordinates[0, 0][1] // Int32(8)
            is_group_leader = (score_coordinates[0, 0][1] % Int32(8)) == Int32(0)
            softmax.row_sum.store(
                cute_ops.warp_reduce(softmax.row_sum.load(), operator.add, width=4)
            )
            if is_group_leader:
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    shared_qk_scratch[n_warp, score_coordinates[m, 0][0]] = Float32(
                        softmax.row_sum[m]
                    )
            cute.arch.sync_threads()
            if score_coordinates[0, 0][1] == Int32(0):
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    local_head = score_coordinates[m, 0][0]
                    s01 = Float32(shared_qk_scratch[0, local_head]) + Float32(
                        shared_qk_scratch[1, local_head]
                    )
                    s23 = Float32(shared_qk_scratch[2, local_head]) + Float32(
                        shared_qk_scratch[3, local_head]
                    )
                    row_sum_cur = s01 + s23
                    row_sum_is_zero_or_nan = (row_sum_cur == Float32(0.0)) | (
                        row_sum_cur != row_sum_cur
                    )
                    safe_row_sum = Float32(
                        cutlass.select_(
                            row_sum_is_zero_or_nan, Float32(1.0), row_sum_cur
                        )
                    )
                    scale = cute.arch.rcp_approx(safe_row_sum)
                    if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
                        scale *= v_scale
                    shared_row_scale[local_head] = scale
                    if const_expr(
                        not self.direct_output or self.return_lse
                    ) and local_head < Int32(self.heads_per_kv):
                        row_lse = (
                            softmax.row_max[m] * score_scale
                            + cute.math.log2(safe_row_sum, fastmath=True)
                        ) * Float32(0.6931471805599453)
                        final_lse = Float32(
                            cutlass.select_(
                                row_sum_is_zero_or_nan, -Float32.inf, row_lse
                            )
                        )
                        query_head = first_query_head + local_head
                        lse_offset = (
                            row.to(Int64) * splits.to(Int64) + split.to(Int64)
                        ) * Int64(self.q_heads) + query_head.to(Int64)
                        partial_lse[lse_offset] = final_lse
        cute.arch.sync_threads()

        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, _HEAD_DIM))
            )
        )
        output_base = (
            row.to(Int64) * Int64(self.q_heads)
            if const_expr(self.direct_output)
            else (row.to(Int64) * splits.to(Int64) + split.to(Int64))
            * Int64(self.q_heads)
        ) * Int64(self.head_dim)
        for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
            scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
            output_mn[m, None].store(output_mn[m, None].load() * scale)
            for n in cutlass.range_constexpr(cute.size(output_mn.shape[1])):
                coordinate = output_coordinates[m, n]
                if (coordinate[0] < Int32(self.heads_per_kv)) & (
                    coordinate[1] < Int32(self.head_dim)
                ):
                    query_head = first_query_head + coordinate[0]
                    offset = (
                        output_base
                        + query_head.to(Int64) * Int64(self.head_dim)
                        + coordinate[1].to(Int64)
                    )
                    if const_expr(self.direct_output):
                        output[offset] = _gated_output(
                            output_mn[m, n],
                            output_gate,
                            row.to(Int64),
                            query_head.to(Int64),
                            self.gate_stride,
                        )
                    else:
                        partial_output[offset] = Float32(output_mn[m, n])


class _SparseGqaMergeKernel:
    """Merge FP32 split-softmax partials into caller-owned BF16 output."""

    def __init__(
        self,
        *,
        q_heads: int,
        return_lse: bool,
        head_dim: int = _HEAD_DIM,
        gate_stride: int = -1,
    ) -> None:
        self.q_heads = int(q_heads)
        self.return_lse = bool(return_lse)
        self.head_dim = int(head_dim)
        self.gate_stride = int(gate_stride)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            partial_output, partial_lse, output, output_lse, output_gate, splits
        ).launch(
            grid=(self.q_heads, rows, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        splits: Int32,
    ) -> None:
        query_head, row, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        row_i = Int64(row)
        head_i = Int64(query_head)
        lane = thread_i % Int32(32)
        warp_id = thread_i // Int32(32)
        weights = cute.make_rmem_tensor((_NUM_SPLITS // 32,), Float32)
        local_maximum = Float32(-Float32.inf)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            split = lane + Int32(slot * 32)
            weight = Float32(-Float32.inf)
            if split < splits:
                offset = (row_i * splits.to(Int64) + split.to(Int64)) * Int64(
                    self.q_heads
                ) + head_i
                weight = Float32(partial_lse[offset])
            weights[slot] = weight
            local_maximum = _fmax2(local_maximum, weight)
        maximum = warp_reduce(local_maximum, _fmax2)

        local_denominator = Float32(0.0)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            weight = Float32(0.0)
            if weights[slot] > Float32(-Float32.inf):
                weight = _exp2_approx(
                    (Float32(weights[slot]) - maximum) * Float32(_LOG2_E)
                )
            weights[slot] = weight
            local_denominator += weight
        denominator = warp_reduce(local_denominator, _add)
        inverse = Float32(0.0)
        if denominator > Float32(0.0):
            inverse = Float32(1.0) / denominator
        if const_expr(self.return_lse) and thread_i == Int32(0):
            merged_lse = Float32(-Float32.inf)
            if denominator > Float32(0.0):
                merged_lse = maximum + cute.math.log2(
                    denominator, fastmath=True
                ) * Float32(0.6931471805599453)
            output_lse[row_i * Int64(self.q_heads) + head_i] = merged_lse

        allocator = cutlass.utils.SmemAllocator()
        shared_weights = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((_NUM_SPLITS,), stride=(1,)),
            byte_alignment=16,
        )
        if warp_id == Int32(0):
            for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                shared_weights[lane + Int32(slot * 32)] = weights[slot]
        cute.arch.sync_threads()

        for tile in cutlass.range_constexpr((self.head_dim + _THREADS - 1) // _THREADS):
            dimension = thread_i + Int32(tile * _THREADS)
            partials = cute.make_rmem_tensor((32,), Float32)
            for split_lane in cutlass.range_constexpr(32):
                total = Float32(0.0)
                for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                    split = Int32(split_lane + slot * 32)
                    if (split < splits) & (dimension < Int32(self.head_dim)):
                        offset = (
                            (row_i * splits.to(Int64) + split.to(Int64))
                            * Int64(self.q_heads)
                            + head_i
                        ) * Int64(self.head_dim) + dimension.to(Int64)
                        total += Float32(partial_output[offset]) * Float32(
                            shared_weights[split]
                        )
                partials[split_lane] = total
            for stage in cutlass.range_constexpr(5):
                for group in cutlass.range_constexpr(32 // (2 << stage)):
                    left = group * (2 << stage)
                    right = left + (1 << stage)
                    partials[left] = Float32(partials[left]) + Float32(partials[right])
            output_offset = (row_i * Int64(self.q_heads) + head_i) * Int64(
                self.head_dim
            ) + dimension.to(Int64)
            if dimension < Int32(self.head_dim):
                output[output_offset] = _gated_output(
                    Float32(partials[0]) * inverse,
                    output_gate,
                    row_i,
                    head_i,
                    self.gate_stride,
                )


# ---------------------------------------------------------------------------
# Compilation and low-level launch helpers
# ---------------------------------------------------------------------------


def _resolve_block_scale_mode(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor | None,
    value_scales: torch.Tensor | None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    check_device: bool = False,
) -> str | None:
    if (key_scales is None) != (value_scales is None):
        raise ValueError(
            "block-scaled selected-position forward requires both key_scales and value_scales"
        )
    if key_scales is None:
        if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                f"SM8x selected-position attention supports BF16 and FP8 caches, got {key_cache.dtype}"
            )
        return None
    assert value_scales is not None
    if k_descale is not None or v_descale is not None:
        raise ValueError(
            "block key_scales/value_scales are mutually exclusive with per-tensor k_descale/v_descale"
        )
    if key_cache.dtype != torch.float8_e4m3fn or value_cache.dtype != torch.float8_e4m3fn:
        raise TypeError(
            "SM8x block key_scales/value_scales require float8_e4m3fn key_cache and value_cache"
        )
    head_dim = int(query.shape[-1])
    if head_dim % _FP8_BLOCK128_GROUP != 0:
        raise ValueError(
            f"per-128 FP8 block scales require head_dim divisible by {_FP8_BLOCK128_GROUP}, got {head_dim}"
        )
    pages, page_size, kv_heads = map(int, key_cache.shape[:3])
    expected_shape = (pages, page_size, kv_heads, head_dim // _FP8_BLOCK128_GROUP)
    for scales, name in ((key_scales, "key_scales"), (value_scales, "value_scales")):
        if check_device and scales.device != query.device:
            raise ValueError(f"{name} must be on the query device")
        if scales.dtype != torch.float32:
            raise TypeError(f"{name} for fp8_block128 must be float32, got {scales.dtype}")
        if tuple(scales.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {tuple(scales.shape)}"
            )
        if not _is_page_token_head_layout(scales):
            raise ValueError(
                f"{name} must have unit inner stride and non-overlapping rows"
            )
    return "fp8_block128"


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _cache_key(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    direct_output: bool,
    return_lse: bool,
    kv_warps: int,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
    first_position: int = -1,
    gate_stride: int = -1,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    block_scale_mode: str | None = None,
) -> tuple[object, ...]:
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    eff_return_lse = bool(return_lse) if direct_output else True
    base_key: tuple[object, ...] = (
        int(device_index),
        int(query.shape[1]),
        int(key_cache.shape[2]),
        int(request_ids.element_size() * 8),
        block_scale_mode if block_scale_mode is not None else key_cache.dtype,
        int(key_cache.shape[1]),
        tuple(map(int, key_cache.stride()[:3])),
        tuple(map(int, value_cache.stride()[:3])),
        bool(direct_output),
        eff_return_lse,
        int(kv_warps),
        int(selection_width),
        int(query.shape[-1]),
        int(selection_groups),
        int(first_position),
        int(gate_stride) if direct_output else -1,
    )
    if block_scale_mode is not None:
        assert key_scales is not None and value_scales is not None
        return (
            *base_key,
            tuple(map(int, key_scales.stride()[:3])),
            tuple(map(int, value_scales.stride()[:3])),
        )
    return base_key


def _compile_forward(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    direct_output: bool,
    return_lse: bool,
    kv_warps: int,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
    first_position: int = -1,
    output_gate: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    block_scale_mode: str | None = None,
) -> tuple[tuple[object, ...], Callable[..., None]]:
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=direct_output,
        return_lse=return_lse,
        kv_warps=kv_warps,
        selection_width=selection_width,
        selection_groups=selection_groups,
        first_position=first_position,
        gate_stride=_output_gate_stride(output_gate, query),
        key_scales=key_scales,
        value_scales=value_scales,
        block_scale_mode=block_scale_mode,
    )
    with _LOCK:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            return key, cached
        (
            _,
            q_heads,
            kv_heads,
            request_id_bits,
            kv_dtype,
            page_size,
            key_strides,
            value_strides,
            direct_output,
            return_lse,
            kv_warps,
            selection_width,
            head_dim,
            selection_groups,
            first_position,
            gate_stride,
        ) = key[:16]
        kv_is_fp8_block128 = kv_dtype == "fp8_block128"
        key_scale_strides = key[16] if kv_is_fp8_block128 else None
        value_scale_strides = key[17] if kv_is_fp8_block128 else None
        request_id_type = Int32 if request_id_bits == 32 else Int64
        kv_is_fp8 = kv_dtype == torch.float8_e4m3fn or kv_is_fp8_block128
        kv_type = Float8E4M3FN if kv_is_fp8 else BFloat16

        kernel = _SelectedPositionPagedForwardKernel(
            q_heads=q_heads,
            kv_heads=kv_heads,
            kv_is_fp8=kv_is_fp8,
            kv_is_fp8_block128=kv_is_fp8_block128,
            key_scale_strides=key_scale_strides,
            value_scale_strides=value_scale_strides,
            direct_output=direct_output,
            return_lse=return_lse,
            kv_warps=kv_warps,
            page_size=page_size,
            key_strides=key_strides,
            value_strides=value_strides,
            selection_width=selection_width,
            head_dim=head_dim,
            selection_groups=selection_groups,
            first_position=first_position,
            gate_stride=gate_stride,
        )
        base_spec_values = (
            q_heads,
            kv_heads,
            request_id_bits,
            str(kv_dtype),
            page_size,
            key_strides,
            value_strides,
            direct_output,
            return_lse,
            kv_warps,
            selection_width,
            head_dim,
            selection_groups,
            first_position,
            gate_stride,
        )
        base_spec_labels = (
            "q_heads",
            "kv_heads",
            "request_id_bits",
            "kv_dtype",
            "page_size",
            "key_strides",
            "value_strides",
            "direct_output",
            "return_lse",
            "kv_warps",
            "selection_width",
            "head_dim",
            "selection_groups",
            "first_position",
            "gate_stride",
        )
        if kv_is_fp8_block128:
            compile_spec = KernelCompileSpec.from_key(
                "attention.paged_sm8x.selected_forward",
                1,
                (*base_spec_values, key_scale_strides, value_scale_strides),
                labels=(*base_spec_labels, "key_scale_strides", "value_scale_strides"),
            )
        else:
            compile_spec = KernelCompileSpec.from_key(
                "attention.paged_sm8x.selected_forward",
                1,
                base_spec_values,
                labels=base_spec_labels,
            )
        with torch.cuda.device(key[0]):
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=key
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(BFloat16),
                _fake_pointer(kv_type),
                _fake_pointer(kv_type),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(Int32),
                _fake_pointer(request_id_type),
                _fake_pointer(Int32),
                _fake_pointer(Int64),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                tuple(
                    _fake_pointer(t) for t in (BFloat16, BFloat16, Int64, Int32, Int64)
                )
                if first_position >= 0
                else (),
                Int64(1),
                Int64(1),
                Int64(1),
                Float32(1.0),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=compile_spec,
            )
        _KERNEL_CACHE[key] = raw
        return key, raw


def _compile_merge(
    *,
    device_index: int,
    q_heads: int,
    head_dim: int,
    return_lse: bool,
    gate_stride: int,
) -> tuple[tuple[object, ...], Callable[..., None]]:
    key = (
        int(device_index),
        int(q_heads),
        int(head_dim),
        bool(return_lse),
        int(gate_stride),
    )
    with _LOCK:
        cached = _MERGE_CACHE.get(key)
        if cached is not None:
            return key, cached
        kernel = _SparseGqaMergeKernel(
            q_heads=q_heads,
            return_lse=return_lse,
            head_dim=head_dim,
            gate_stride=gate_stride,
        )
        with torch.cuda.device(device_index):
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=key
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.paged_sm8x.sparse_gqa_merge",
                    1,
                    key[1:],
                ),
            )
        _MERGE_CACHE[key] = raw
        return key, raw


def precompile_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    selection_width: int = _SELECTION_WIDTH,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
) -> None:
    """Compile the SM8x split forward kernel without mutating storage."""
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
    )
    with torch.cuda.device(query.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "CuTe sparse GQA compilation is forbidden during capture"
            )
        _compile_forward(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            selection_width=selection_width,
            key_scales=key_scales,
            value_scales=value_scales,
            block_scale_mode=block_scale_mode,
        )


def launch_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    softmax_scale: float,
    splits: int,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    raw_program=None,
) -> None:
    """Launch the SM8x split selected-position forward kernel."""
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
        k_descale=k_descale,
        v_descale=v_descale,
        check_device=True,
    )
    with torch.cuda.device(query.device):
        if raw_program is None:
            key, raw_program = _compile_forward(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=False,
                return_lse=True,
                kv_warps=2,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=int(selected_positions.shape[1])
                if selected_positions.ndim == 3
                else 1,
                key_scales=key_scales,
                value_scales=value_scales,
                block_scale_mode=block_scale_mode,
            )
            with _LOCK:
                if _KERNEL_CACHE.get(key) is raw_program:
                    _WARMED[key] = raw_program
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if block_scale_mode == "fp8_block128":
            assert key_scales is not None and value_scales is not None
            kv_type = Float8E4M3FN
            k_scale_ptr = _pointer(key_scales, Float32)
            v_scale_ptr = _pointer(value_scales, Float32)
        else:
            kv_type = (
                Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
            )
            k_scale_ptr = (
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32)
            )
            v_scale_ptr = (
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32)
            )
        run_compiled(
            raw_program,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                k_scale_ptr,
                v_scale_ptr,
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                (),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                int(splits),
                current_cuda_stream(),
            ),
        )


def launch_selected_paged_gqa_direct(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    softmax_scale: float,
    kv_warps: int,
    output_gate: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    raw_program=None,
) -> None:
    """Launch direct SM8x selected-position attention with optional sigmoid output gate."""
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
        k_descale=k_descale,
        v_descale=v_descale,
        check_device=True,
    )
    kv_warps = int(kv_warps)
    _output_gate_stride(output_gate, query)
    with torch.cuda.device(query.device):
        if raw_program is None:
            key, raw_program = _compile_forward(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=True,
                return_lse=output_lse is not None,
                kv_warps=kv_warps,
                output_gate=output_gate,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=int(selected_positions.shape[1])
                if selected_positions.ndim == 3
                else 1,
                key_scales=key_scales,
                value_scales=value_scales,
                block_scale_mode=block_scale_mode,
            )
            with _LOCK:
                if _KERNEL_CACHE.get(key) is raw_program:
                    _WARMED[key] = raw_program
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if block_scale_mode == "fp8_block128":
            assert key_scales is not None and value_scales is not None
            kv_type = Float8E4M3FN
            k_scale_ptr = _pointer(key_scales, Float32)
            v_scale_ptr = _pointer(value_scales, Float32)
        else:
            kv_type = (
                Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
            )
            k_scale_ptr = (
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32)
            )
            v_scale_ptr = (
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32)
            )
        run_compiled(
            raw_program,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                k_scale_ptr,
                v_scale_ptr,
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32),
                _pointer(output_lse, Float32)
                if output_lse is not None
                else _fake_pointer(Float32),
                _pointer(output, BFloat16),
                _pointer(output_gate, BFloat16)
                if output_gate is not None
                else _fake_pointer(BFloat16),
                (),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                1,
                current_cuda_stream(),
            ),
        )


def launch_sparse_gqa_merge(
    *,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    rows: int,
    splits: int,
    output_gate: torch.Tensor | None = None,
    raw_program=None,
) -> None:
    """Launch SM8x split-softmax merge into caller-owned BF16 output."""
    gate_stride = _output_gate_stride(output_gate, output[:rows])
    device_index = partial_output.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    q_heads = int(partial_output.shape[2])
    return_lse = output_lse is not None
    with torch.cuda.device(device_index):
        if raw_program is None:
            key, raw_program = _compile_merge(
                device_index=device_index,
                q_heads=q_heads,
                head_dim=int(output.shape[-1]),
                return_lse=return_lse,
                gate_stride=gate_stride,
            )
            with _LOCK:
                if _MERGE_CACHE.get(key) is raw_program:
                    _MERGE_WARMED[key] = raw_program
        if compile_only_launches_enabled():
            for program in program_keys(raw_program):
                record_program(program)
            return
        run_compiled(
            raw_program,
            (
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _pointer(output, BFloat16),
                _pointer(output_lse, Float32)
                if output_lse is not None
                else _fake_pointer(Float32),
                _pointer(output_gate, BFloat16)
                if output_gate is not None
                else _fake_pointer(BFloat16),
                int(rows),
                int(splits),
                current_cuda_stream(),
            ),
        )


def compile_sparse_paged_gqa(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    direct_kv_warps: int = 2,
    selected_forward_fp8: bool = False,
    return_lse: bool = False,
    output_gate: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    direct: bool | None = None,
) -> dict[str, object]:
    """Precompile SM8x selected-position paged GQA programs for direct and/or split routes."""
    del selected_forward_fp8
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
    )
    selection_width = int(selected_positions.shape[-1])
    selection_groups = (
        int(selected_positions.shape[1]) if selected_positions.ndim == 3 else 1
    )
    gate_stride = _output_gate_stride(output_gate, query)
    device_index = (
        torch.cuda.current_device()
        if query.device.index is None
        else int(query.device.index)
    )
    programs: dict[str, object] = {}
    if direct is None or direct:
        _, programs["direct"] = _compile_forward(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=True,
            return_lse=bool(return_lse),
            kv_warps=int(direct_kv_warps),
            selection_width=selection_width,
            selection_groups=selection_groups,
            output_gate=output_gate,
            key_scales=key_scales,
            value_scales=value_scales,
            block_scale_mode=block_scale_mode,
        )
    if direct is None or not direct:
        _, programs["split"] = _compile_forward(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            selection_width=selection_width,
            selection_groups=selection_groups,
            output_gate=None,
            key_scales=key_scales,
            value_scales=value_scales,
            block_scale_mode=block_scale_mode,
        )
        _, programs["merge"] = _compile_merge(
            device_index=device_index,
            q_heads=int(query.shape[1]),
            head_dim=int(query.shape[-1]),
            return_lse=bool(return_lse),
            gate_stride=gate_stride,
        )
    return programs


def launch_sparse_paged_gqa(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None = None,
    output_gate: torch.Tensor | None = None,
    partial_output: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    block_n: int = 16,
    splits: int = 1,
    direct_kv_warps: int = 2,
    selected_forward_fp8: bool | None = None,
    direct: bool | None = None,
    _prepared: dict[str, object] | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch SM8x direct or split+merge selected-position paged attention."""
    del block_n, selected_forward_fp8
    rows = int(query.shape[0])
    scale = float(query.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    use_direct = (int(splits) <= 1) if direct is None else bool(direct)
    if use_direct:
        launch_selected_paged_gqa_direct(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=selected_positions,
            query_positions=query_positions,
            output=output,
            output_lse=output_lse,
            softmax_scale=scale,
            kv_warps=int(direct_kv_warps),
            output_gate=output_gate,
            key_scales=key_scales,
            value_scales=value_scales,
            raw_program=None if _prepared is None else _prepared.get("direct"),
        )
        return output

    if partial_output is None or partial_lse is None:
        raise ValueError("split sparse_paged_gqa requires partial_output and partial_lse scratch")
    launch_sparse_gqa_split(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=scale,
        splits=int(splits),
        key_scales=key_scales,
        value_scales=value_scales,
        raw_program=None if _prepared is None else _prepared.get("split"),
    )
    launch_sparse_gqa_merge(
        partial_output=partial_output,
        partial_lse=partial_lse,
        output=output,
        output_lse=output_lse,
        rows=rows,
        splits=int(splits),
        output_gate=output_gate,
        raw_program=None if _prepared is None else _prepared.get("merge"),
    )
    return output


# ---------------------------------------------------------------------------
# PreparedSelectedAttention (PreparationSession + functional custom-op)
# ---------------------------------------------------------------------------


def tensor_facts(tensor: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    return (
        tuple(map(int, tensor.shape)),
        tuple(map(int, tensor.stride())),
        str(tensor.dtype).removeprefix("torch."),
    )


def metadata_tensor(facts: tuple[tuple[int, ...], tuple[int, ...], str]) -> torch.Tensor:
    shape, stride, dtype = facts
    return torch.empty_strided(shape, stride, dtype=getattr(torch, dtype), device="meta")


def _is_contiguous_facts(facts: tuple[tuple[int, ...], tuple[int, ...], str]) -> bool:
    shape, stride, _ = facts
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride), strict=True):
        if size > 1 and step != expected:
            return False
        expected *= size
    return True


def _is_page_token_head_facts(facts: tuple[tuple[int, ...], tuple[int, ...], str]) -> bool:
    shape, stride, _ = facts
    if len(shape) != 4 or stride[3] != 1:
        return False
    _, page_size, kv_heads, inner_dim = shape
    page_stride, token_stride, head_stride, _ = stride
    if min(page_stride, token_stride, head_stride) <= 0:
        return False
    token_span = (kv_heads - 1) * head_stride + inner_dim
    page_span = (page_size - 1) * token_stride + token_span
    return head_stride >= inner_dim and token_stride >= token_span and page_stride >= page_span


@dataclass(frozen=True)
class Query:
    operands: tuple
    output_gate: tuple | None = None
    key_scales: tuple | None = None
    value_scales: tuple | None = None
    return_lse: bool = False
    output_contiguous: bool = True

    @property
    def rows(self) -> int:
        return int(self.operands[0][0][0])

    @property
    def direct(self) -> bool:
        return self.rows > split_row_limit(self.operands[1][0][2])

    @property
    def allows_direct(self) -> bool:
        if self.direct:
            return True
        kv_heads = int(self.operands[1][0][2])
        if kv_heads <= 0 or self.rows * kv_heads < _MIN_DIRECT_CTAS:
            return False
        return (
            self.output_contiguous
            and _is_contiguous_facts(self.operands[0])
            and _is_page_token_head_facts(self.operands[1])
            and _is_page_token_head_facts(self.operands[2])
        )


def _direct_tactics() -> tuple[tuple[int, int], ...]:
    return ((1, 4), (1, 2), (1, 1))


def _tactics(query: Query) -> tuple[tuple[int, int], ...]:
    if query.direct:
        return _direct_tactics()
    tactics = ((4, 2), (8, 2), (16, 2), (32, 2), (64, 2))
    return tactics + _direct_tactics() if query.allows_direct else tactics


@dataclass(frozen=True)
class _SelectedConfig:
    splits: int
    kv_warps: int

    def to_dict(self) -> dict[str, object]:
        return {"splits": int(self.splits), "kv_warps": int(self.kv_warps)}

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> _SelectedConfig:
        return cls(splits=int(payload["splits"]), kv_warps=int(payload["kv_warps"]))


def _encode_selected_query(query: Query) -> dict[str, object]:
    return {
        "operands": query.operands,
        "output_gate": query.output_gate,
        "key_scales": query.key_scales,
        "value_scales": query.value_scales,
        "return_lse": bool(query.return_lse),
        "output_contiguous": bool(query.output_contiguous),
    }


def _validate_selected_query(query: Query, _device) -> None:
    if not isinstance(query, Query):
        raise TypeError("query must be selected_attention_sm8x.Query")


def _validate_selected_config(query: Query, config: _SelectedConfig, _device) -> None:
    if not isinstance(config, _SelectedConfig):
        raise TypeError("config must be _SelectedConfig")
    if (config.splits, config.kv_warps) not in _tactics(query):
        raise ValueError(
            f"unsupported SM8x selected attention tactic {(config.splits, config.kv_warps)}"
        )


def _default_selected_config(query: Query, _device) -> _SelectedConfig:
    splits, kv_warps = _tactics(query)[0]
    return _SelectedConfig(splits=splits, kv_warps=kv_warps)


def _selected_parameters(query: Query, _device):
    tactics = _tactics(query)
    return {
        "splits": tuple(dict.fromkeys(t[0] for t in tactics)),
        "kv_warps": tuple(dict.fromkeys(t[1] for t in tactics)),
    }


CONTRACT = TuningContract(
    component_id=COMPONENT_ID,
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(
        {"operands", "output_gate", "key_scales", "value_scales", "return_lse", "output_contiguous"}
    ),
    config_fields=frozenset({"splits", "kv_warps"}),
    encode_query=_encode_selected_query,
    encode_config=_SelectedConfig.to_dict,
    decode_config=_SelectedConfig.from_config,
    validate_query=_validate_selected_query,
    validate_config=_validate_selected_config,
    default_config=_default_selected_config,
    knobs=(
        Knob(name="splits", values=(1, 4, 8, 16, 32, 64), binding=ParameterBinding.COMPILE),
        Knob(name="kv_warps", values=(1, 2, 4), binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=1,
    parameters=_selected_parameters,
)


@program_cache(scope="preparation")
def compile_attention(
    operands,
    gate_facts,
    warps: int,
    ordinal: int,
    direct: bool,
    key_scales_facts=None,
    value_scales_facts=None,
    return_lse: bool = False,
) -> dict[str, object]:
    q, k, v, requests, selected = map(metadata_tensor, operands)
    with torch.cuda.device(ordinal), compile_only_launches():
        return compile_sparse_paged_gqa(
            query=q,
            key_cache=k,
            value_cache=v,
            request_ids=requests,
            selected_positions=selected,
            direct_kv_warps=int(warps),
            return_lse=bool(return_lse),
            output_gate=metadata_tensor(gate_facts) if gate_facts is not None else None,
            key_scales=metadata_tensor(key_scales_facts) if key_scales_facts is not None else None,
            value_scales=metadata_tensor(value_scales_facts) if value_scales_facts is not None else None,
            direct=bool(direct),
        )


@dataclass(frozen=True)
class State:
    query: Query
    tactic: tuple[int, int]
    programs: dict[str, object]


def _run_selected(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pages: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    descale: torch.Tensor | None,
    scratch: torch.Tensor,
    state: State,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, heads, dim = map(int, query.shape)
    splits, warps = state.tactic
    is_direct = splits == 1
    partial = lse = None
    if not is_direct:
        size = rows * splits * heads * dim
        values = scratch.view(torch.float32)
        partial = values[:size].view(rows, splits, heads, dim)
        lse = values[size : size + rows * splits * heads].view(rows, splits, heads)
    k_descale = None if key_scales is not None else descale
    v_descale = None if value_scales is not None else descale
    return launch_sparse_paged_gqa(
        query=query,
        key_cache=key,
        value_cache=value,
        block_table=pages,
        request_ids=requests,
        query_positions=positions,
        selected_positions=selected,
        output=output,
        output_lse=output_lse,
        partial_output=partial,
        partial_lse=lse,
        softmax_scale=dim**-0.5,
        splits=splits,
        direct_kv_warps=warps,
        direct=is_direct,
        output_gate=output_gate,
        k_descale=k_descale,
        v_descale=v_descale,
        key_scales=key_scales,
        value_scales=value_scales,
        _prepared=state.programs,
    )


@torch.library.custom_op(
    "flare_sm8x::selected_gqa",
    mutates_args=("output", "output_lse", "scratch"),
)
def _execute_sm8x(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pages: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    selected: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    descale: torch.Tensor | None,
    scratch: torch.Tensor,
    handle: int,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    output_lse: torch.Tensor | None = None,
) -> None:
    p = plan_from_handle(handle)
    _run_selected(
        query,
        key,
        value,
        pages,
        requests,
        positions,
        selected,
        output,
        output_gate,
        descale,
        scratch,
        require_prepared(p, COMPONENT_ID, query.device),
        key_scales=key_scales,
        value_scales=value_scales,
        output_lse=output_lse,
    )


@_execute_sm8x.register_fake
def _fake_execute_sm8x(
    query,
    key,
    value,
    pages,
    requests,
    positions,
    selected,
    output,
    output_gate,
    descale,
    scratch,
    handle,
    key_scales=None,
    value_scales=None,
    output_lse=None,
) -> None:
    pass


class PreparedSelectedAttention:
    """Prepared SM80/SM86/SM89 selected-position paged GQA/MQA attention."""

    key_scales = None
    value_scales = None
    output_lse = None
    lse_layout = None
    scale_caches = (None, None)

    def __init__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        pages: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        selected: torch.Tensor,
        output: torch.Tensor,
        *,
        output_gate: torch.Tensor | None = None,
        output_lse: torch.Tensor | None = None,
        key_scales: torch.Tensor | None = None,
        value_scales: torch.Tensor | None = None,
        session,
        workspace,
        name: str,
    ) -> None:
        if (key_scales is None) != (value_scales is None):
            raise ValueError("key_scales and value_scales must be provided together")
        if output_lse is not None and (
            output_lse.ndim != 2
            or int(output_lse.shape[0]) < int(query.shape[0])
            or int(output_lse.shape[1]) != int(query.shape[1])
            or output_lse.dtype != torch.float32
            or not output_lse.is_contiguous()
            or output_lse.device != query.device
        ):
            raise ValueError(
                "output_lse must be contiguous float32 [>=rows, heads] on the query device"
            )
        self.arguments = (query, key, value, pages, requests, positions, selected, output)
        paged.validate_output_gate(output_gate, query)
        self.output_gate = output_gate
        self.output_lse = output_lse
        self.key_scales = key_scales
        self.value_scales = value_scales
        self.descale = (
            None
            if key_scales is not None
            else persistent_empty((1,), torch.float32, query.device).fill_(1)
        )
        q = Query(
            tuple(tensor_facts(x) for x in (query, key, value, requests, selected)),
            tensor_facts(output_gate) if output_gate is not None else None,
            tensor_facts(key_scales) if key_scales is not None else None,
            tensor_facts(value_scales) if value_scales is not None else None,
            return_lse=output_lse is not None,
            output_contiguous=output.is_contiguous(),
        )
        device, heads, dim = query.device, int(query.shape[1]), int(query.shape[2])

        def _scratch_nbytes(cfg: _SelectedConfig) -> int:
            return 0 if cfg.splits == 1 else q.rows * cfg.splits * heads * (dim + 1) * 4

        def _compile_jobs(cfg: _SelectedConfig, dev):
            return (
                CompileJob.create(
                    "hyperflare_ampere_ada_recipes.components.selected_attention_sm8x:compile_attention",
                    q.operands,
                    q.output_gate,
                    cfg.kv_warps,
                    dev.ordinal,
                    cfg.splits == 1,
                    q.key_scales,
                    q.value_scales,
                    q.return_lse,
                ),
            )

        def _memory(cfg: _SelectedConfig, _dev):
            return MemoryRequirements(
                scratch=(
                    scratch_buffer_spec(
                        COMPONENT_ID, nbytes=_scratch_nbytes(cfg), device=device
                    ),
                )
            )

        def _materialize(selection, dev) -> State:
            cfg = selection.config
            programs = compile_attention(
                q.operands,
                q.output_gate,
                cfg.kv_warps,
                dev.ordinal,
                cfg.splits == 1,
                q.key_scales,
                q.value_scales,
                q.return_lse,
            )
            load_programs(programs)
            return attach_programs(
                State(q, (cfg.splits, cfg.kv_warps), programs), *programs.values()
            )

        self.plan = Plan(
            contract=CONTRACT,
            query=q,
            invocation=FrozenMapping(),
            override=None,
            shared=False,
            _compile_jobs=_compile_jobs,
            _memory_requirements=_memory,
            _materialize=_materialize,
            _device=device,
        )
        self._eager_state: State | None = None

        if session is not None:
            declaration, declaration_gate = self.arguments, self.output_gate
            declaration_scales = (self.key_scales, self.value_scales)
            declaration_lse = self.output_lse

            def call(state: State, benchmark: bool = False):
                args, gate, lse = declaration, declaration_gate, declaration_lse
                produce = None
                if benchmark:
                    def inputs():
                        a, k, v, pt, r, pos, ids, out = declaration
                        a, pt, r, pos, ids, out = (
                            torch.empty_like(x) for x in (a, pt, r, pos, ids, out)
                        )
                        a.normal_(std=0.2)
                        pt.zero_()
                        r.zero_()
                        length = min(4096, int(pt.shape[1]) * int(key.shape[1]))
                        pos.fill_(length - 1)
                        indices = torch.arange(ids.shape[-1], device=ids.device)
                        ids.copy_(torch.where(indices < length, indices, -1))
                        return (a, k, v, pt, r, pos, ids, out), a.clone()

                    args, seed = benchmark_resource(session, ("selected_gqa_sm8x", name), inputs)
                    produce = lambda: args[0].copy_(seed)
                    if gate is not None:
                        gate = benchmark_resource(
                            session,
                            ("selected_gqa_sm8x_gate", name),
                            lambda: torch.empty_strided(
                                output_gate.shape,
                                output_gate.stride(),
                                device=output_gate.device,
                                dtype=output_gate.dtype,
                            ).normal_(),
                        )
                    if lse is not None:
                        lse = benchmark_resource(
                            session,
                            ("selected_gqa_sm8x_lse", name),
                            lambda: torch.empty_like(declaration_lse),
                        )
                splits = state.tactic[0]
                nbytes = (
                    0
                    if splits == 1
                    else q.rows * splits * heads * (dim + 1) * 4
                )
                scratch = planned_scratch(
                    (scratch_buffer_spec(COMPONENT_ID, nbytes=nbytes, device=device),),
                    workspace,
                )
                return PreparedCall(
                    run=lambda: _run_selected(
                        *args,
                        gate,
                        self.descale,
                        scratch,
                        state,
                        *declaration_scales,
                        output_lse=lse,
                    ),
                    output=args[-1],
                    produce=produce,
                    owners=prime_owners(
                        workspace, scratch, (args, gate, declaration_scales, lse)
                    ),
                )

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=lambda state: replace(call(state, True), owners=()),
                        benchmark_call=lambda state: call(state, True),
                    ),
                ),
            )
            register_finalizer(session, lambda: self._bind(workspace), workspace=workspace)
        else:
            ordinal = 0 if device.index is None else int(device.index)
            cfg = _default_selected_config(q, None)
            programs = compile_attention(
                q.operands,
                q.output_gate,
                cfg.kv_warps,
                ordinal,
                cfg.splits == 1,
                q.key_scales,
                q.value_scales,
                q.return_lse,
            )
            load_programs(programs)
            self._eager_state = State(q, (cfg.splits, cfg.kv_warps), programs)
            nbytes = _scratch_nbytes(cfg)
            self.scratch = planned_scratch(
                (scratch_buffer_spec(COMPONENT_ID, nbytes=nbytes, device=device),),
                workspace,
            )

    def _bind(self, workspace) -> None:
        self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)

    def functional(self, *, session) -> PreparedSelectedAttention:
        self.cache = self.arguments[1:3]
        self.scale_caches = (self.key_scales, self.value_scales)
        self.output_layout = (
            tuple(self.arguments[-1].shape),
            tuple(self.arguments[-1].stride()),
        )
        self.lse_layout = (
            None
            if self.output_lse is None
            else (
                tuple(self.output_lse.shape),
                tuple(self.output_lse.stride()),
                self.output_lse.dtype,
            )
        )
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self) -> None:
        self.scratch_layout = tuple(
            (tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs()
        )
        self.arguments = (
            self.output_gate
        ) = self.output_lse = self.scratch = self.key_scales = self.value_scales = None

    def __call__(
        self,
        query: torch.Tensor | None = None,
        pages: torch.Tensor | None = None,
        requests: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
        *,
        output_gate: torch.Tensor | None = None,
    ):
        if self.arguments is not None:
            if self._eager_state is not None:
                _run_selected(
                    *self.arguments,
                    self.output_gate,
                    self.descale,
                    self.scratch,
                    self._eager_state,
                    self.key_scales,
                    self.value_scales,
                    output_lse=self.output_lse,
                )
            else:
                _execute_sm8x(
                    *self.arguments,
                    self.output_gate,
                    self.descale,
                    self.scratch,
                    self.plan.handle,
                    self.key_scales,
                    self.value_scales,
                    self.output_lse,
                )
            return (
                self.arguments[-1]
                if self.output_lse is None
                else (self.arguments[-1], self.output_lse)
            )

        assert (
            query is not None
            and pages is not None
            and requests is not None
            and positions is not None
            and selected is not None
        )
        output = torch.empty_strided(
            *self.output_layout, dtype=query.dtype, device=query.device
        ).zero_()
        output_lse = (
            None
            if self.lse_layout is None
            else torch.empty_strided(
                self.lse_layout[0],
                self.lse_layout[1],
                dtype=self.lse_layout[2],
                device=query.device,
            )
        )
        (scratch,) = (
            torch.empty(shape, dtype=dtype, device=query.device)
            for shape, dtype in self.scratch_layout
        )
        _execute_sm8x(
            query,
            *self.cache,
            pages,
            requests,
            positions,
            selected,
            output,
            output_gate,
            self.descale,
            scratch,
            self.plan.handle,
            *self.scale_caches,
            output_lse,
        )
        return output if output_lse is None else (output, output_lse)


def clear_caches() -> None:
    """Clear process-local compiled and warm-launch state."""
    with _LOCK:
        _KERNEL_CACHE.clear()
        _WARMED.clear()
        _MERGE_CACHE.clear()
        _MERGE_WARMED.clear()


__all__ = [
    "COMPONENT_ID",
    "CONTRACT",
    "PreparedSelectedAttention",
    "Query",
    "State",
    "clear_caches",
    "compile_attention",
    "compile_sparse_paged_gqa",
    "launch_selected_paged_gqa_direct",
    "launch_sparse_gqa_merge",
    "launch_sparse_gqa_split",
    "launch_sparse_paged_gqa",
    "metadata_tensor",
    "precompile_sparse_gqa_split",
    "split_row_limit",
    "tensor_facts",
    "write_fp8_block128_kv",
]
