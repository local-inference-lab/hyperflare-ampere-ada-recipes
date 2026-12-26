# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Software FP8 E4M3FN and BF16x2 conversion helpers for Ampere (SM80/SM86) and Ada (SM89).

Provides:
- ``uses_software_fp8``: capability check returning ``True`` on Ampere
  (SM80/SM86), where FP8 conversion runs in software, and ``False`` on Ada
  (SM89), which provides native ``cvt.rn.f16x2.e4m3x2`` instructions.
- ``f32_to_e4m3fn_u8``: Triton ``@triton.jit`` helper converting FP32 values to
  FP8 E4M3FN ``uint8`` encodings with round-to-nearest-even.
- ``fp8x4_e4m3_to_bfloat2x2_sm8x``: CuTe DSL helper widening four packed E4M3
  bytes into two packed BF16x2 registers via software PTX on SM80/SM86 and via
  native ``cvt.rn.f16x2.e4m3x2`` on SM89.
- ``bfloat2_mul_sm8x``: CuTe DSL element-wise packed BF16x2 multiply via FP32
  arithmetic for SM80/SM86/SM89 targets, which lack native ``mul.bf16x2``.
"""

from __future__ import annotations

from typing import Tuple

from cutlass import Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import register_native_triton_jit
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_bfloat2x2_via_f16

from .capabilities import require_ampere_or_ada, supports_native_fp8


def uses_software_fp8(device: object = None) -> bool:
    """Return ``True`` on Ampere (SM80/SM86) and ``False`` on Ada (SM89).

    Accepts a ``(major, minor)`` compute-capability tuple, an object exposing a
    ``compute_capability`` tuple, a CUDA ``torch.device``, a device index/name,
    or ``None`` for the active CUDA device.
    """
    if isinstance(device, tuple):
        cap = require_ampere_or_ada(device, context="uses_software_fp8")
        return not supports_native_fp8(cap)
    cc = getattr(device, "compute_capability", None)
    if isinstance(cc, tuple) and len(cc) >= 2:
        cap = require_ampere_or_ada(
            (int(cc[0]), int(cc[1])), context="uses_software_fp8"
        )
        return not supports_native_fp8(cap)
    if isinstance(device, torch.device) and device.type != "cuda":
        raise ValueError(f"uses_software_fp8 requires a CUDA device, got {device}")
    resolved = torch.cuda.current_device() if device is None else device
    props = torch.cuda.get_device_properties(resolved)
    cap = require_ampere_or_ada(
        (int(props.major), int(props.minor)), context="uses_software_fp8"
    )
    return not supports_native_fp8(cap)


@triton.jit
def f32_to_e4m3fn_u8(val):
    """Convert FP32 values to FP8 E4M3FN uint8 encodings with round-to-nearest-even.

    Clamps finite magnitudes to 448.0, handles normal and subnormal E4M3FN
    ranges, and encodes NaN values as 0x7F with the input sign bit preserved.
    """
    x = val.to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    clamped = tl.minimum(tl.abs(x), 448.0)
    cbits = clamped.to(tl.uint32, bitcast=True)
    exp = ((cbits >> 23) & 0xFF).to(tl.int32)
    mant = cbits & 0x7FFFFF
    # Normal E4M3FN: unbiased exp >= -6 -> fp32 exp >= 121.
    e_norm = exp - 120
    # Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa (shift 20).
    mant_hi = mant >> 20
    mant_rem = mant & 0xFFFFF
    round_up = (mant_rem > 0x80000) | ((mant_rem == 0x80000) & ((mant_hi & 1) != 0))
    m_norm = mant_hi + tl.where(round_up, 1, 0)
    carry = m_norm >= 8
    e_norm = e_norm + tl.where(carry, 1, 0)
    m_norm = tl.where(carry, 0, m_norm)
    norm_u8 = tl.minimum(((e_norm.to(tl.uint32) << 3) | m_norm), 0x7E)
    # Subnormal E4M3FN: value = k * 2^-9, k in 0..7 -> scale by 2^9 = 512.0 and RNE.
    sub_scaled = clamped * 512.0
    sub_floor = tl.floor(sub_scaled)
    sub_frac = sub_scaled - sub_floor
    sub_i = sub_floor.to(tl.uint32)
    sub_up = (sub_frac > 0.5) | ((sub_frac == 0.5) & ((sub_i & 1) != 0))
    sub_u8 = sub_i + tl.where(sub_up, 1, 0)
    mag_u8 = tl.where(exp >= 121, norm_u8, sub_u8)
    out = tl.where(is_nan, 0x7F, mag_u8) | sign
    return out.to(tl.uint8)


register_native_triton_jit(f32_to_e4m3fn_u8)


_SW_FP8X4_TO_BF16X2X2_PTX = """
{
    .reg .u32 b0, b1, b2, b3, s0, s1, s2, s3, em0, em1, em2, em3;
    .reg .u32 n0, n1, n2, n3, r0, r1, r2, r3;
    .reg .f32 f0, f1, f2, f3;
    .reg .pred p0, p1, p2, p3, q0, q1, q2, q3;

    // Extract 4 bytes
    and.b32 b0, $2, 0xFF;
    bfe.u32 b1, $2, 8, 8;
    bfe.u32 b2, $2, 16, 8;
    shr.u32 b3, $2, 24;

    // Byte 0 -> r0 (low 16 bits)
    and.b32 s0, b0, 0x80; shl.b32 s0, s0, 8;
    and.b32 em0, b0, 0x7F;
    shl.b32 n0, em0, 4; add.u32 n0, n0, 0x3C00;
    cvt.rn.f32.u32 f0, em0; mul.f32 f0, f0, 0f3B000000; mov.b32 r0, f0; shr.u32 r0, r0, 16;
    setp.lt.u32 p0, em0, 8;
    setp.eq.u32 q0, em0, 0x7F;
    selp.u32 r0, r0, n0, p0;
    selp.u32 r0, 0x7FC0, r0, q0;
    or.b32 r0, r0, s0;

    // Byte 1 -> r1 (low 16 bits)
    and.b32 s1, b1, 0x80; shl.b32 s1, s1, 8;
    and.b32 em1, b1, 0x7F;
    shl.b32 n1, em1, 4; add.u32 n1, n1, 0x3C00;
    cvt.rn.f32.u32 f1, em1; mul.f32 f1, f1, 0f3B000000; mov.b32 r1, f1; shr.u32 r1, r1, 16;
    setp.lt.u32 p1, em1, 8;
    setp.eq.u32 q1, em1, 0x7F;
    selp.u32 r1, r1, n1, p1;
    selp.u32 r1, 0x7FC0, r1, q1;
    or.b32 r1, r1, s1;
    prmt.b32 $0, r0, r1, 0x5410;

    // Byte 2 -> r2 (low 16 bits)
    and.b32 s2, b2, 0x80; shl.b32 s2, s2, 8;
    and.b32 em2, b2, 0x7F;
    shl.b32 n2, em2, 4; add.u32 n2, n2, 0x3C00;
    cvt.rn.f32.u32 f2, em2; mul.f32 f2, f2, 0f3B000000; mov.b32 r2, f2; shr.u32 r2, r2, 16;
    setp.lt.u32 p2, em2, 8;
    setp.eq.u32 q2, em2, 0x7F;
    selp.u32 r2, r2, n2, p2;
    selp.u32 r2, 0x7FC0, r2, q2;
    or.b32 r2, r2, s2;

    // Byte 3 -> r3 (low 16 bits)
    and.b32 s3, b3, 0x80; shl.b32 s3, s3, 8;
    and.b32 em3, b3, 0x7F;
    shl.b32 n3, em3, 4; add.u32 n3, n3, 0x3C00;
    cvt.rn.f32.u32 f3, em3; mul.f32 f3, f3, 0f3B000000; mov.b32 r3, f3; shr.u32 r3, r3, 16;
    setp.lt.u32 p3, em3, 8;
    setp.eq.u32 q3, em3, 0x7F;
    selp.u32 r3, r3, n3, p3;
    selp.u32 r3, 0x7FC0, r3, q3;
    or.b32 r3, r3, s3;
    prmt.b32 $1, r2, r3, 0x5410;
}
"""


@dsl_user_op
def fp8x4_e4m3_to_bfloat2x2_sm8x(
    packed: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Widen four packed E4M3 bytes into two packed BF16x2 registers on SM80/SM86/SM89.

    Uses ``b12x._lib.intrinsics.packed.fp8x4_e4m3_to_bfloat2x2_via_f16`` on
    Ada (SM89) and software PTX bit manipulation on Ampere (SM80/SM86).
    """
    if get_sm_version() >= 89:
        return fp8x4_e4m3_to_bfloat2x2_via_f16(packed, loc=loc, ip=ip)
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        _SW_FP8X4_TO_BF16X2X2_PTX,
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    hi = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    return Uint32(lo), Uint32(hi)


_SW_BFLOAT2_MUL_PTX = """
{
    .reg .b32 a_lo, a_hi, b_lo, b_hi;
    .reg .f32 fa0, fa1, fb0, fb1, r0, r1;
    shl.b32 a_lo, $1, 16;
    and.b32 a_hi, $1, 0xFFFF0000;
    shl.b32 b_lo, $2, 16;
    and.b32 b_hi, $2, 0xFFFF0000;
    mov.b32 fa0, a_lo;
    mov.b32 fa1, a_hi;
    mov.b32 fb0, b_lo;
    mov.b32 fb1, b_hi;
    mul.rn.f32 r0, fa0, fb0;
    mul.rn.f32 r1, fa1, fb1;
    cvt.rn.bf16x2.f32 $0, r1, r0;
}
"""


@dsl_user_op
def bfloat2_mul_sm8x(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Multiply two packed BF16x2 registers element-wise on SM80/SM86/SM89.

    Ampere and Ada architectures do not expose ``mul.bf16x2`` PTX instructions,
    so both lanes are unpacked to FP32, multiplied with round-to-nearest-even,
    and repacked via ``cvt.rn.bf16x2.f32``.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            _SW_BFLOAT2_MUL_PTX,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


__all__ = [
    "_SW_FP8X4_TO_BF16X2X2_PTX",
    "bfloat2_mul_sm8x",
    "f32_to_e4m3fn_u8",
    "fp8x4_e4m3_to_bfloat2x2_sm8x",
    "uses_software_fp8",
]
