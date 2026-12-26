# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch Ampere/Ada small-M (M <= 8) EXL3 MUL1 GEMV with fused H128 rotations.

Computes ``y = (H128(x * suh) @ W_trellis) @ H128 * svh`` in one kernel launch:
- Fuses ``had_pre`` (``x * suh -> H128 -> FP16`` in double-buffered shared memory) per k128 chunk.
- Streams 8 contiguous 16x16 trellis tiles (128 output columns) via 2-stage 16-byte coalesced
  ``cp.async.cg.shared.global``.
- Uses native ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` Tensor Cores (1 MMA per
  16x16 tile covering all ``M in 1..8`` rows simultaneously).
- Uses cross-CTA split-K with deterministic ``atom.acq_rel.gpu.global.add`` last-CTA reduction
  in L2 when ``N // 128`` underfills the GPU's SMs, auto-resetting the counter for CUDA graphs.
- Fuses ``had_post`` (128-point warp-shuffle WHT + ``* svh`` + BF16/FP16 vectorized 64-bit store)
  directly in the epilogue with zero intermediate ``gemm_output`` traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.atomics import (
    atom_add_acq_rel_gpu_u32,
    ld_shared_f32,
    ld_shared_u32,
    st_shared_f32,
    st_shared_u32,
)
from b12x._lib.intrinsics.constants import _TRELLIS_MUL1
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    ld_global_v4_f32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.mma import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2, pack_f32x2_to_half2
from b12x._lib.intrinsics.trellis import (
    packed_dequant_mul1_stream_to_half2x4,
    packed_dequant_mul1_to_half2x4,
    trellis_align_stream_u32x2,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.trellis_ring import (
    trellis256_half_lane_geom_bits,
    trellis256_half_lane_geom_pair,
    trellis256_lane_geom_bits,
)
from b12x.moe._shared.trellis_codebooks import (
    MUL1,
    normalize_trellis_bits,
)

from .hadamard import _wht128_warp

_MAX_SMALL_M_ROWS = 8
_MAX_SPLIT_K = 12
_SM8X_MAX_SHARED_BYTES = 49_152
_SMALL_M_SUPPORTED_CCS = ((8, 0), (8, 6), (8, 9))
_SMALL_M_COUNTERS_CONSTANT = "ampere_ada.trellis_linear.small_m_counters"
_TRELLIS_PAYLOAD_DTYPES = (torch.int16, torch.uint16, torch.int32, torch.uint32)
_MUL1_SMALL_M_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
_MUL1_INTEGER_BITS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
_MUL1_WINDOW_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5)


def _normalize_mul1_bits(bits: object) -> int | float:
    """Validate and canonicalize an EXL3 MUL1 bitrate in ``(1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)``."""
    return normalize_trellis_bits(bits, allowed=_MUL1_SMALL_M_BITS)


def _mul1_half_bits(bits: int | float) -> int:
    """Return ``2 * bits`` as an exact integer for any supported MUL1 bitrate (``1 -> 2``, ``1.5 -> 3``)."""
    canonical = _normalize_mul1_bits(bits)
    return canonical * 2 if isinstance(canonical, int) else int(canonical * 2)


def _is_half_bit_mul1(bits: int | float) -> bool:
    """Return True when ``bits`` is a half-integer MUL1 bitrate (``1.5``, ``2.5``, or ``3.5``)."""
    return _mul1_half_bits(bits) % 2 == 1


def _is_supported_mul1_bits(bits: object) -> bool:
    """Return True when ``bits`` normalizes to a supported MUL1 small-M bitrate."""
    try:
        _normalize_mul1_bits(bits)
    except ValueError:
        return False
    return True


@cute.jit
def _trellis256_lane_geom_bits(
    lane: Int32,
    weight_offset: cutlass.Constexpr[int],
    weight_count: cutlass.Constexpr[int],
    bits: cutlass.Constexpr[int],
):
    """Ring geometry for integer MUL1 bitrates 1..6 (delegates K2..K6 to ``b12x``)."""
    canonical_bits = cutlass.const_expr(
        int(normalize_trellis_bits(bits, allowed=_MUL1_INTEGER_BITS))
    )
    if cutlass.const_expr(canonical_bits >= 2):
        ia, ib, s2, span = trellis256_lane_geom_bits(
            lane, weight_offset, weight_count, canonical_bits
        )
    else:
        ring_u32 = Int32(8)
        t_offset = Int32(8) * lane + Int32(weight_offset)
        b1 = t_offset + Int32(257)
        b0 = b1 - Int32(16)
        b2 = b1 + Int32(int(weight_count) - 1)
        i0 = b0 >> Int32(5)
        i2 = (b2 - Int32(1)) >> Int32(5)
        ia = i0 - ring_u32 * (i0 >= ring_u32).to(Int32)
        ib = i2 - ring_u32 * (i2 >= ring_u32).to(Int32)
        s2 = (i2 + Int32(1)) * Int32(32) - b2
        span = i2 - i0
    return ia, ib, s2, span


@dsl_user_op
def _packed_dequant_mul1_to_half2x4(
    win_a, win_b, bits: int | float = 3, *, loc=None, ip=None
):
    """Decode eight EXL3 MUL1 trellis windows to four fp16x2 fragments for bitrates 1..5 and 1.5/2.5/3.5.

    Delegates bitrates >= 1.5 to ``b12x._lib.intrinsics.trellis.packed_dequant_mul1_to_half2x4``
    and implements the identical ``0x83DCD12D`` ``dp4a`` + ``fma.rn.f16x2(0x1eee, 0xc931)``
    decode inline for 1-bit (``K=1``) windows.
    """
    try:
        canonical_bits = normalize_trellis_bits(bits, allowed=_MUL1_WINDOW_BITS)
    except ValueError as exc:
        raise ValueError(
            f"unsupported 32-bit window MUL1 bitrate {bits!r}; expected one of "
            f"{_MUL1_WINDOW_BITS} (6-bit requires packed_dequant_mul1_stream_to_half2x4)"
        ) from exc
    if canonical_bits != 1:
        return packed_dequant_mul1_to_half2x4(
            win_a, win_b, canonical_bits, loc=loc, ip=ip
        )
    asm = f"""
        {{
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, h, M, ones, acc, kinv, kbias;
            mov.b32 M, {_TRELLIS_MUL1:#010x};
            mov.b32 ones, 0x01010101;
            mov.b32 acc, 0x00006400;
            mov.b32 kinv, 0x1eee1eee;
            mov.b32 kbias, 0xc931c931;
            and.b32 w7, $4, 0xffff;
            shr.u32 w6, $4, 1;  and.b32 w6, w6, 0xffff;
            shr.u32 w5, $4, 2;  and.b32 w5, w5, 0xffff;
            shr.u32 w4, $4, 3;  and.b32 w4, w4, 0xffff;
            and.b32 w3, $5, 0xffff;
            shr.u32 w2, $5, 1;  and.b32 w2, w2, 0xffff;
            shr.u32 w1, $5, 2;  and.b32 w1, w1, 0xffff;
            shr.u32 w0, $5, 3;  and.b32 w0, w0, 0xffff;
            mul.lo.u32 w0, w0, M;  dp4a.u32.u32 w0, w0, ones, acc;
            mul.lo.u32 w1, w1, M;  dp4a.u32.u32 w1, w1, ones, acc;
            mul.lo.u32 w2, w2, M;  dp4a.u32.u32 w2, w2, ones, acc;
            mul.lo.u32 w3, w3, M;  dp4a.u32.u32 w3, w3, ones, acc;
            mul.lo.u32 w4, w4, M;  dp4a.u32.u32 w4, w4, ones, acc;
            mul.lo.u32 w5, w5, M;  dp4a.u32.u32 w5, w5, ones, acc;
            mul.lo.u32 w6, w6, M;  dp4a.u32.u32 w6, w6, ones, acc;
            mul.lo.u32 w7, w7, M;  dp4a.u32.u32 w7, w7, ones, acc;
            prmt.b32 h, w0, w1, 0x5410;  fma.rn.f16x2 $0, h, kinv, kbias;
            prmt.b32 h, w2, w3, 0x5410;  fma.rn.f16x2 $1, h, kinv, kbias;
            prmt.b32 h, w4, w5, 0x5410;  fma.rn.f16x2 $2, h, kinv, kbias;
            prmt.b32 h, w6, w7, 0x5410;  fma.rn.f16x2 $3, h, kinv, kbias;
        }}
        """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(win_a).ir_value(loc=loc, ip=ip),
            Uint32(win_b).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    o0 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    o1 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    o2 = llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)
    o3 = llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)
    return Uint32(o0), Uint32(o1), Uint32(o2), Uint32(o3)


@dataclass(frozen=True)
class SmallMGemvCompileResult:
    """Compiled fused small-M GEMV kernel paired with its launch-contract metadata."""

    compiled: object
    m_rows: int
    size_k: int
    size_n: int
    bits: int | float
    in_dtype_name: str
    out_dtype_name: str
    warps_k: int
    split_k: int

    @property
    def required_partials_elements(self) -> int:
        if self.split_k <= 1:
            return 128
        return (self.size_n // 128) * self.split_k * self.m_rows * 128

    @property
    def required_trellis_bytes(self) -> int:
        half_bits = _mul1_half_bits(self.bits)
        return (self.size_k // 16) * (self.size_n // 16) * (4 * half_bits) * 4


def is_small_m_gemv_eligible(query, device) -> bool:
    """Return True when ``query`` and ``device`` satisfy the fused Ampere/Ada small-M GEMV contract."""
    cc = getattr(device, "compute_capability", None)
    if not isinstance(cc, tuple) or len(cc) < 2 or cc[:2] not in _SMALL_M_SUPPORTED_CCS:
        return False
    max_rows = query.max_rows
    in_features = query.in_features
    out_features = query.out_features
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or isinstance(in_features, bool)
        or not isinstance(in_features, int)
        or isinstance(out_features, bool)
        or not isinstance(out_features, int)
    ):
        return False
    return (
        1 <= max_rows <= _MAX_SMALL_M_ROWS
        and in_features > 0
        and out_features > 0
        and query.codebook == MUL1
        and query.weight_layout == "native"
        and query.pair_kind is None
        and query.compute_dtype == "float16"
        and query.input_dtype in ("float16", "bfloat16")
        and query.output_dtype == query.input_dtype
        and query.transform_mode == "extension"
        and not (
            query.gemm_output_provided
            or query.input_f16_provided
            or query.rotated_f16_provided
            or query.rotated_compute_provided
            or query.gemm_output_f16_provided
            or query.output_f16_provided
        )
        and in_features % 128 == 0
        and out_features % 128 == 0
        and _is_supported_mul1_bits(query.bits)
    )


def select_small_m_config(
    *,
    m_rows: int,
    size_k: int,
    size_n: int,
    bits: int | float,
    sm_count: int,
) -> tuple[int, int]:
    """Select ``(warps_k, split_k)`` to saturate SM waves without load imbalance."""
    del bits
    n_blocks = int(size_n) // 128
    k128 = int(size_k) // 128
    sms = max(1, int(sm_count))

    if n_blocks >= 2 * sms:
        warps_k = 8 if (int(m_rows) <= 2 and k128 >= 8) else 4
        return warps_k, 1

    warps_k = 4
    target = max(1, (3 * sms + n_blocks - 1) // n_blocks)
    cap = min(k128, _MAX_SPLIT_K)
    if target >= cap:
        split_k = cap
    else:
        divisors = [d for d in range(1, cap + 1) if k128 % d == 0]
        if divisors:
            above = [d for d in divisors if d >= target and n_blocks * d <= 4 * sms]
            if above:
                split_k = above[0]
            else:
                below = [d for d in divisors if d <= target]
                split_k = below[-1] if below else divisors[0]
        else:
            split_k = min(target, cap)
    return warps_k, max(1, split_k)


def small_m_gemv_scratch_elements(
    *,
    m_rows: int,
    size_k: int,
    size_n: int,
    bits: int | float,
    sm_count: int,
) -> int:
    """Number of float32 elements required in ``partials`` for split-K accumulation."""
    _, split_k = select_small_m_config(
        m_rows=m_rows, size_k=size_k, size_n=size_n, bits=bits, sm_count=sm_count
    )
    if split_k <= 1:
        return 128
    return (int(size_n) // 128) * split_k * int(m_rows) * 128


def small_m_gemv_shared_memory_bytes(
    *,
    m_rows: int,
    size_k: int,
    size_n: int,
    bits: int | float,
    sm_count: int,
) -> int:
    """Return total CTA shared memory bytes required by ``TrellisMul1FusedSmallMKernel``."""
    warps_k, _ = select_small_m_config(
        m_rows=m_rows, size_k=size_k, size_n=size_n, bits=bits, sm_count=sm_count
    )
    half_bits = _mul1_half_bits(bits)
    block8_u32 = 8 * 4 * half_bits
    union_pool_u32 = max(warps_k * 2 * block8_u32, warps_k * int(m_rows) * 128)
    smem_x_u32 = 2 * int(m_rows) * 64
    smem_flag_u32 = 4
    return (union_pool_u32 + smem_x_u32 + smem_flag_u32) * 4


def small_m_counters_bucket(min_blocks: int) -> int:
    """Return the power-of-two counter buffer length covering ``min_blocks``."""
    needed = max(4096, int(min_blocks))
    return 1 << (needed - 1).bit_length()


def get_small_m_counters(device: torch.device, min_blocks: int) -> torch.Tensor:
    """Return a zero-initialized uint32 counter buffer via ``b12x._lib.device_constants``."""
    from b12x._lib.device_constants import get_device_constant

    bucket = small_m_counters_bucket(min_blocks)
    return get_device_constant(
        _SMALL_M_COUNTERS_CONSTANT,
        device,
        lambda dev, alloc: alloc((bucket,), dtype=torch.uint32, device=dev).zero_(),
        key=(bucket,),
    )


@cute.jit
def _funnel256(a: Uint32, b: Uint32, s2: Int32) -> Uint32:
    merged = (Int64(a) << Int64(32)) | Int64(b)
    return Uint32(merged >> Int64(s2))


class TrellisMul1FusedSmallMKernel:
    """Single-launch fused EXL3 MUL1 GEMV + inline H128 pre/post rotations for M <= 8."""

    def __init__(
        self,
        *,
        m_rows: int,
        size_k: int,
        size_n: int,
        bits: int | float,
        in_is_bf16: bool = True,
        out_is_bf16: bool = True,
        warps_k: int = 4,
        split_k: int = 1,
    ):
        if not (1 <= m_rows <= _MAX_SMALL_M_ROWS):
            raise ValueError(f"m_rows must be in 1..8, got {m_rows}")
        if size_k % 128 != 0 or size_n % 128 != 0:
            raise ValueError(
                f"K and N must be multiples of 128, got K={size_k}, N={size_n}"
            )
        if warps_k not in (2, 4, 8):
            raise ValueError(f"warps_k must be 2, 4, or 8, got {warps_k}")
        self.m_rows = int(m_rows)
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.bits = _normalize_mul1_bits(bits)
        self.half_bits = _mul1_half_bits(self.bits)
        self.is_half_bit = _is_half_bit_mul1(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.in_is_bf16 = bool(in_is_bf16)
        self.out_is_bf16 = bool(out_is_bf16)
        self.warps_k = int(warps_k)
        self.split_k = int(split_k)
        self.k128_chunks = self.size_k // 128
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.k16_per_chunk_per_warp = 8 // self.warps_k
        # Alias weight cp.async buffer and warp reduction buffer (disjoint lifetimes).
        self.w_pool_u32 = self.warps_k * 2 * self.block8_u32
        self.red_pool_u32 = self.warps_k * self.m_rows * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)
        self.shared_memory_bytes = (self.union_pool_u32 + 2 * self.m_rows * 64 + 4) * 4
        if self.shared_memory_bytes > _SM8X_MAX_SHARED_BYTES:
            raise ValueError(
                f"TrellisMul1FusedSmallMKernel shared memory {self.shared_memory_bytes} "
                f"exceeds {_SM8X_MAX_SHARED_BYTES} bytes"
            )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        suh_ptr: cute.Pointer,
        trellis_ptr: Int64,
        svh_ptr: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr, suh_ptr, trellis_ptr, svh_ptr, out_ptr, partials_ptr, counters_ptr
        ).launch(
            grid=(self.n_blocks, self.split_k, 1),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
    ):
        iters = (self.block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= self.block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(self.block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        suh_ptr: cute.Pointer,
        trellis_ptr: Int64,
        svh_ptr: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
    ):
        n_block, k_split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        smem = cutlass.memory.SmemAllocator()
        smem_union = smem.allocate_tensor(
            Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
        )
        smem_x = smem.allocate_tensor(
            Uint32, cute.make_layout((2, self.m_rows, 64)), byte_alignment=16
        )
        smem_flag = smem.allocate_tensor(
            Int32, cute.make_layout((4,)), byte_alignment=16
        )

        smem_union_base = shared_ptr_to_u32(smem_union.iterator)
        smem_x_base = shared_ptr_to_u32(smem_x.iterator)
        x_buf_stride_bytes = Int32(self.m_rows * 64 * 4)
        warp_w_stride_bytes = Int32(2 * self.block8_u32 * 4)
        stage_w_stride_bytes = Int32(self.block8_u32 * 4)
        my_w_base = smem_union_base + warp * warp_w_stride_bytes

        if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
            ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
            early_shift = s2 + Int32(2 * self.half_bits)
        elif cutlass.const_expr(self.is_half_bit):
            ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, self.half_bits)
            ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, self.half_bits)
        elif cutlass.const_expr(self.bits <= 4):
            ia, ib, s2, _ = _trellis256_lane_geom_bits(lane, 0, 8, int(self.bits))
        elif cutlass.const_expr(self.bits == 5):
            ib0, ib1, sb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
            ia0, ia1, sa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
        else:
            i0, i2, s2, delta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
            i1 = i0 + Int32(1)
            i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(Int32)

        acc = cute.make_rmem_tensor((8, 4), Float32)
        for jj in cutlass.range_constexpr(8):
            acc[jj, 0] = Float32(0.0)
            acc[jj, 1] = Float32(0.0)
            acc[jj, 2] = Float32(0.0)
            acc[jj, 3] = Float32(0.0)

        c_base = (Int32(self.k128_chunks) * Int32(k_split)) // Int32(self.split_k)
        c_end = (Int32(self.k128_chunks) * (Int32(k_split) + Int32(1))) // Int32(
            self.split_k
        )

        n_tile_base = Int32(n_block) * Int32(8)
        k_tile_stride_bytes = Int64(self.n_tiles) * Int64(self.tile_u32) * Int64(4)
        n_block_byte_off = Int64(n_tile_base) * Int64(self.tile_u32) * Int64(4)
        x_valid = gid < Int32(self.m_rows)

        if c_base < c_end:
            first_kt = c_base * Int32(8) + warp
            self._issue_cp_async_8tiles(
                my_w_base,
                trellis_ptr + Int64(first_kt) * k_tile_stride_bytes + n_block_byte_off,
                lane,
            )
            cute.arch.cp_async_commit_group()

        stage = Int32(0)
        x_buf = Int32(0)
        c = c_base
        while c < c_end:
            k_col = c * Int32(128) + lane * Int32(4)
            u0 = Float32(suh_ptr[Int64(k_col + Int32(0))])
            u1 = Float32(suh_ptr[Int64(k_col + Int32(1))])
            u2 = Float32(suh_ptr[Int64(k_col + Int32(2))])
            u3 = Float32(suh_ptr[Int64(k_col + Int32(3))])
            cur_x_base = smem_x_base + x_buf * x_buf_stride_bytes
            m = warp
            while m < Int32(self.m_rows):
                x_idx = Int64(m) * Int64(self.size_k) + Int64(k_col)
                v0 = Float32(x_ptr[x_idx + Int64(0)]) * u0
                v1 = Float32(x_ptr[x_idx + Int64(1)]) * u1
                v2 = Float32(x_ptr[x_idx + Int64(2)]) * u2
                v3 = Float32(x_ptr[x_idx + Int64(3)]) * u3
                h0, h1, h2, h3 = _wht128_warp(v0, v1, v2, v3, lane)
                sx = cur_x_base + (m * Int32(64) + lane * Int32(2)) * Int32(4)
                st_shared_u32(sx, pack_f32x2_to_half2(h0, h1))
                st_shared_u32(sx + Int32(4), pack_f32x2_to_half2(h2, h3))
                m = m + Int32(self.warps_k)
            cute.arch.sync_threads()

            for sub in cutlass.range_constexpr(self.k16_per_chunk_per_warp):
                k_sub = Int32(sub * self.warps_k) + warp
                kt_cur = c * Int32(8) + k_sub
                next_stage = stage ^ Int32(1)

                if cutlass.const_expr(sub + 1 < self.k16_per_chunk_per_warp):
                    kt_next = kt_cur + Int32(self.warps_k)
                    self._issue_cp_async_8tiles(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        trellis_ptr
                        + Int64(kt_next) * k_tile_stride_bytes
                        + n_block_byte_off,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    if c + Int32(1) < c_end:
                        kt_next = (c + Int32(1)) * Int32(8) + warp
                        self._issue_cp_async_8tiles(
                            my_w_base + next_stage * stage_w_stride_bytes,
                            trellis_ptr
                            + Int64(kt_next) * k_tile_stride_bytes
                            + n_block_byte_off,
                            lane,
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    x_s_off = (gid * Int32(64) + k_sub * Int32(8) + t4) * Int32(4)
                    a0 = ld_shared_u32(cur_x_base + x_s_off)
                    a1 = ld_shared_u32(cur_x_base + x_s_off + Int32(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.tile_u32 * 4)
                    if cutlass.const_expr(
                        self.is_half_bit and self.half_bits in (3, 5)
                    ):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, early_shift)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits <= 4):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits == 5):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                            wa, wb, 6
                        )

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0],
                        acc[jj, 1],
                        acc[jj, 2],
                        acc[jj, 3],
                        o0,
                        o2,
                        o1,
                        o3,
                        a0,
                        a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage

            x_buf = x_buf ^ Int32(1)
            c = c + Int32(1)

        # Ensure all warps finish reading weights before reusing smem_union for reduction.
        cute.arch.sync_threads()

        m0 = t4 * Int32(2)
        m1 = m0 + Int32(1)
        red_warp_stride = Int32(self.m_rows * 128 * 4)
        red_my_base = smem_union_base + warp * red_warp_stride
        if m0 < Int32(self.m_rows):
            row_base = red_my_base + m0 * Int32(128 * 4)
            for jj in cutlass.range_constexpr(8):
                st_shared_f32(row_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0])
                st_shared_f32(
                    row_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2]
                )
        if m1 < Int32(self.m_rows):
            row_base = red_my_base + m1 * Int32(128 * 4)
            for jj in cutlass.range_constexpr(8):
                st_shared_f32(row_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 1])
                st_shared_f32(
                    row_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 3]
                )

        cute.arch.sync_threads()

        col_base = Int32(n_block) * Int32(128) + lane * Int32(4)

        if cutlass.const_expr(self.split_k == 1):
            s0 = Float32(svh_ptr[Int64(col_base + Int32(0))])
            s1 = Float32(svh_ptr[Int64(col_base + Int32(1))])
            s2_v = Float32(svh_ptr[Int64(col_base + Int32(2))])
            s3 = Float32(svh_ptr[Int64(col_base + Int32(3))])

            m = warp
            while m < Int32(self.m_rows):
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                c0 = lane * Int32(4)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = (
                        smem_union_base
                        + Int32(w) * red_warp_stride
                        + (m * Int32(128) + c0) * Int32(4)
                    )
                    v0 = v0 + ld_shared_f32(rbase + Int32(0))
                    v1 = v1 + ld_shared_f32(rbase + Int32(4))
                    v2 = v2 + ld_shared_f32(rbase + Int32(8))
                    v3 = v3 + ld_shared_f32(rbase + Int32(12))
                b_0, b_1, b_2, b_3 = _wht128_warp(v0, v1, v2, v3, lane)
                b_0 = b_0 * s0
                b_1 = b_1 * s1
                b_2 = b_2 * s2_v
                b_3 = b_3 * s3
                out_addr = out_ptr + (
                    Int64(m) * Int64(self.size_n) + Int64(col_base)
                ) * Int64(2)
                if cutlass.const_expr(self.out_is_bf16):
                    st_global_v2_u32(
                        out_addr,
                        pack_f32x2_to_bfloat2(b_0, b_1),
                        pack_f32x2_to_bfloat2(b_2, b_3),
                    )
                else:
                    st_global_v2_u32(
                        out_addr,
                        pack_f32x2_to_half2(b_0, b_1),
                        pack_f32x2_to_half2(b_2, b_3),
                    )
                m = m + Int32(self.warps_k)
        else:
            part_base_block = partials_ptr + Int64(n_block) * Int64(
                self.split_k * self.m_rows * 128
            ) * Int64(4)
            part_my = part_base_block + Int64(k_split) * Int64(
                self.m_rows * 128
            ) * Int64(4)
            m = warp
            while m < Int32(self.m_rows):
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                c0 = lane * Int32(4)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = (
                        smem_union_base
                        + Int32(w) * red_warp_stride
                        + (m * Int32(128) + c0) * Int32(4)
                    )
                    v0 = v0 + ld_shared_f32(rbase + Int32(0))
                    v1 = v1 + ld_shared_f32(rbase + Int32(4))
                    v2 = v2 + ld_shared_f32(rbase + Int32(8))
                    v3 = v3 + ld_shared_f32(rbase + Int32(12))
                st_global_v4_f32(
                    part_my + (Int64(m) * Int64(128) + Int64(c0)) * Int64(4),
                    v0,
                    v1,
                    v2,
                    v3,
                )
                m = m + Int32(self.warps_k)

            cute.arch.sync_threads()
            if tid == Int32(0):
                cnt_addr = counters_ptr + Int64(n_block) * Int64(4)
                old = atom_add_acq_rel_gpu_u32(cnt_addr, Uint32(1))
                is_last = Int32(1) if old == Uint32(self.split_k - 1) else Int32(0)
                if is_last == Int32(1):
                    st_global_u32(cnt_addr, Uint32(0))
                smem_flag[0] = is_last
            cute.arch.sync_threads()

            if smem_flag[0] == Int32(1):
                s0 = Float32(svh_ptr[Int64(col_base + Int32(0))])
                s1 = Float32(svh_ptr[Int64(col_base + Int32(1))])
                s2_v = Float32(svh_ptr[Int64(col_base + Int32(2))])
                s3 = Float32(svh_ptr[Int64(col_base + Int32(3))])

                m = warp
                while m < Int32(self.m_rows):
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    c0 = lane * Int32(4)
                    for ks in cutlass.range_constexpr(self.split_k):
                        paddr = part_base_block + (
                            Int64(ks) * Int64(self.m_rows * 128)
                            + Int64(m) * Int64(128)
                            + Int64(c0)
                        ) * Int64(4)
                        q0, q1, q2, q3 = ld_global_v4_f32(paddr)
                        v0 = v0 + q0
                        v1 = v1 + q1
                        v2 = v2 + q2
                        v3 = v3 + q3
                    b_0, b_1, b_2, b_3 = _wht128_warp(v0, v1, v2, v3, lane)
                    b_0 = b_0 * s0
                    b_1 = b_1 * s1
                    b_2 = b_2 * s2_v
                    b_3 = b_3 * s3
                    out_addr = out_ptr + (
                        Int64(m) * Int64(self.size_n) + Int64(col_base)
                    ) * Int64(2)
                    if cutlass.const_expr(self.out_is_bf16):
                        st_global_v2_u32(
                            out_addr,
                            pack_f32x2_to_bfloat2(b_0, b_1),
                            pack_f32x2_to_bfloat2(b_2, b_3),
                        )
                    else:
                        st_global_v2_u32(
                            out_addr,
                            pack_f32x2_to_half2(b_0, b_1),
                            pack_f32x2_to_half2(b_2, b_3),
                        )
                    m = m + Int32(self.warps_k)


@program_cache(scope="preparation")
def compile_small_m_gemv(
    m_rows: int,
    size_k: int,
    size_n: int,
    bits: int | float,
    in_dtype_name: str,
    out_dtype_name: str,
    sm_count: int,
    device_ordinal: int,
):
    """Compile and cache one fused small-M EXL3 MUL1 GEMV specialization."""
    canonical_bits = _normalize_mul1_bits(bits)
    warps_k, split_k = select_small_m_config(
        m_rows=m_rows,
        size_k=size_k,
        size_n=size_n,
        bits=canonical_bits,
        sm_count=sm_count,
    )
    in_is_bf16 = in_dtype_name == "bfloat16"
    out_is_bf16 = out_dtype_name == "bfloat16"
    in_dt = BFloat16 if in_is_bf16 else Float16
    entry = TrellisMul1FusedSmallMKernel(
        m_rows=m_rows,
        size_k=size_k,
        size_n=size_n,
        bits=canonical_bits,
        in_is_bf16=in_is_bf16,
        out_is_bf16=out_is_bf16,
        warps_k=warps_k,
        split_k=split_k,
    )
    cache_key = (
        m_rows,
        size_k,
        size_n,
        canonical_bits,
        in_dtype_name,
        out_dtype_name,
        warps_k,
        split_k,
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    p_x = make_ptr(in_dt, 16, cute.AddressSpace.gmem, assumed_align=8)
    p_suh = make_ptr(Float16, 16, cute.AddressSpace.gmem, assumed_align=8)
    p_svh = make_ptr(Float16, 16, cute.AddressSpace.gmem, assumed_align=8)
    with torch.cuda.device(device_ordinal):
        compiled = compile_cute(
            entry,
            p_x,
            p_suh,
            Int64(16),
            p_svh,
            Int64(16),
            Int64(16),
            Int64(16),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_small_m_gemv",
                1,
                (
                    m_rows,
                    size_k,
                    size_n,
                    canonical_bits,
                    in_dtype_name,
                    out_dtype_name,
                    warps_k,
                    split_k,
                ),
            ),
        )
    result = SmallMGemvCompileResult(
        compiled=compiled,
        m_rows=int(m_rows),
        size_k=int(size_k),
        size_n=int(size_n),
        bits=canonical_bits,
        in_dtype_name=in_dtype_name,
        out_dtype_name=out_dtype_name,
        warps_k=warps_k,
        split_k=split_k,
    )
    return attach_programs(result, compiled)


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise TypeError(f"unsupported small_m_gemv dtype name {name!r}")


def run_small_m_gemv(
    x: torch.Tensor,
    weight,
    *,
    compiled: SmallMGemvCompileResult,
    partials: torch.Tensor,
    counters: torch.Tensor,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one prepared fused small-M EXL3 MUL1 GEMV."""
    from b12x.moe._shared.kernels.w4a16.kernel.execution import _trellis_dense_buffer

    if not isinstance(compiled, SmallMGemvCompileResult):
        raise TypeError(
            "run_small_m_gemv requires compiled to be SmallMGemvCompileResult, "
            f"got {type(compiled).__name__}"
        )
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim != 2 or not (1 <= int(x.shape[0]) <= _MAX_SMALL_M_ROWS):
        raise ValueError(
            f"x must be a rank-2 tensor with 1..{_MAX_SMALL_M_ROWS} rows, got {tuple(x.shape)}"
        )
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x must be fp16 or bf16, got {x.dtype}")
    expected_in_dtype = _dtype_from_name(compiled.in_dtype_name)
    expected_out_dtype = _dtype_from_name(compiled.out_dtype_name)
    if x.dtype != expected_in_dtype:
        raise TypeError(
            f"x dtype {x.dtype} does not match compiled small_m_gemv input dtype {expected_in_dtype}"
        )
    if not x.is_contiguous() or int(x.data_ptr()) % 8 != 0:
        raise ValueError("x must be a contiguous, 8-byte-aligned CUDA tensor")
    m, size_k = (int(v) for v in x.shape)
    size_n = int(weight.out_features)
    if size_k != int(weight.in_features):
        raise ValueError(
            f"x has K={size_k}, prepared dense weight expects {weight.in_features}"
        )
    if m != compiled.m_rows or size_k != compiled.size_k or size_n != compiled.size_n:
        raise ValueError(
            f"small_m_gemv launch shape (M={m}, K={size_k}, N={size_n}) does not match "
            f"compiled specialization (M={compiled.m_rows}, K={compiled.size_k}, N={compiled.size_n})"
        )
    if (
        not isinstance(weight.trellis, torch.Tensor)
        or weight.trellis.device != x.device
    ):
        raise ValueError("x and prepared dense weight must be on the same CUDA device")
    if weight.trellis.dtype not in _TRELLIS_PAYLOAD_DTYPES:
        raise TypeError(
            f"prepared dense trellis payload must be int16/uint16/int32/uint32, got {weight.trellis.dtype}"
        )
    if not weight.trellis.is_contiguous() or int(weight.trellis.data_ptr()) % 16 != 0:
        raise ValueError(
            "prepared dense trellis payload must be contiguous and 16-byte aligned"
        )
    trellis_nbytes = int(weight.trellis.numel()) * int(weight.trellis.element_size())
    if trellis_nbytes != compiled.required_trellis_bytes:
        raise ValueError(
            f"prepared dense trellis payload has {trellis_nbytes} bytes, "
            f"expected {compiled.required_trellis_bytes} bytes for K={size_k}, N={size_n}, bits={compiled.bits}"
        )
    for name, scale, expected_len in (
        ("suh", weight.suh, size_k),
        ("svh", weight.svh, size_n),
    ):
        if (
            not isinstance(scale, torch.Tensor)
            or scale.device != x.device
            or not scale.is_contiguous()
            or int(scale.data_ptr()) % 8 != 0
        ):
            raise ValueError(
                f"prepared dense {name} must be contiguous and 8-byte aligned on {x.device}"
            )
        if scale.dtype != torch.float16:
            raise TypeError(f"prepared dense {name} must be float16, got {scale.dtype}")
        if tuple(scale.shape) != (expected_len,):
            raise ValueError(
                f"prepared dense {name} must have shape {(expected_len,)}, got {tuple(scale.shape)}"
            )
    required_partials = compiled.required_partials_elements
    if (
        not isinstance(partials, torch.Tensor)
        or not partials.is_cuda
        or partials.device != x.device
        or partials.dtype != torch.float32
        or not partials.is_contiguous()
        or int(partials.data_ptr()) % 16 != 0
        or partials.numel() < required_partials
    ):
        raise ValueError(
            f"partials must be a contiguous, 16-byte-aligned float32 tensor with "
            f">= {required_partials} elements on {x.device}"
        )
    n_blocks = size_n // 128
    if (
        not isinstance(counters, torch.Tensor)
        or not counters.is_cuda
        or counters.device != x.device
        or counters.dtype != torch.uint32
        or not counters.is_contiguous()
        or int(counters.data_ptr()) % 4 != 0
        or counters.numel() < n_blocks
    ):
        raise ValueError(
            f"counters must be a contiguous, 4-byte-aligned uint32 tensor with >= {n_blocks} "
            f"elements on {x.device}"
        )

    with torch.cuda.device(x.device):
        output = _trellis_dense_buffer(
            "output",
            output,
            shape=(m, size_n),
            dtype=expected_out_dtype,
            device=x.device,
        )
        in_dt = BFloat16 if x.dtype == torch.bfloat16 else Float16
        p_x = make_ptr(in_dt, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=8)
        p_suh = make_ptr(
            Float16, weight.suh.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
        )
        p_svh = make_ptr(
            Float16, weight.svh.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
        )
        run_compiled(
            compiled.compiled,
            (
                p_x,
                p_suh,
                Int64(weight.trellis.data_ptr()),
                p_svh,
                Int64(output.data_ptr()),
                Int64(partials.data_ptr()),
                Int64(counters.data_ptr()),
                current_cuda_stream(),
            ),
        )
        return output


__all__ = [
    "_MAX_SMALL_M_ROWS",
    "_MUL1_SMALL_M_BITS",
    "_SMALL_M_SUPPORTED_CCS",
    "_SM8X_MAX_SHARED_BYTES",
    "_TRELLIS_PAYLOAD_DTYPES",
    "_funnel256",
    "_is_half_bit_mul1",
    "_mul1_half_bits",
    "_normalize_mul1_bits",
    "_packed_dequant_mul1_to_half2x4",
    "_trellis256_lane_geom_bits",
    "SmallMGemvCompileResult",
    "TrellisMul1FusedSmallMKernel",
    "compile_small_m_gemv",
    "get_small_m_counters",
    "is_small_m_gemv_eligible",
    "run_small_m_gemv",
    "select_small_m_config",
    "small_m_counters_bucket",
    "small_m_gemv_scratch_elements",
    "small_m_gemv_shared_memory_bytes",
]
