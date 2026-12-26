# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 CuTe-DSL chunked WY Gated DeltaProduct (GDP) prefill.

Three compiled kernels execute sequentially on the caller's stream per invocation:

- ``_PrologueKernel`` (1 CTA): builds banded 16-token chunk tile tables and
  window boundaries from device ``cu_seqlens`` and ``num_seqs`` with zero host sync.
- ``_PrepareKernel`` (grid ``(heads, window_tiles)``): L2-normalizes 16-token Q
  and ``16 * H``-substep K tiles, computes strictly FP32 per-token decays and
  post-sigmoid beta, computes block-16 ``K @ K^T`` and ``Q @ K^T`` on BF16
  Tensor Cores, and computes the exact FP32 block-16 triangular inverse
  ``A = (I + L)^{-1}``.
- ``_RecurrenceKernel`` (grid ``(heads * (64 // v_split), recurrence_rows)``):
  walks each sequence's tiles with the FP32 master state ``S [64, 128]`` and
  its BF16 shadow resident in registers, streaming prepared tiles through a
  multi-stage ``cp.async`` and SM80 ``mbarrier`` shared-memory pipeline.

All synchronization and data movement use SM80-compatible PTX only
(``cp.async.cg``, ``mbarrier.init.shared.b64``, ``mbarrier.arrive.shared.b64``,
``mbarrier.test_wait.parity.shared.b64``, ``ldmatrix``, ``mma.sync`` bf16, and
scalar shared BF16 transpose stores).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import ld_shared_f32, ld_shared_v4_f32
from b12x._lib.intrinsics.memory import (
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    Plan,
    TuningContract,
)
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence.gdp_prefill._impl import (
    Binding,
    Caps,
    _Layout,
    _bind,
    _check_run_scalars,
    _materialize_layout,
)
from b12x.sequence.gdp_prefill._preparation import (
    _caps_from_query,
    _query_from_caps,
    invocation_from_tensors,
)
from b12x.sequence.gdp_prefill._tuning import (
    BACKEND,
    CHUNK_TOKENS,
    KEY_HEAD_DIM,
    MAX_HOUSEHOLDER,
    SM120_WINDOW_BYTES_BUDGET,
    SM12X_SHARED_MEMORY_LIMIT,
    STAGE_CHOICES,
    VALUE_HEAD_DIM,
    V_SPLIT_CHOICES,
    GdpPrefillConfig,
    GdpPrefillQuery,
    RecordLayout,
    _encode_query,
    _KEY_FIELDS,
    _validate_config,
    _validate_query,
    default_window_tiles,
    recurrence_shared_bytes,
    tiles_capacity,
    validate_shared_memory,
)

COMPONENT_ID = "sequence.gdp_prefill_sm8x"

_PROLOGUE_THREADS = 256
_PREPARE_THREADS = 128

# L2-aware prepared-tile window byte budgets for Ampere and Ada GPUs.
# RTX 3090 (SM86) has a 6 MiB L2 cache; keeping the prepared window in 3-4 MiB
# preserves L2 residency alongside streaming Q/K/V/output and FP32 state.
SM86_WINDOW_BYTES_MIN = 3 << 20
SM86_WINDOW_BYTES_MAX = 4 << 20
SM80_WINDOW_BYTES_BUDGET = 24 << 20
SM89_WINDOW_BYTES_BUDGET = 32 << 20

_PROLOGUE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_PREPARE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_RECURRENCE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_PROLOGUE_CACHE)
register_program_cache(_PREPARE_CACHE)
register_program_cache(_RECURRENCE_CACHE)


def _resolve_l2_cache_bytes(
    device: DeviceIdentity | torch.device | int | None,
    l2_cache_size: int | None = None,
) -> int | None:
    """Resolve L2 cache size in bytes from explicit override, descriptor, or CUDA properties."""
    if l2_cache_size is not None:
        return int(l2_cache_size) if int(l2_cache_size) > 0 else None
    if device is None:
        return None
    for attr in ("l2_cache_size", "L2_cache_size"):
        val = getattr(device, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    ordinal: int | None = None
    if isinstance(device, int) and not isinstance(device, bool):
        ordinal = int(device)
    elif isinstance(device, torch.device) and device.type == "cuda":
        ordinal = 0 if device.index is None else int(device.index)
    elif hasattr(device, "ordinal"):
        ord_val = getattr(device, "ordinal")
        if isinstance(ord_val, int) and not isinstance(ord_val, bool):
            ordinal = int(ord_val)
    if ordinal is not None and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(ordinal)
            l2 = int(getattr(props, "L2_cache_size", 0) or 0)
            if l2 > 0:
                return l2
        except RuntimeError:
            return None
    return None


def l2_window_bytes_budget(
    device: DeviceIdentity | torch.device | int | None,
    *,
    l2_cache_size: int | None = None,
) -> int:
    """Select an L2-aware prepared-tile window byte budget for SM80/SM86/SM89.

    On SM86 (for example RTX 3090 with 6 MiB L2) or any GPU with ``<= 8 MiB``
    L2 cache, clamps the prepared window to 3-4 MiB (two-thirds of L2) so
    prepared tile records stay resident instead of thrashing DRAM. Larger L2
    caches on SM80 (40 MiB) and SM89 (48-96 MiB) scale to two-thirds of L2 up
    to ``SM120_WINDOW_BYTES_BUDGET``.
    """
    cap = getattr(device, "compute_capability", None)
    if cap is None and isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
        try:
            cap = torch.cuda.get_device_capability(device)
        except RuntimeError:
            cap = None
    l2_bytes = _resolve_l2_cache_bytes(device, l2_cache_size)
    if cap == (8, 6) or (l2_bytes is not None and l2_bytes <= (8 << 20)):
        if l2_bytes is not None:
            return max(SM86_WINDOW_BYTES_MIN, min(SM86_WINDOW_BYTES_MAX, (l2_bytes * 2) // 3))
        return SM86_WINDOW_BYTES_MAX
    if l2_bytes is not None:
        return max(
            SM86_WINDOW_BYTES_MAX,
            min(SM120_WINDOW_BYTES_BUDGET, (l2_bytes * 2) // 3),
        )
    if cap == (8, 0):
        return SM80_WINDOW_BYTES_BUDGET
    if cap == (8, 9):
        return SM89_WINDOW_BYTES_BUDGET
    return SM86_WINDOW_BYTES_MAX


def _default_config_sm8x(
    query: GdpPrefillQuery,
    device: DeviceIdentity | None,
) -> GdpPrefillConfig:
    """Default SM80/SM86/SM89 GDP prefill configuration with L2 windowing and SM86 v_split=16."""
    budget = l2_window_bytes_budget(device)
    window_tiles = default_window_tiles(
        query.heads,
        query.num_householder,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=budget,
    )
    sm_count = getattr(device, "sm_count", 0) or 0
    cap = getattr(device, "compute_capability", None)
    # V = 64: enable v_split=16 (4 CTAs per head) on SM86 when the grid fits
    # within 2 * sm_count (two waves, doubling low-batch occupancy while
    # keeping recurrence SMEM compact), and within sm_count on SM80/SM89.
    split16_ctas = query.max_seqs * query.heads * (VALUE_HEAD_DIM // 16)
    if cap == (8, 6):
        v_split = 16 if (sm_count > 0 and split16_ctas <= 2 * sm_count) else 32
    else:
        v_split = 16 if (sm_count > 0 and split16_ctas <= sm_count) else 32
    return GdpPrefillConfig(
        backend=BACKEND,
        v_split=v_split,
        stages=2,
        window_tiles=window_tiles,
    )


def _window_tiles_candidates_sm8x(
    query: GdpPrefillQuery,
    device: DeviceIdentity | None,
) -> tuple[int, ...]:
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    default = _default_config_sm8x(query, device)
    candidates = {
        capacity,
        -(-capacity // 2),
        -(-capacity // 4),
        default.window_tiles,
        default_window_tiles(
            query.heads,
            query.num_householder,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM86_WINDOW_BYTES_MIN,
        ),
        default_window_tiles(
            query.heads,
            query.num_householder,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM86_WINDOW_BYTES_MAX,
        ),
    }
    legal = tuple(
        sorted(
            window
            for window in candidates
            if 1 <= window <= capacity
            and recurrence_shared_bytes(
                query.num_householder,
                min(V_SPLIT_CHOICES),
                2,
                window,
            )
            <= SM12X_SHARED_MEMORY_LIMIT
        )
    )
    return legal or (default.window_tiles,)


def _tuning_parameters_sm8x(query: GdpPrefillQuery, device: DeviceIdentity | None):
    return {
        "backend": (BACKEND,),
        "v_split": V_SPLIT_CHOICES,
        "stages": (2, 3),
        "window_tiles": _window_tiles_candidates_sm8x(query, device),
    }


TUNING = TuningContract(
    component_id=COMPONENT_ID,
    query_schema_version=22,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"backend", "v_split", "stages", "window_tiles"}),
    encode_query=_encode_query,
    encode_config=GdpPrefillConfig.to_dict,
    decode_config=GdpPrefillConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config_sm8x,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="v_split", values=V_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="stages", values=STAGE_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="window_tiles", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=1,
    parameters=_tuning_parameters_sm8x,
)


# ---------------------------------------------------------------------------
# SM80/SM86/SM89 PTX helpers
# ---------------------------------------------------------------------------


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


def _swiz16(row: Int32, col: Int32) -> Int32:
    """Bank-conflict-free bijection for 16x16 FP32 shared tiles."""
    mask = ((row >> Int32(1)) & Int32(1)) | (((row >> Int32(2)) & Int32(1)) << Int32(3))
    return row * Int32(16) + (col ^ mask)


@dsl_user_op
def _cp_async_16_zfill(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    """16-byte ``cp.async.cg`` that zero-fills bytes past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_mbarrier_arrive_noinc(mbar_addr: Int32, *, loc=None, ip=None):
    """Arrive on ``mbar`` once prior ``cp.async`` transfers of this thread complete."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    """Commit and wait for all prior ``cp.async`` transfers of this thread."""
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group; cp.async.wait_all;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_init_sm80(mbar_addr: Int32, count: Int32, *, loc=None, ip=None):
    """SM80+ ``mbarrier.init.shared.b64``."""
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_arrive_sm80(mbar_addr: Int32, *, loc=None, ip=None):
    """SM80+ ``mbarrier.arrive.shared.b64``."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 state; mbarrier.arrive.shared.b64 state, [$0]; }",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_test_wait_sm80(
    mbar_addr: Int32, phase: Int32, *, loc=None, ip=None
) -> Int32:
    """SM80+ ``mbarrier.test_wait.parity.shared.b64`` returning 1 when complete, 0 otherwise."""
    res = llvm.inline_asm(
        T.i32(),
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [$1], $2; selp.s32 $0, 1, 0, p; }",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_shared_v2_f32(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from shared memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack packed bf16x2 into (low, high) FP32 values."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_bf16(smem_addr: Int32, value: BFloat16, *, loc=None, ip=None):
    """Store one BF16 to shared memory at a 32-bit byte address."""
    bits = llvm.bitcast(
        T.i16(), BFloat16(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), bits],
        "st.shared.b16 [$0], $1;",
        "r,h",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_f32(
    gmem_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from global memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pointer_address(ptr: cute.Pointer, offset, *, loc=None, ip=None) -> Int64:
    """Return global byte address of ``ptr[offset]`` as Int64."""
    element = ptr + offset
    return Int64(llvm.ptrtoint(T.i64(), element.llvm_ptr, loc=loc, ip=ip))


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    if dtype == torch.int8:
        return cutlass.Int8
    raise TypeError(f"unsupported GDP prefill dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _tri_block_id(bi: int, bj: int) -> int:
    return bi * (bi + 1) // 2 + bj


# ---------------------------------------------------------------------------
# CuTe DSL kernels (SM80/SM86/SM89 only)
# ---------------------------------------------------------------------------


class _PrologueKernel:
    """Build banded 16-token tile tables and window start metadata in one CTA."""

    def __init__(
        self,
        *,
        max_seqs: int,
        tiles_capacity: int,
        window_tiles: int,
        max_windows: int,
    ) -> None:
        self.max_seqs = int(max_seqs)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.max_windows = int(max_windows)
        self.band_entries = self.tiles_capacity + 2
        self.band_block = (
            self.band_entries + _PROLOGUE_THREADS - 1
        ) // _PROLOGUE_THREADS

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cu_seqlens,
            num_seqs,
            band_base,
            sorted_seq,
            rank_of,
            pos_seq,
            pos_local,
            window_table,
            seq_capacity,
        ).launch(
            grid=(1, 1, 1),
            block=(_PROLOGUE_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _exclusive_scan(
        self, values: cute.Tensor, block_sums: cute.Tensor, thread: Int32, length: Int32
    ) -> Int32:
        running = Int32(0)
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                current = values[index]
                values[index] = running
                running += current
        block_sums[thread] = running
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(8):
            distance = Int32(1 << step)
            addend = Int32(0)
            if thread >= distance:
                addend = block_sums[thread - distance]
            cute.arch.sync_threads()
            block_sums[thread] = block_sums[thread] + addend
            cute.arch.sync_threads()
        offset = block_sums[thread] - running
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                values[index] = values[index] + offset
        total = block_sums[Int32(_PROLOGUE_THREADS - 1)]
        cute.arch.sync_threads()
        return total

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        allocator = cutlass.memory.SmemAllocator()
        counts = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_seqs,), stride=(1,)),
            byte_alignment=16,
        )
        hist = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        more = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        bands = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        cursor = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        block_sums = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((_PROLOGUE_THREADS + 1,), stride=(1,)),
            byte_alignment=16,
        )
        entry = thread
        while entry < Int32(self.band_entries):
            hist[entry] = Int32(0)
            cursor[entry] = Int32(0)
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        live_seqs = num_seqs[Int32(0)].to(Int32)
        bounded_seqs = cutlass.max(Int32(0), cutlass.min(live_seqs, seq_capacity))

        seq = thread
        while seq < Int32(self.max_seqs):
            count = Int32(0)
            if seq < bounded_seqs:
                start = cu_seqlens[seq].to(Int32)
                end = cu_seqlens[seq + Int32(1)].to(Int32)
                length = cutlass.max(Int32(0), end - start)
                count = cutlass.min(
                    (length + Int32(CHUNK_TOKENS - 1)) // Int32(CHUNK_TOKENS),
                    Int32(self.tiles_capacity),
                )
                cute.arch.atomic_add(hist.iterator + count, Int32(1))
            counts[seq] = count
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        self._exclusive_scan(hist, block_sums, thread, Int32(self.tiles_capacity + 1))
        entry = thread
        while entry < Int32(self.band_entries):
            value = Int32(0)
            if entry < Int32(self.tiles_capacity):
                value = bounded_seqs - hist[entry + Int32(1)]
            more[entry] = value
            bands[entry] = value
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()
        total_tiles = self._exclusive_scan(
            bands, block_sums, thread, Int32(self.band_entries)
        )
        entry = thread
        while entry < Int32(self.band_entries):
            band_base[entry] = bands[entry]
            entry += Int32(_PROLOGUE_THREADS)

        seq = thread
        while seq < bounded_seqs:
            count = counts[seq]
            rank = more[count] + cute.arch.atomic_add(cursor.iterator + count, Int32(1))
            rank_of[seq] = rank
            sorted_seq[rank] = seq
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        window = thread
        while window < Int32(self.max_windows):
            window_begin = window * Int32(self.window_tiles)
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= window_begin:
                    low = mid
                else:
                    high = mid
            window_table[window * Int32(2)] = low
            window_table[window * Int32(2) + Int32(1)] = window_begin - bands[low]
            window += Int32(_PROLOGUE_THREADS)

        bounded_tiles = cutlass.min(total_tiles, Int32(self.tiles_capacity))
        tile = thread
        while tile < bounded_tiles:
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= tile:
                    low = mid
                else:
                    high = mid
            pos_seq[tile] = sorted_seq[tile - bands[low]]
            pos_local[tile] = low
            tile += Int32(_PROLOGUE_THREADS)
        tile = bounded_tiles + thread
        while tile < Int32(self.tiles_capacity):
            pos_seq[tile] = Int32(-1)
            tile += Int32(_PROLOGUE_THREADS)


class _PrepareKernel:
    """Per ``(tile, head)``: L2-norm Q/K, FP32 gates, tensor-core L/Mqk, FP32 WY inverse."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        qk_l2norm: bool,
        fused_gate: bool,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.rec = RecordLayout.for_householder(self.num_householder)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        if not 1 <= self.window_tiles <= 65535:
            raise ValueError(
                f"GDP prefill prepare grid.y requires 1 <= window_tiles <= 65535, got {self.window_tiles}"
            )
        self.qk_l2norm = bool(qk_l2norm)
        self.fused_gate = bool(fused_gate)
        tasks: list[tuple[bool, int, int]] = []
        for bi in range(self.num_householder):
            for bj in range(bi + 1):
                tasks.append((False, bi, bj))
        for bj in range(self.num_householder):
            tasks.append((True, 0, bj))
        self.mma_tasks = tuple(tasks)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            a,
            b,
            A_log,
            dt_bias,
            cu_seqlens,
            pos_seq,
            pos_local,
            ws_bf16,
            ws_f32,
            q_tok_stride,
            k_tok_stride,
            a_tok_stride,
            b_tok_stride,
            scale,
            eps,
            has_lower_bound,
            decay_lower_bound,
            window,
        ).launch(
            grid=(self.heads, self.window_tiles, 1),
            block=(_PREPARE_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
    ):
        head, local_tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        head = Int32(head)
        local_tile = Int32(local_tile)
        tid = Int32(tid)
        tile = window * Int32(self.window_tiles) + local_tile
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        seq = Int32(-1)
        local = Int32(0)
        if tile < Int32(self.tiles_capacity):
            seq = pos_seq[tile].to(Int32)
            local = pos_local[tile].to(Int32)
        if seq >= Int32(0):
            H = self.num_householder
            M = CHUNK_TOKENS * H
            tri_blocks = self.rec.tri_blocks
            tile_elems = CHUNK_TOKENS * KEY_HEAD_DIM

            allocator = cutlass.memory.SmemAllocator()
            s_raw = allocator.allocate_tensor(
                element_type=BFloat16,
                layout=cute.make_layout(((1 + H) * tile_elems,), stride=(1,)),
                byte_alignment=128,
            )
            s_L = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((tri_blocks * 256,), stride=(1,)),
                byte_alignment=128,
            )
            s_decay = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS * CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=128,
            )
            s_g = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam_r = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_beta = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((M,), stride=(1,)),
                byte_alignment=16,
            )
            raw_addr = shared_ptr_to_u32(s_raw.iterator)

            start = cu_seqlens[seq].to(Int32) + local * Int32(CHUNK_TOKENS)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            rows = cutlass.min(Int32(CHUNK_TOKENS), end - start)

            q_base_bytes = Int64(q.toint())
            k_base_bytes = Int64(k.toint())
            q_aligned = ((q_base_bytes & Int64(15)) == Int64(0)) & (
                (q_tok_stride & Int64(7)) == Int64(0)
            )
            k_aligned = ((k_base_bytes & Int64(15)) == Int64(0)) & (
                (k_tok_stride & Int64(7)) == Int64(0)
            )

            q_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
            for item in cutlass.range_constexpr(2):
                chunk = tid + Int32(item * _PREPARE_THREADS)
                row = chunk // Int32(16)
                col_chunk = chunk % Int32(16)
                live_row = cutlass.min(row, cutlass.max(rows - Int32(1), Int32(0)))
                swiz = row * Int32(16) + (col_chunk ^ (row & Int32(7)))
                if q_aligned:
                    src_bytes = Int32(16)
                    if row >= rows:
                        src_bytes = Int32(0)
                    _cp_async_16_zfill(
                        raw_addr + swiz * Int32(16),
                        _pointer_address(
                            q,
                            (start + live_row).to(Int64) * q_tok_stride
                            + q_head_off
                            + (col_chunk * Int32(8)).to(Int64),
                        ),
                        src_bytes,
                    )
                else:
                    for e in cutlass.range_constexpr(8):
                        val = BFloat16(0.0)
                        if row < rows:
                            val = BFloat16(
                                q[
                                    (start + row).to(Int64) * q_tok_stride
                                    + q_head_off
                                    + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                                ]
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = val

            for item in cutlass.range_constexpr(2 * H):
                chunk = tid + Int32(item * _PREPARE_THREADS)
                blk = chunk // Int32(256)
                lchunk = chunk % Int32(256)
                r = lchunk // Int32(16)
                col_chunk = lchunk % Int32(16)
                sub = blk * Int32(16) + r
                tok_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                live_t = cutlass.min(tok_rel, cutlass.max(rows - Int32(1), Int32(0)))
                swiz = (
                    (Int32(1) + blk) * Int32(256)
                    + r * Int32(16)
                    + (col_chunk ^ (r & Int32(7)))
                )
                kh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(KEY_HEAD_DIM)
                if k_aligned:
                    src_bytes = Int32(16)
                    if tok_rel >= rows:
                        src_bytes = Int32(0)
                    _cp_async_16_zfill(
                        raw_addr + swiz * Int32(16),
                        _pointer_address(
                            k,
                            (start + live_t).to(Int64) * k_tok_stride
                            + kh_off
                            + (col_chunk * Int32(8)).to(Int64),
                        ),
                        src_bytes,
                    )
                else:
                    for e in cutlass.range_constexpr(8):
                        val = BFloat16(0.0)
                        if tok_rel < rows:
                            val = BFloat16(
                                k[
                                    (start + tok_rel).to(Int64) * k_tok_stride
                                    + kh_off
                                    + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                                ]
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = val

            cute.arch.cp_async_commit_group()

            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            rec_bf16 = record * Int64(self.rec.record_bytes // 2)
            rec_f32 = record * Int64(self.rec.record_bytes // 4)

            if tid < Int32(CHUNK_TOKENS):
                g_val = Float32(0.0)
                if tid < rows:
                    raw_a = Float32(
                        a[(start + tid).to(Int64) * a_tok_stride + head.to(Int64)]
                    )
                    if cutlass.const_expr(self.fused_gate):
                        rate = cute.math.exp(Float32(A_log[head]), fastmath=False)
                        bias = Float32(dt_bias[head])
                        x = raw_a + bias
                        sp = x
                        if x <= Float32(20.0):
                            sp = cute.math.log1p(
                                cute.math.exp(x, fastmath=False), fastmath=False
                            )
                        g_val = -rate * sp
                    else:
                        g_val = raw_a
                    if has_lower_bound != Int32(0):
                        g_val = cutlass.max(g_val, decay_lower_bound)
                s_g[tid] = g_val

            if tid < Int32(M):
                tok_rel = tid // Int32(H)
                h_idx = tid % Int32(H)
                beta_val = Float32(0.0)
                if tok_rel < rows:
                    raw_b = Float32(
                        b[
                            (start + tok_rel).to(Int64) * b_tok_stride
                            + (head * Int32(H) + h_idx).to(Int64)
                        ]
                    )
                    if cutlass.const_expr(self.fused_gate):
                        beta_val = Float32(1.0) / (
                            Float32(1.0) + cute.math.exp(-raw_b, fastmath=False)
                        )
                    else:
                        beta_val = raw_b
                s_beta[tid] = beta_val
                ws_f32[rec_f32 + Int64(self.rec.beta // 4) + tid.to(Int64)] = beta_val

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if tid < Int32(CHUNK_TOKENS):
                prefix = Float32(0.0)
                suffix = Float32(0.0)
                for t in cutlass.range_constexpr(CHUNK_TOKENS):
                    if Int32(t) <= tid:
                        prefix += Float32(s_g[Int32(t)])
                    if Int32(t) > tid:
                        suffix += Float32(s_g[Int32(t)])
                lam_v = cute.math.exp(prefix, fastmath=False)
                lam_r_v = cute.math.exp(suffix, fastmath=False)
                s_lam[tid] = lam_v
                s_lam_r[tid] = lam_r_v
                ws_f32[rec_f32 + Int64(self.rec.lam_tok // 4) + tid.to(Int64)] = lam_v
                if tid == Int32(CHUNK_TOKENS - 1):
                    ws_f32[rec_f32 + Int64(self.rec.lambda_c // 4)] = lam_v

            decay_r0 = tid >> Int32(4)
            decay_c0 = tid & Int32(15)
            if decay_c0 == decay_r0:
                s_decay[_swiz16(decay_r0, decay_r0)] = Float32(1.0)
                diag_hi = Int32(15) - decay_r0
                s_decay[_swiz16(diag_hi, diag_hi)] = Float32(1.0)
            else:
                decay_ti = decay_r0
                decay_tj = decay_c0
                if decay_c0 > decay_r0:
                    decay_ti = Int32(15) - decay_r0
                    decay_tj = Int32(15) - decay_c0
                log_iv = Float32(0.0)
                for tau in cutlass.range_constexpr(CHUNK_TOKENS):
                    if (Int32(tau) > decay_tj) & (Int32(tau) <= decay_ti):
                        log_iv += Float32(s_g[Int32(tau)])
                s_decay[_swiz16(decay_ti, decay_tj)] = cute.math.exp(
                    log_iv, fastmath=False
                )

            sum_row = tid >> Int32(3)
            sum_part = tid & Int32(7)
            swiz_col0 = sum_part ^ (sum_row & Int32(7))
            row_chunk_base = sum_row * Int32(16) + swiz_col0
            ws_qhat_base = rec_bf16 + Int64(self.rec.q_hat // 2)

            for norm_blk in cutlass.range_constexpr(1 + H):
                chunk0 = Int32(norm_blk * 256) + row_chunk_base
                off0_bytes = chunk0 * Int32(16)
                off1_bytes = off0_bytes + Int32(128)
                v0, v1, v2, v3 = ld_shared_v4_u32(raw_addr + off0_bytes)
                w0, w1, w2, w3 = ld_shared_v4_u32(raw_addr + off1_bytes)
                x0, x1 = _bf16x2_to_f32x2(v0)
                x2, x3 = _bf16x2_to_f32x2(v1)
                x4, x5 = _bf16x2_to_f32x2(v2)
                x6, x7 = _bf16x2_to_f32x2(v3)
                y0, y1 = _bf16x2_to_f32x2(w0)
                y2, y3 = _bf16x2_to_f32x2(w1)
                y4, y5 = _bf16x2_to_f32x2(w2)
                y6, y7 = _bf16x2_to_f32x2(w3)
                sq = (
                    x0 * x0
                    + x1 * x1
                    + x2 * x2
                    + x3 * x3
                    + x4 * x4
                    + x5 * x5
                    + x6 * x6
                    + x7 * x7
                    + y0 * y0
                    + y1 * y1
                    + y2 * y2
                    + y3 * y3
                    + y4 * y4
                    + y5 * y5
                    + y6 * y6
                    + y7 * y7
                )
                sq = warp_reduce(sq, _add, 8)
                if cutlass.const_expr(norm_blk == 0):
                    factor = scale
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False) * scale
                    if sum_row >= rows:
                        factor = Float32(0.0)
                else:
                    factor = Float32(1.0)
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False)
                    sub = Int32((norm_blk - 1) * CHUNK_TOKENS) + sum_row
                    if sub // Int32(H) >= rows:
                        factor = Float32(0.0)
                p0 = pack_f32x2_to_bfloat2(x0 * factor, x1 * factor)
                p1 = pack_f32x2_to_bfloat2(x2 * factor, x3 * factor)
                p2 = pack_f32x2_to_bfloat2(x4 * factor, x5 * factor)
                p3 = pack_f32x2_to_bfloat2(x6 * factor, x7 * factor)
                q0 = pack_f32x2_to_bfloat2(y0 * factor, y1 * factor)
                q1 = pack_f32x2_to_bfloat2(y2 * factor, y3 * factor)
                q2 = pack_f32x2_to_bfloat2(y4 * factor, y5 * factor)
                q3 = pack_f32x2_to_bfloat2(y6 * factor, y7 * factor)
                st_shared_v4_u32(raw_addr + off0_bytes, p0, p1, p2, p3)
                st_shared_v4_u32(raw_addr + off1_bytes, q0, q1, q2, q3)
                elem0 = (chunk0 * Int32(8)).to(Int64)
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0), p0, p1, p2, p3
                )
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0 + Int64(64)),
                    q0,
                    q1,
                    q2,
                    q3,
                )

            cute.arch.sync_threads()

            if tid < Int32(M):
                tok_rel = tid // Int32(H)
                ws_f32[rec_f32 + Int64(self.rec.lam_sub // 4) + tid.to(Int64)] = s_lam[
                    tok_rel
                ]
                ws_f32[rec_f32 + Int64(self.rec.lam_r_sub // 4) + tid.to(Int64)] = (
                    s_lam_r[tok_rel]
                )

            gid = lane >> Int32(2)
            lid = lane & Int32(3)
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)
            a_row = (matrix & Int32(1)) * Int32(8) + matrix_row
            b_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
            prod = cute.make_rmem_tensor((2, 4), Float32)

            for task_id in cutlass.range_constexpr(len(self.mma_tasks)):
                is_mqk, blk_i, blk_j = self.mma_tasks[task_id]
                if warp == Int32(task_id % 4):
                    a_base = raw_addr + Int32(
                        0 if is_mqk else (1 + blk_i) * tile_elems * 2
                    )
                    b_base = raw_addr + Int32((1 + blk_j) * tile_elems * 2)
                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            prod[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        a_chunk = (Int32(kb * 2) + (matrix >> Int32(1))) ^ (
                            a_row & Int32(7)
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            a_base + a_row * Int32(256) + a_chunk * Int32(16)
                        )
                        b_chunk = (Int32(kb * 2) + (matrix & Int32(1))) ^ (
                            b_row & Int32(7)
                        )
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                            b_base + b_row * Int32(256) + b_chunk * Int32(16)
                        )
                        prod[0, 0], prod[0, 1], prod[0, 2], prod[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[0, 0],
                                prod[0, 1],
                                prod[0, 2],
                                prod[0, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                            )
                        )
                        prod[1, 0], prod[1, 1], prod[1, 2], prod[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[1, 0],
                                prod[1, 1],
                                prod[1, 2],
                                prod[1, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b2,
                                b3,
                            )
                        )
                    if cutlass.const_expr(is_mqk):
                        for half in cutlass.range_constexpr(2):
                            c_j0 = Int32(half * 8) + lid * Int32(2)
                            c_j1 = c_j0 + Int32(1)
                            t_j0 = (Int32(blk_j * 16) + c_j0) // Int32(H)
                            t_j1 = (Int32(blk_j * 16) + c_j1) // Int32(H)
                            for row_half in cutlass.range_constexpr(2):
                                r_i = gid + Int32(row_half * 8)
                                mqk0 = Float32(0.0)
                                if t_j0 <= r_i:
                                    mqk0 = prod[half, row_half * 2] * Float32(
                                        s_decay[_swiz16(r_i, t_j0)]
                                    )
                                mqk1 = Float32(0.0)
                                if t_j1 <= r_i:
                                    mqk1 = prod[half, row_half * 2 + 1] * Float32(
                                        s_decay[_swiz16(r_i, t_j1)]
                                    )
                                st_global_u32(
                                    _pointer_address(
                                        ws_bf16,
                                        rec_bf16
                                        + Int64(self.rec.mqk // 2 + blk_j * 256)
                                        + (r_i * Int32(16) + c_j0).to(Int64),
                                    ),
                                    pack_f32x2_to_bfloat2(mqk0, mqk1),
                                )
                    else:
                        l_blk_off = Int32(_tri_block_id(blk_i, blk_j) * 256)
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                r_i = gid + Int32((item >> 1) * 8)
                                c_j = Int32(half * 8) + lid * Int32(2) + Int32(item & 1)
                                j_sub = Int32(blk_j * 16) + c_j
                                i_sub = Int32(blk_i * 16) + r_i
                                l_val = Float32(0.0)
                                if j_sub < i_sub:
                                    t_j = j_sub // Int32(H)
                                    t_i = i_sub // Int32(H)
                                    l_val = (
                                        Float32(s_beta[i_sub])
                                        * prod[half, item]
                                        * Float32(s_decay[_swiz16(t_i, t_j)])
                                    )
                                s_L[l_blk_off + _swiz16(r_i, c_j)] = l_val

            cute.arch.sync_threads()

            s_raw_f32_ptr = cute.recast_ptr(s_raw.iterator, dtype=Float32)
            s_A = cute.make_tensor(
                s_raw_f32_ptr,
                cute.make_layout((tri_blocks * 256,), stride=(1,)),
            )
            s_W = cute.make_tensor(
                s_raw_f32_ptr + Int32(tri_blocks * 256),
                cute.make_layout((max(1, H - 1) * 256,), stride=(1,)),
            )

            a_col = cute.make_rmem_tensor((16,), Float32)
            for b_idx in cutlass.range_constexpr(H):
                if (warp == Int32(b_idx)) & (lane < Int32(16)):
                    diag_off = Int32(_tri_block_id(b_idx, b_idx) * 256)
                    for r in cutlass.range_constexpr(16):
                        val = Float32(0.0)
                        if Int32(r) == lane:
                            val = Float32(1.0)
                        elif Int32(r) > lane:
                            acc_v = Float32(0.0)
                            for m in cutlass.range_constexpr(r):
                                acc_v -= (
                                    Float32(s_L[diag_off + _swiz16(Int32(r), Int32(m))])
                                    * a_col[m]
                                )
                            val = acc_v
                        a_col[r] = val
                    for r in cutlass.range_constexpr(16):
                        s_A[diag_off + Int32(r * 16) + lane] = a_col[r]
            cute.arch.sync_threads()

            inv_row0 = tid >> Int32(4)
            inv_row1 = inv_row0 + Int32(8)
            inv_col = tid & Int32(15)
            idx_lo = inv_row0 * Int32(16) + inv_col
            idx_hi = inv_row1 * Int32(16) + inv_col
            for b_idx in cutlass.range_constexpr(1, H):
                for c_idx in cutlass.range_constexpr(b_idx):
                    acc_w0 = Float32(0.0)
                    acc_w1 = Float32(0.0)
                    for m_idx in cutlass.range_constexpr(c_idx, b_idx):
                        l_base = Int32(_tri_block_id(b_idx, m_idx) * 256)
                        a_base_off = Int32(_tri_block_id(m_idx, c_idx) * 256)
                        for k_inner in cutlass.range_constexpr(16):
                            a_val = Float32(
                                s_A[a_base_off + Int32(k_inner * 16) + inv_col]
                            )
                            acc_w0 += (
                                Float32(s_L[l_base + _swiz16(inv_row0, Int32(k_inner))])
                                * a_val
                            )
                            acc_w1 += (
                                Float32(s_L[l_base + _swiz16(inv_row1, Int32(k_inner))])
                                * a_val
                            )
                    s_W[Int32(c_idx * 256) + idx_lo] = acc_w0
                    s_W[Int32(c_idx * 256) + idx_hi] = acc_w1
                cute.arch.sync_threads()
                diag_base = Int32(_tri_block_id(b_idx, b_idx) * 256)
                for c_idx in cutlass.range_constexpr(b_idx):
                    dst_base = Int32(_tri_block_id(b_idx, c_idx) * 256)
                    acc_a0 = Float32(0.0)
                    acc_a1 = Float32(0.0)
                    for k_inner in cutlass.range_constexpr(16):
                        w_val = Float32(
                            s_W[Int32(c_idx * 256 + k_inner * 16) + inv_col]
                        )
                        acc_a0 -= (
                            Float32(
                                s_A[diag_base + inv_row0 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                        acc_a1 -= (
                            Float32(
                                s_A[diag_base + inv_row1 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                    s_A[dst_base + idx_lo] = acc_a0
                    s_A[dst_base + idx_hi] = acc_a1
                cute.arch.sync_threads()

            total_inv_vec4 = tri_blocks * 64
            inv_iters = (total_inv_vec4 + _PREPARE_THREADS - 1) // _PREPARE_THREADS
            ws_inv_base = rec_bf16 + Int64(self.rec.inv // 2)
            for entry in cutlass.range_constexpr(inv_iters):
                vec_idx = tid + Int32(entry * _PREPARE_THREADS)
                if cutlass.const_expr(total_inv_vec4 % _PREPARE_THREADS == 0):
                    f0, f1, f2, f3 = ld_shared_v4_f32(raw_addr + vec_idx * Int32(16))
                    st_global_v2_u32(
                        _pointer_address(
                            ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                        ),
                        pack_f32x2_to_bfloat2(f0, f1),
                        pack_f32x2_to_bfloat2(f2, f3),
                    )
                else:
                    if vec_idx < Int32(total_inv_vec4):
                        f0, f1, f2, f3 = ld_shared_v4_f32(
                            raw_addr + vec_idx * Int32(16)
                        )
                        st_global_v2_u32(
                            _pointer_address(
                                ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                            ),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                        )


class _RecurrenceKernel:
    """Per ``(window, sequence, head, value split)``: SM8x tensor-core WY recurrence."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        rows: int,
        v_split: int,
        stages: int,
        checkpoint_export: bool,
        null_state_index: int | None,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.rec = RecordLayout.for_householder(self.num_householder)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.rows = int(rows)
        self.v_split = int(v_split)
        self.stages = int(stages)
        self.splits = VALUE_HEAD_DIM // self.v_split
        self.row_groups = self.v_split // 16
        self.mma_warps = self.row_groups
        self.mma_threads = 32 * self.mma_warps
        self.threads = self.mma_threads + 32
        self.stage_bytes = self.rec.stage_bytes(self.v_split)
        self.v_chunks_per_row = self.v_split // 8
        self.checkpoint_export = bool(checkpoint_export)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        result = slot < Int64(0)
        if cutlass.const_expr(self.has_null):
            result = result | (slot == Int64(self.null_state_index))
        return result

    @cute.jit
    def _load_state(
        self,
        source: cute.Pointer,
        source_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                acc[nb, 0], acc[nb, 1] = _ld_global_v2_f32(
                    source_bytes + off0 * Int64(4)
                )
                acc[nb, 2], acc[nb, 3] = _ld_global_v2_f32(
                    source_bytes + off1 * Int64(4)
                )
            else:
                acc[nb, 0] = Float32(source[off0])
                acc[nb, 1] = Float32(source[off0 + Int64(1)])
                acc[nb, 2] = Float32(source[off1])
                acc[nb, 3] = Float32(source[off1 + Int64(1)])

    @cute.jit
    def _store_state(
        self,
        target: cute.Pointer,
        target_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                st_global_v2_f32(target_bytes + off0 * Int64(4), acc[nb, 0], acc[nb, 1])
                st_global_v2_f32(target_bytes + off1 * Int64(4), acc[nb, 2], acc[nb, 3])
            else:
                target[off0] = acc[nb, 0]
                target[off0 + Int64(1)] = acc[nb, 1]
                target[off1] = acc[nb, 2]
                target[off1 + Int64(1)] = acc[nb, 3]

    @cute.jit
    def _refresh_shadow(self, acc: cute.Tensor, shadow: cute.Tensor):
        for kb in cutlass.range_constexpr(8):
            shadow[kb, 0] = pack_f32x2_to_bfloat2(acc[2 * kb, 0], acc[2 * kb, 1])
            shadow[kb, 1] = pack_f32x2_to_bfloat2(acc[2 * kb, 2], acc[2 * kb, 3])
            shadow[kb, 2] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 0], acc[2 * kb + 1, 1]
            )
            shadow[kb, 3] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 2], acc[2 * kb + 1, 3]
            )

    @cute.jit
    def _issue_tile(
        self,
        ws: cute.Pointer,
        v: cute.Pointer,
        v_aligned: Boolean,
        stage_addr: Int32,
        local_tile: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        split_elements: Int64,
        v_stride: Int64,
        full_bar_u32: Int32,
        lane: Int32,
    ):
        H = self.num_householder
        chunks_per_row = self.v_chunks_per_row
        total_v_chunks = CHUNK_TOKENS * H * chunks_per_row
        v_addr = stage_addr + Int32(self.rec.head_bytes)
        if v_aligned:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                src_bytes = Int32(16)
                if t_rel >= rows_live:
                    src_bytes = Int32(0)
                live_t = cutlass.min(t_rel, cutlass.max(rows_live - Int32(1), Int32(0)))
                elem = (
                    (token_base + live_t).to(Int64) * v_stride
                    + (head * Int32(H) + h_idx).to(Int64) * Int64(VALUE_HEAD_DIM)
                    + split_elements
                    + (col8 * Int32(8)).to(Int64)
                )
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                _cp_async_16_zfill(dst, _pointer_address(v, elem), src_bytes)
            _cp_async_mbarrier_arrive_noinc(full_bar_u32)
        else:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                for e in cutlass.range_constexpr(8):
                    val = BFloat16(0.0)
                    if t_rel < rows_live:
                        elem = (
                            (token_base + t_rel).to(Int64) * v_stride
                            + (head * Int32(H) + h_idx).to(Int64)
                            * Int64(VALUE_HEAD_DIM)
                            + split_elements
                            + (col8 * Int32(8) + Int32(e)).to(Int64)
                        )
                        val = BFloat16(v[elem])
                    _st_shared_bf16(dst + Int32(e * 2), val)
            cute.arch.sync_warp()
            _mbarrier_arrive_sm80(full_bar_u32)

        record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
        record_base = record * Int64(self.rec.record_bytes)
        ws_chunks = self.rec.head_bytes // 16
        ws_base_ptr = _pointer_address(ws, record_base)
        for item in cutlass.range_constexpr((ws_chunks + 31) // 32):
            ci = lane + Int32(item * 32)
            if ci < Int32(ws_chunks):
                _cp_async_16_zfill(
                    stage_addr + ci * Int32(16),
                    ws_base_ptr + (ci * Int32(16)).to(Int64),
                    Int32(16),
                )
        _cp_async_wait_all()
        cute.arch.sync_warp()
        if lane == Int32(0):
            _mbarrier_arrive_sm80(full_bar_u32)

    @cute.jit
    def __call__(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            v,
            cu_seqlens,
            band_base,
            sorted_seq,
            window_table,
            initial_indices,
            final_indices,
            checkpoint_indices,
            checkpoint_offsets,
            num_seqs,
            ws,
            recurrent_state,
            output,
            v_stride,
            out_stride,
            slot_stride,
            init_stride,
            final_stride,
            cp_stride,
            window,
            seq_capacity,
        ).launch(
            grid=(self.heads * self.splits, self.rows, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        bx, by, thread = Int32(bx), Int32(by), Int32(thread)
        head = bx // Int32(self.splits)
        split = bx % Int32(self.splits)
        warp = thread // Int32(32)
        lane = thread % Int32(32)
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)
        is_producer = warp == Int32(self.mma_warps)
        group = cutlass.min(warp, Int32(self.mma_warps - 1))

        H = self.num_householder
        vd = self.v_split
        live_seqs = cutlass.max(
            Int32(0), cutlass.min(num_seqs[Int32(0)].to(Int32), seq_capacity)
        )
        window_begin = window * Int32(self.window_tiles)
        window_end = window_begin + Int32(self.window_tiles)
        total_tiles = band_base[Int32(self.tiles_capacity + 1)].to(Int32)
        tiled_seqs = band_base[Int32(1)].to(Int32)

        band_a = window_table[window * Int32(2)].to(Int32)
        first_rank = window_table[window * Int32(2) + Int32(1)].to(Int32)
        seg1 = band_base[band_a + Int32(1)].to(Int32) - window_begin
        if window_begin >= total_tiles:
            first_rank = Int32(0)
            seg1 = Int32(0)
        rank = Int32(-1)
        l_begin = Int32(0)
        if by < seg1:
            rank = first_rank + by
            l_begin = band_a
        elif by - seg1 < first_rank:
            rank = by - seg1
            l_begin = band_a + Int32(1)

        seq = Int32(0)
        start = Int32(0)
        end = Int32(0)
        tiles_s = Int32(0)
        if rank >= Int32(0):
            seq = sorted_seq[rank].to(Int32)
            start = cu_seqlens[seq].to(Int32)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            tiles_s = cutlass.min(
                (cutlass.max(Int32(0), end - start) + Int32(CHUNK_TOKENS - 1))
                // Int32(CHUNK_TOKENS),
                Int32(self.tiles_capacity),
            )
            l_begin = cutlass.min(l_begin, tiles_s)

        allocator = cutlass.memory.SmemAllocator()
        s_band = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.window_tiles + 1,), stride=(1,)),
            byte_alignment=16,
        )
        s_stage = allocator.allocate_tensor(
            element_type=cutlass.Int8,
            layout=cute.make_layout((self.stages * self.stage_bytes,), stride=(1,)),
            byte_alignment=128,
        )
        mbar = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((2 * self.stages,), stride=(1,)),
            byte_alignment=8,
        )
        stage_base = shared_ptr_to_u32(s_stage.iterator)
        full_bar = mbar.iterator
        empty_bar = mbar.iterator + self.stages
        if thread == Int32(0):
            for stage_idx in cutlass.range_constexpr(self.stages):
                _mbarrier_init_sm80(
                    shared_ptr_to_u32(full_bar + stage_idx), Int32(33)
                )
                _mbarrier_init_sm80(
                    shared_ptr_to_u32(empty_bar + stage_idx), Int32(self.mma_warps)
                )
        if rank >= Int32(0):
            entry = thread
            while entry < Int32(self.window_tiles + 1):
                band = cutlass.min(l_begin + entry, Int32(self.tiles_capacity + 1))
                s_band[entry] = band_base[band].to(Int32)
                entry += Int32(self.threads)
        cute.arch.sync_threads()

        l_end = l_begin
        if rank >= Int32(0):
            span = cutlass.min(tiles_s - l_begin, Int32(self.window_tiles))
            low = Int32(0)
            high = span
            while high > low:
                mid = (low + high) >> Int32(1)
                if s_band[mid] + rank >= window_end:
                    high = mid
                else:
                    low = mid + Int32(1)
            l_end = l_begin + low
        has_tiles = l_end > l_begin

        split_elements = (split * Int32(vd)).to(Int64)
        head_base = head.to(Int64) * Int64(VALUE_HEAD_DIM * KEY_HEAD_DIM)
        head_v_off = head.to(Int64) * Int64(VALUE_HEAD_DIM)
        state_base_bytes = Int64(recurrent_state.toint())
        state_aligned = ((state_base_bytes & Int64(7)) == Int64(0)) & (
            (slot_stride & Int64(1)) == Int64(0)
        )
        v_base_bytes = Int64(v.toint())
        v_aligned = ((v_base_bytes & Int64(15)) == Int64(0)) & (
            (v_stride & Int64(7)) == Int64(0)
        )
        out_base_bytes = Int64(output.toint())
        out_aligned = ((out_base_bytes & Int64(15)) == Int64(0)) & (
            (out_stride & Int64(7)) == Int64(0)
        )

        if is_producer:
            prod_phase = Int32(1)
            count = Int32(0)
            if has_tiles:
                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    local_tile = s_band[step] + rank - window_begin
                    if lane == Int32(0):
                        while _mbarrier_test_wait_sm80(
                            shared_ptr_to_u32(empty_bar + stage), prod_phase
                        ) == Int32(0):
                            pass
                    cute.arch.sync_warp()
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    self._issue_tile(
                        ws,
                        v,
                        v_aligned,
                        stage_base + stage * Int32(self.stage_bytes),
                        local_tile,
                        head,
                        token_base,
                        rows_live,
                        split_elements,
                        v_stride,
                        shared_ptr_to_u32(full_bar + stage),
                        lane,
                    )
                    if stage == Int32(self.stages - 1):
                        prod_phase = prod_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)
        else:
            row_local0 = group * Int32(16) + gid
            row0 = split * Int32(vd) + row_local0
            row1 = row0 + Int32(8)
            acc = cute.make_rmem_tensor((16, 4), Float32)
            shadow = cute.make_rmem_tensor((8, 4), Uint32)
            a_vp = cute.make_rmem_tensor((H, 4), Uint32)
            u_blk = cute.make_rmem_tensor((2, 4), Float32)
            parts = cute.make_rmem_tensor((2, 4), Float32)
            cons_phase = Int32(0)
            count = Int32(0)
            final = Int64(-1)
            checkpoint = Int64(-1)
            cp_offset = Int32(0)

            if has_tiles:
                initial = Int64(initial_indices[seq.to(Int64) * init_stride])
                final = Int64(final_indices[seq.to(Int64) * final_stride])
                if cutlass.const_expr(self.checkpoint_export):
                    checkpoint = Int64(checkpoint_indices[seq.to(Int64) * cp_stride])
                    cp_offset = checkpoint_offsets[seq].to(Int32)

                for nb in cutlass.range_constexpr(16):
                    acc[nb, 0] = Float32(0.0)
                    acc[nb, 1] = Float32(0.0)
                    acc[nb, 2] = Float32(0.0)
                    acc[nb, 3] = Float32(0.0)

                if l_begin == Int32(0):
                    if not self._is_null(initial):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            initial * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                else:
                    if not self._is_null(final):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )

                tok_a = (matrix >> Int32(1)) * Int32(8) + matrix_row
                v_tok = (matrix & Int32(1)) * Int32(8) + matrix_row
                square_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
                square_addr = square_row * Int32(32) + (matrix & Int32(1)) * Int32(16)
                tok_d = (matrix & Int32(1)) * Int32(8) + matrix_row

                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    self._refresh_shadow(acc, shadow)
                    while _mbarrier_test_wait_sm80(
                        shared_ptr_to_u32(full_bar + stage), cons_phase
                    ) == Int32(0):
                        pass

                    stage_addr = stage_base + stage * Int32(self.stage_bytes)
                    q_hat_addr = stage_addr + Int32(self.rec.q_hat)
                    k_hat_addr = stage_addr + Int32(self.rec.k_hat)
                    inv_addr = stage_addr + Int32(self.rec.inv)
                    mqk_addr = stage_addr + Int32(self.rec.mqk)
                    beta_addr = stage_addr + Int32(self.rec.beta)
                    lam_sub_addr = stage_addr + Int32(self.rec.lam_sub)
                    lam_r_sub_addr = stage_addr + Int32(self.rec.lam_r_sub)
                    lam_tok_addr = stage_addr + Int32(self.rec.lam_tok)
                    lam_c_addr = stage_addr + Int32(self.rec.lambda_c)
                    v_addr = stage_addr + Int32(self.rec.head_bytes)

                    for blk in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                parts[half, item] = Float32(0.0)
                        k_blk_addr = k_hat_addr + Int32(blk * 4096)
                        for kb in cutlass.range_constexpr(8):
                            logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                            physical = logical_chunk ^ (tok_a & Int32(7))
                            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                k_blk_addr + tok_a * Int32(256) + physical * Int32(16)
                            )
                            parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[0, 0],
                                    parts[0, 1],
                                    parts[0, 2],
                                    parts[0, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b0,
                                    b1,
                                )
                            )
                            parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[1, 0],
                                    parts[1, 1],
                                    parts[1, 2],
                                    parts[1, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b2,
                                    b3,
                                )
                            )
                        r0, r1, r2, r3 = ldmatrix_m8n8x4_trans_b16(
                            v_addr
                            + (Int32(blk * self.row_groups) + group) * Int32(512)
                            + v_tok * Int32(32)
                            + (matrix >> Int32(1)) * Int32(16)
                        )
                        v00, v01 = _bf16x2_to_f32x2(r0)
                        v10, v11 = _bf16x2_to_f32x2(r1)
                        v02, v03 = _bf16x2_to_f32x2(r2)
                        v12, v13 = _bf16x2_to_f32x2(r3)
                        blk_f32_off = Int32(blk * 64) + tid * Int32(8)
                        beta00, beta01 = _ld_shared_v2_f32(beta_addr + blk_f32_off)
                        beta10, beta11 = _ld_shared_v2_f32(
                            beta_addr + blk_f32_off + Int32(32)
                        )
                        lam00, lam01 = _ld_shared_v2_f32(lam_sub_addr + blk_f32_off)
                        lam10, lam11 = _ld_shared_v2_f32(
                            lam_sub_addr + blk_f32_off + Int32(32)
                        )
                        vp00 = (v00 - parts[0, 0] * lam00) * beta00
                        vp01 = (v01 - parts[0, 1] * lam01) * beta01
                        vp02 = (v02 - parts[0, 2] * lam00) * beta00
                        vp03 = (v03 - parts[0, 3] * lam01) * beta01
                        vp10 = (v10 - parts[1, 0] * lam10) * beta10
                        vp11 = (v11 - parts[1, 1] * lam11) * beta11
                        vp12 = (v12 - parts[1, 2] * lam10) * beta10
                        vp13 = (v13 - parts[1, 3] * lam11) * beta11
                        a_vp[blk, 0] = pack_f32x2_to_bfloat2(vp00, vp01)
                        a_vp[blk, 1] = pack_f32x2_to_bfloat2(vp02, vp03)
                        a_vp[blk, 2] = pack_f32x2_to_bfloat2(vp10, vp11)
                        a_vp[blk, 3] = pack_f32x2_to_bfloat2(vp12, vp13)

                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            parts[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                        physical = logical_chunk ^ (tok_a & Int32(7))
                        q0, q1, q2, q3 = ldmatrix_m8n8x4_b16(
                            q_hat_addr + tok_a * Int32(256) + physical * Int32(16)
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q0,
                                q1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q2,
                                q3,
                            )
                        )
                    lt00, lt01 = _ld_shared_v2_f32(lam_tok_addr + tid * Int32(8))
                    lt10, lt11 = _ld_shared_v2_f32(
                        lam_tok_addr + tid * Int32(8) + Int32(32)
                    )
                    parts[0, 0] = parts[0, 0] * lt00
                    parts[0, 1] = parts[0, 1] * lt01
                    parts[0, 2] = parts[0, 2] * lt00
                    parts[0, 3] = parts[0, 3] * lt01
                    parts[1, 0] = parts[1, 0] * lt10
                    parts[1, 1] = parts[1, 1] * lt11
                    parts[1, 2] = parts[1, 2] * lt10
                    parts[1, 3] = parts[1, 3] * lt11

                    scalar_lambda = ld_shared_f32(lam_c_addr)
                    for nb in cutlass.range_constexpr(16):
                        acc[nb, 0] = acc[nb, 0] * scalar_lambda
                        acc[nb, 1] = acc[nb, 1] * scalar_lambda
                        acc[nb, 2] = acc[nb, 2] * scalar_lambda
                        acc[nb, 3] = acc[nb, 3] * scalar_lambda

                    for blk_i in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                u_blk[half, item] = Float32(0.0)
                        for blk_j in cutlass.range_constexpr(blk_i + 1):
                            inv_blk_addr = inv_addr + Int32(
                                _tri_block_id(blk_i, blk_j) * 512
                            )
                            i0, i1, i2, i3 = ldmatrix_m8n8x4_b16(
                                inv_blk_addr + square_addr
                            )
                            u_blk[0, 0], u_blk[0, 1], u_blk[0, 2], u_blk[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[0, 0],
                                    u_blk[0, 1],
                                    u_blk[0, 2],
                                    u_blk[0, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i0,
                                    i1,
                                )
                            )
                            u_blk[1, 0], u_blk[1, 1], u_blk[1, 2], u_blk[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[1, 0],
                                    u_blk[1, 1],
                                    u_blk[1, 2],
                                    u_blk[1, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i2,
                                    i3,
                                )
                            )
                        au0 = pack_f32x2_to_bfloat2(u_blk[0, 0], u_blk[0, 1])
                        au1 = pack_f32x2_to_bfloat2(u_blk[0, 2], u_blk[0, 3])
                        au2 = pack_f32x2_to_bfloat2(u_blk[1, 0], u_blk[1, 1])
                        au3 = pack_f32x2_to_bfloat2(u_blk[1, 2], u_blk[1, 3])
                        m0, m1, m2, m3 = ldmatrix_m8n8x4_b16(
                            mqk_addr + Int32(blk_i * 512) + square_addr
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m0,
                                m1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m2,
                                m3,
                            )
                        )
                        if cutlass.const_expr(blk_i == H - 1):
                            # Transpose 16x16 BF16 output tile through shared memory
                            # using SM80 scalar shared stores.
                            sm80_base = v_addr + group * Int32(512)
                            pair_r = (lane & Int32(3)) * Int32(2)
                            col_g = lane >> Int32(2)
                            _st_shared_bf16(
                                sm80_base + pair_r * Int32(32) + col_g * Int32(2),
                                BFloat16(parts[0, 0]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(1)) * Int32(32)
                                + col_g * Int32(2),
                                BFloat16(parts[0, 1]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + pair_r * Int32(32)
                                + (col_g + Int32(8)) * Int32(2),
                                BFloat16(parts[0, 2]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(1)) * Int32(32)
                                + (col_g + Int32(8)) * Int32(2),
                                BFloat16(parts[0, 3]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(8)) * Int32(32)
                                + col_g * Int32(2),
                                BFloat16(parts[1, 0]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(9)) * Int32(32)
                                + col_g * Int32(2),
                                BFloat16(parts[1, 1]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(8)) * Int32(32)
                                + (col_g + Int32(8)) * Int32(2),
                                BFloat16(parts[1, 2]),
                            )
                            _st_shared_bf16(
                                sm80_base
                                + (pair_r + Int32(9)) * Int32(32)
                                + (col_g + Int32(8)) * Int32(2),
                                BFloat16(parts[1, 3]),
                            )
                            cute.arch.sync_warp()
                            store_row = lane >> Int32(1)
                            store_chunk = group * Int32(2) + (lane & Int32(1))
                            if store_row < rows_live:
                                copy_addr = (
                                    v_addr
                                    + group * Int32(512)
                                    + store_row * Int32(32)
                                    + (lane & Int32(1)) * Int32(16)
                                )
                                c0, c1, c2, c3 = ld_shared_v4_u32(copy_addr)
                                o_elem = (
                                    (token_base + store_row).to(Int64) * out_stride
                                    + head_v_off
                                    + split_elements
                                    + (store_chunk * Int32(8)).to(Int64)
                                )
                                if out_aligned:
                                    st_global_v4_u32(
                                        _pointer_address(output, o_elem), c0, c1, c2, c3
                                    )
                                else:
                                    f0, f1 = _bf16x2_to_f32x2(c0)
                                    f2, f3 = _bf16x2_to_f32x2(c1)
                                    f4, f5 = _bf16x2_to_f32x2(c2)
                                    f6, f7 = _bf16x2_to_f32x2(c3)
                                    output[o_elem + Int64(0)] = BFloat16(f0)
                                    output[o_elem + Int64(1)] = BFloat16(f1)
                                    output[o_elem + Int64(2)] = BFloat16(f2)
                                    output[o_elem + Int64(3)] = BFloat16(f3)
                                    output[o_elem + Int64(4)] = BFloat16(f4)
                                    output[o_elem + Int64(5)] = BFloat16(f5)
                                    output[o_elem + Int64(6)] = BFloat16(f6)
                                    output[o_elem + Int64(7)] = BFloat16(f7)

                        blk_f32_off = Int32(blk_i * 64) + tid * Int32(8)
                        lr00, lr01 = _ld_shared_v2_f32(lam_r_sub_addr + blk_f32_off)
                        lr10, lr11 = _ld_shared_v2_f32(
                            lam_r_sub_addr + blk_f32_off + Int32(32)
                        )
                        ur0 = pack_f32x2_to_bfloat2(
                            u_blk[0, 0] * lr00, u_blk[0, 1] * lr01
                        )
                        ur1 = pack_f32x2_to_bfloat2(
                            u_blk[0, 2] * lr00, u_blk[0, 3] * lr01
                        )
                        ur2 = pack_f32x2_to_bfloat2(
                            u_blk[1, 0] * lr10, u_blk[1, 1] * lr11
                        )
                        ur3 = pack_f32x2_to_bfloat2(
                            u_blk[1, 2] * lr10, u_blk[1, 3] * lr11
                        )
                        k_blk_addr = k_hat_addr + Int32(blk_i * 4096)
                        for pair in cutlass.range_constexpr(8):
                            logical_chunk = Int32(pair * 2) + (matrix >> Int32(1))
                            physical = logical_chunk ^ (tok_d & Int32(7))
                            k0, k1, k2, k3 = ldmatrix_m8n8x4_trans_b16(
                                k_blk_addr + tok_d * Int32(256) + physical * Int32(16)
                            )
                            (
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k0,
                                k1,
                            )
                            (
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k2,
                                k3,
                            )

                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        _mbarrier_arrive_sm80(shared_ptr_to_u32(empty_bar + stage))
                    if stage == Int32(self.stages - 1):
                        cons_phase = cons_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)

                    if cutlass.const_expr(self.checkpoint_export):
                        if (
                            (cp_offset > Int32(0))
                            & (rows_live == Int32(CHUNK_TOKENS))
                            & ((local + Int32(1)) * Int32(CHUNK_TOKENS) == cp_offset)
                        ):
                            if not self._is_null(checkpoint):
                                self._store_state(
                                    recurrent_state,
                                    state_base_bytes,
                                    state_aligned,
                                    acc,
                                    checkpoint * slot_stride + head_base,
                                    row0,
                                    row1,
                                    tid,
                                )

                if not self._is_null(final):
                    self._store_state(
                        recurrent_state,
                        state_base_bytes,
                        state_aligned,
                        acc,
                        final * slot_stride + head_base,
                        row0,
                        row1,
                        tid,
                    )

            if window == Int32(0):
                empty_rank = tiled_seqs + by
                while empty_rank < live_seqs:
                    empty_seq = sorted_seq[empty_rank].to(Int32)
                    e_init = Int64(initial_indices[empty_seq.to(Int64) * init_stride])
                    e_final = Int64(final_indices[empty_seq.to(Int64) * final_stride])
                    if not self._is_null(e_final):
                        for nb in cutlass.range_constexpr(16):
                            acc[nb, 0] = Float32(0.0)
                            acc[nb, 1] = Float32(0.0)
                            acc[nb, 2] = Float32(0.0)
                            acc[nb, 3] = Float32(0.0)
                        if not self._is_null(e_init):
                            self._load_state(
                                recurrent_state,
                                state_base_bytes,
                                state_aligned,
                                acc,
                                e_init * slot_stride + head_base,
                                row0,
                                row1,
                                tid,
                            )
                        self._store_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            e_final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                    empty_rank += Int32(self.rows)


# ---------------------------------------------------------------------------
# Compilation, preparation, and custom-op execution wrapper
# ---------------------------------------------------------------------------


def compile_prefill_kernels(
    layout: _Layout,
    query: GdpPrefillQuery,
    ordinal: int,
) -> tuple:
    """Compile SM8x prologue, prepare, and recurrence kernels for one GDP prefill plan."""
    caps = layout.caps
    a_type = _numeric_type(getattr(torch, query.a_dtype))
    b_type = _numeric_type(getattr(torch, query.b_dtype))
    a_log_type = _numeric_type(getattr(torch, query.a_log_dtype))
    dt_bias_type = _numeric_type(getattr(torch, query.dt_bias_dtype))
    idx_type = _numeric_type(getattr(torch, query.state_indices_dtype))

    with torch.cuda.device(ordinal):
        p_key = (
            caps.max_seqs,
            caps.tiles_capacity,
            layout.window_tiles,
            layout.max_windows,
        )
        p_cache = (ordinal, *p_key)
        prologue_fn = _PROLOGUE_CACHE.get(p_cache)
        if prologue_fn is None:
            pk = _PrologueKernel(
                max_seqs=caps.max_seqs,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                max_windows=layout.max_windows,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=pk, cache_key=p_cache
            )
            raw_p = b12x_compile(
                pk,
                *(_fake_pointer(Int32) for _ in range(8)),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdp_prefill_sm8x.prologue", 1, p_key
                ),
            )

            def launch_prologue(binding: Binding) -> None:
                run_compiled(
                    raw_p,
                    (
                        _pointer(binding.cu_seqlens, Int32),
                        _pointer(binding.num_seqs, Int32),
                        _pointer(binding.band_base, Int32),
                        _pointer(binding.sorted_seq, Int32),
                        _pointer(binding.rank_of, Int32),
                        _pointer(binding.pos_seq, Int32),
                        _pointer(binding.pos_local, Int32),
                        _pointer(binding.window_table, Int32),
                        Int32(binding.seq_capacity),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_prologue, raw_p)
            _PROLOGUE_CACHE[p_cache] = launch_prologue
            prologue_fn = launch_prologue

        prep_key = (
            caps.heads,
            caps.num_householder,
            caps.tiles_capacity,
            layout.window_tiles,
            caps.qk_l2norm,
            caps.fused_gate,
            query.a_dtype,
            query.b_dtype,
            query.a_log_dtype,
            query.dt_bias_dtype,
        )
        prep_cache = (ordinal, *prep_key)
        prepare_fn = _PREPARE_CACHE.get(prep_cache)
        if prepare_fn is None:
            prepk = _PrepareKernel(
                heads=caps.heads,
                num_householder=caps.num_householder,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                qk_l2norm=caps.qk_l2norm,
                fused_gate=caps.fused_gate,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=prepk, cache_key=prep_cache
            )
            raw_prep = b12x_compile(
                prepk,
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                _fake_pointer(a_type),
                _fake_pointer(b_type),
                _fake_pointer(a_log_type),
                _fake_pointer(dt_bias_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(BFloat16),
                _fake_pointer(Float32),
                *(Int64(1) for _ in range(4)),
                Float32(1.0),
                Float32(1e-6),
                Int32(0),
                Float32(0.0),
                Int32(0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdp_prefill_sm8x.prepare", 1, prep_key
                ),
            )

            def launch_prepare(
                binding: Binding,
                *,
                scale: float,
                eps: float,
                decay_lower_bound: float | None,
                window: int,
            ) -> None:
                has_lb = 1 if decay_lower_bound is not None else 0
                lb_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
                a_log_ptr = (
                    _pointer(binding.A_log, a_log_type)
                    if binding.A_log is not None
                    else _fake_pointer(a_log_type)
                )
                dt_bias_ptr = (
                    _pointer(binding.dt_bias, dt_bias_type)
                    if binding.dt_bias is not None
                    else _fake_pointer(dt_bias_type)
                )
                run_compiled(
                    raw_prep,
                    (
                        _pointer(binding.q, BFloat16),
                        _pointer(binding.k, BFloat16),
                        _pointer(binding.a, a_type),
                        _pointer(binding.b, b_type),
                        a_log_ptr,
                        dt_bias_ptr,
                        _pointer(binding.cu_seqlens, Int32),
                        _pointer(binding.pos_seq, Int32),
                        _pointer(binding.pos_local, Int32),
                        _pointer(binding.ws, BFloat16),
                        _pointer(binding.ws, Float32),
                        Int64(binding.q.stride(0)),
                        Int64(binding.k.stride(0)),
                        Int64(binding.a.stride(0)),
                        Int64(binding.b.stride(0)),
                        Float32(float(scale)),
                        Float32(float(eps)),
                        Int32(has_lb),
                        Float32(lb_val),
                        Int32(int(window)),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_prepare, raw_prep)
            _PREPARE_CACHE[prep_cache] = launch_prepare
            prepare_fn = launch_prepare

        rec_key = (
            caps.heads,
            caps.num_householder,
            caps.tiles_capacity,
            layout.window_tiles,
            layout.recurrence_rows,
            layout.v_split,
            layout.stages,
            caps.checkpoint_export,
            caps.null_state_index,
            query.state_indices_dtype,
        )
        rec_cache = (ordinal, *rec_key)
        recurrence_fn = _RECURRENCE_CACHE.get(rec_cache)
        if recurrence_fn is None:
            rk = _RecurrenceKernel(
                heads=caps.heads,
                num_householder=caps.num_householder,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                rows=layout.recurrence_rows,
                v_split=layout.v_split,
                stages=layout.stages,
                checkpoint_export=caps.checkpoint_export,
                null_state_index=caps.null_state_index,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=rk, cache_key=rec_cache
            )
            raw_rec = b12x_compile(
                rk,
                _fake_pointer(BFloat16),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(cutlass.Int8),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                *(Int64(1) for _ in range(6)),
                Int32(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdp_prefill_sm8x.recurrence", 1, rec_key
                ),
            )

            def launch_recurrence(binding: Binding, *, window: int) -> None:
                cp_idx_ptr = (
                    _pointer(binding.checkpoint_state_indices, idx_type)
                    if binding.checkpoint_state_indices is not None
                    else _fake_pointer(idx_type)
                )
                cp_off_ptr = (
                    _pointer(binding.checkpoint_offsets, Int32)
                    if binding.checkpoint_offsets is not None
                    else _fake_pointer(Int32)
                )
                cp_stride = (
                    binding.checkpoint_state_indices.stride(0)
                    if binding.checkpoint_state_indices is not None
                    else 1
                )
                run_compiled(
                    raw_rec,
                    (
                        _pointer(binding.v, BFloat16),
                        _pointer(binding.cu_seqlens, Int32),
                        _pointer(binding.band_base, Int32),
                        _pointer(binding.sorted_seq, Int32),
                        _pointer(binding.window_table, Int32),
                        _pointer(binding.initial_state_indices, idx_type),
                        _pointer(binding.final_state_indices, idx_type),
                        cp_idx_ptr,
                        cp_off_ptr,
                        _pointer(binding.num_seqs, Int32),
                        _pointer(binding.ws, cutlass.Int8),
                        _pointer(binding.recurrent_state, Float32),
                        _pointer(binding.output, BFloat16),
                        Int64(binding.v.stride(0)),
                        Int64(binding.output.stride(0)),
                        Int64(binding.recurrent_state.stride(0)),
                        Int64(binding.initial_state_indices.stride(0)),
                        Int64(binding.final_state_indices.stride(0)),
                        Int64(cp_stride),
                        Int32(int(window)),
                        Int32(binding.seq_capacity),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_recurrence, raw_rec)
            _RECURRENCE_CACHE[rec_cache] = launch_recurrence
            recurrence_fn = launch_recurrence

    return (prologue_fn, prepare_fn, recurrence_fn)


def run_prefill(
    binding: Binding,
    *,
    programs: tuple,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
    windows: int,
) -> None:
    prologue, prepare, recurrence = programs
    with torch.cuda.device(binding.output.device):
        prologue(binding)
        for window in range(windows):
            prepare(
                binding,
                scale=scale,
                eps=eps,
                decay_lower_bound=decay_lower_bound,
                window=window,
            )
            recurrence(binding, window=window)


@program_cache(scope="preparation")
def compile_prefill(query_payload, config_payload, ordinal: int) -> tuple:
    query = GdpPrefillQuery(**dict(query_payload))
    config = GdpPrefillConfig.from_config(FrozenMapping(config_payload))
    caps = _caps_from_query(query, ordinal)
    layout = _materialize_layout(caps, config)
    with torch.cuda.device(ordinal):
        return compile_prefill_kernels(layout, query, ordinal)


@dataclass(frozen=True)
class _GdpPrefillSm8xState:
    query: GdpPrefillQuery
    layout: _Layout
    programs: tuple

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _check(self, binding: Binding) -> None:
        if binding._state is not self.layout:
            raise ValueError("GDP prefill binding belongs to another prepared layout")
        q = self.query
        if str(binding.a.dtype).removeprefix("torch.") != q.a_dtype:
            raise ValueError(
                f"GDP prefill a dtype {binding.a.dtype} differs from prepared {q.a_dtype}"
            )
        if str(binding.b.dtype).removeprefix("torch.") != q.b_dtype:
            raise ValueError(
                f"GDP prefill b dtype {binding.b.dtype} differs from prepared {q.b_dtype}"
            )
        if q.fused_gate:
            if (
                binding.A_log is None
                or str(binding.A_log.dtype).removeprefix("torch.") != q.a_log_dtype
            ):
                raise ValueError("GDP prefill A_log dtype differs from preparation")
            if (
                binding.dt_bias is None
                or str(binding.dt_bias.dtype).removeprefix("torch.") != q.dt_bias_dtype
            ):
                raise ValueError("GDP prefill dt_bias dtype differs from preparation")
        if (
            str(binding.initial_state_indices.dtype).removeprefix("torch.")
            != q.state_indices_dtype
        ):
            raise ValueError(
                f"GDP prefill state_indices dtype {binding.initial_state_indices.dtype} "
                f"differs from prepared {q.state_indices_dtype}"
            )

    def bind(self, **kwargs) -> Binding:
        binding = _bind(self.layout, **kwargs)
        self._check(binding)
        return binding

    def run(
        self,
        binding: Binding,
        *,
        scale: float | None = None,
        eps: float = 1e-6,
        decay_lower_bound: float | None = None,
        max_live_tokens: int | None = None,
        max_live_seqs: int | None = None,
    ) -> torch.Tensor:
        self._check(binding)
        scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
        windows = self.layout.launched_windows(max_live_tokens, max_live_seqs)
        run_prefill(
            binding,
            programs=self.programs,
            scale=scale_val,
            eps=eps_val,
            decay_lower_bound=lb_val,
            windows=windows,
        )
        return binding.output


@torch.library.custom_op(
    "flare_sm8x::gdp_prefill",
    mutates_args=("scratch", "recurrent_state", "output"),
)
def gdp_prefill_out(
    scratch: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor | None,
    checkpoint_offsets: torch.Tensor | None,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
    max_live_tokens: int | None,
    max_live_seqs: int | None,
) -> None:
    p = plan_from_handle(plan_handle)
    state = require_prepared(p, COMPONENT_ID, q.device)
    binding = state.bind(
        _plan=p,
        scratch=scratch,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
    )
    state.run(
        binding,
        scale=scale,
        eps=eps,
        decay_lower_bound=decay_lower_bound,
        max_live_tokens=max_live_tokens,
        max_live_seqs=max_live_seqs,
    )


@gdp_prefill_out.register_fake
def _fake_gdp_prefill_out(
    scratch,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    recurrent_state,
    cu_seqlens,
    initial_state_indices,
    final_state_indices,
    checkpoint_state_indices,
    checkpoint_offsets,
    num_seqs,
    num_tokens,
    output,
    plan_handle,
    scale,
    eps,
    decay_lower_bound,
    max_live_tokens,
    max_live_seqs,
) -> None:
    pass


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdpPrefillConfig | None = None,
) -> Plan:
    """Declare SM80/SM86/SM89 GDP prefill without compiling or allocating GPU storage."""
    if not isinstance(caps, Caps):
        raise TypeError("caps must be gdp_prefill_sm8x.Caps")
    inv = FrozenMapping(invocation)
    query = _query_from_caps(caps, inv)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "hyperflare_ampere_ada_recipes.components.gdp_prefill_sm8x:compile_prefill",
                query.to_dict(),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_layout(caps, config)
        return MemoryRequirements(scratch=layout.scratch_specs())

    def materialize(selection, device):
        config = selection.config
        layout = _materialize_layout(caps, config)
        programs = compile_prefill(
            query.to_dict(), TUNING.encode_config(config), device.ordinal
        )
        load_programs(programs)
        return _GdpPrefillSm8xState(query=query, layout=layout, programs=programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=inv,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


def bind(prepared_plan: Plan, **kwargs) -> Binding:
    """Bind caller tensors to a prepared SM8x GDP prefill plan."""
    state = require_prepared(prepared_plan, COMPONENT_ID)
    return state.bind(_plan=prepared_plan, **kwargs)


def run(
    binding: Binding,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    decay_lower_bound: float | None = None,
    max_live_tokens: int | None = None,
    max_live_seqs: int | None = None,
) -> torch.Tensor:
    """Run prepared SM80/SM86/SM89 chunked WY GDP prefill; CUDA-graph capture safe."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be gdp_prefill_sm8x.Binding")
    state = require_prepared(binding.plan, COMPONENT_ID, binding.output.device)
    state._check(binding)
    scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
    state.layout.launched_windows(max_live_tokens, max_live_seqs)
    gdp_prefill_out(
        binding.scratch,
        binding.q,
        binding.k,
        binding.v,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.cu_seqlens,
        binding.initial_state_indices,
        binding.final_state_indices,
        binding.checkpoint_state_indices,
        binding.checkpoint_offsets,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.plan.handle,
        scale_val,
        eps_val,
        lb_val,
        max_live_tokens,
        max_live_seqs,
    )
    return binding.output


def clear_caches() -> None:
    """Clear in-process SM8x GDP prefill kernel caches."""
    _PROLOGUE_CACHE.clear()
    _PREPARE_CACHE.clear()
    _RECURRENCE_CACHE.clear()


__all__ = [
    "BACKEND",
    "Binding",
    "CHUNK_TOKENS",
    "COMPONENT_ID",
    "Caps",
    "GdpPrefillConfig",
    "GdpPrefillQuery",
    "KEY_HEAD_DIM",
    "MAX_HOUSEHOLDER",
    "Plan",
    "RecordLayout",
    "SM80_WINDOW_BYTES_BUDGET",
    "SM86_WINDOW_BYTES_MAX",
    "SM86_WINDOW_BYTES_MIN",
    "SM89_WINDOW_BYTES_BUDGET",
    "STAGE_CHOICES",
    "TUNING",
    "VALUE_HEAD_DIM",
    "V_SPLIT_CHOICES",
    "bind",
    "clear_caches",
    "compile_prefill",
    "compile_prefill_kernels",
    "default_window_tiles",
    "gdp_prefill_out",
    "invocation_from_tensors",
    "l2_window_bytes_budget",
    "plan",
    "recurrence_shared_bytes",
    "run",
    "run_prefill",
    "tiles_capacity",
    "validate_shared_memory",
]
