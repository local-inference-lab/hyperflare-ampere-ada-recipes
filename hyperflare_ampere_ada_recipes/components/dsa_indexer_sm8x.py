# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 DeepSeek Sparse Attention (DSA) Lightning Indexer.

Provides:
- ``Sm80PagedSupertileKernel``: Ampere/Ada BF16 Tensor Core CuTe DSL paged
  supertile scorer that unpacks FP8 E4M3FN queries and planar paged FP8 keys
  through ``fp8_sw.fp8x4_e4m3_to_bfloat2x2_sm8x`` and writes logits in the
  tiled layout consumed by ``b12x.attention.dsa_indexer.tiled_topk``.
- Triton FP8 query/weight and index-key quantizers using software FP8
  conversion (``fp8_sw.f32_to_e4m3fn_u8``) on SM80/SM86 and native
  ``tl.float8e4nv`` on SM89.
- ``PreparedSparseIndexer``: session-managed, CUDA-graph-safe wrapper matching
  the Mistral 5 backbone and MTP drafter indexer contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches,
    compile_only_launches_enabled,
    load_programs,
    register_native_triton_jit,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    dtype_nbytes,
    materialize_scratch_view,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.dsa_indexer.tiled_topk import (
    merge_tiled_topk_candidates,
    run_tiled_topk,
)
from b12x.preparation import (
    MemoryRequirements,
    PreparedCall,
    custom_plan,
    make_fixed_contract,
)
from b12x.preparation.types import plan_from_handle, require_prepared
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

from .fp8_sw import (
    f32_to_e4m3fn_u8,
    fp8x4_e4m3_to_bfloat2x2_sm8x,
    uses_software_fp8,
)

INDEX_HEAD_DIM = 128
PAGE_SIZE = 64
SCALE_BYTES = 4
INDEX_ROW_BYTES = INDEX_HEAD_DIM + SCALE_BYTES
TILE_BLOCK_Q = 32
TILE_BLOCK_K = 512
DEFAULT_AMAX_FLOOR = 1e-10
_FP8_E4M3_MAX = 448.0
_PAGES_PER_CTA = 4
# Keep default supertile tile_logits scratch bounded to 64 MiB for 24 GiB SM86 GPUs.
_DEFAULT_TILE_LOGITS_BYTES_BUDGET = 64 << 20
_DEFAULT_MAX_SUPERTILE_K = 65536

COMPONENT_ID = "attention.dsa_indexer_sm8x"

_SCORER_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_SCORER_CACHE)


# ---------------------------------------------------------------------------
# Triton FP8 query/weight and index-key quantizers (SM80/SM86 software, SM89 native)
# ---------------------------------------------------------------------------


@triton.jit
def quantize_dsa_queries_and_weights_kernel(
    q_ptr,
    raw_w_ptr,
    q_fp8_u8_ptr,
    w_out_ptr,
    q_row_stride: tl.constexpr,
    raw_w_row_stride: tl.constexpr,
    WEIGHTS_SCALE: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTWARE_FP8: tl.constexpr = False,
):
    """Quantize DSA query heads to FP8 E4M3FN with upward power-of-two scale folded into weights."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    q_off = row * q_row_stride + head * HEAD_DIM + cols
    x = tl.load(q_ptr + q_off).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    clamped = tl.clamp(x * inv, -448.0, 448.0)
    if SOFTWARE_FP8:
        q_u8 = f32_to_e4m3fn_u8(clamped)
    else:
        q_u8 = clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    dst_off = (row * HEADS + head) * HEAD_DIM + cols
    tl.store(q_fp8_u8_ptr + dst_off, q_u8)

    raw_w = tl.load(raw_w_ptr + row * raw_w_row_stride + head).to(tl.float32)
    tl.store(w_out_ptr + row * HEADS + head, raw_w * (scale * WEIGHTS_SCALE))


@triton.jit(do_not_specialize=["total_slots"])
def norm_and_write_dsa_index_keys_kernel(
    k_raw_ptr,
    weight_ptr,
    bias_ptr,
    slots_ptr,
    cache_u8_ptr,
    total_slots,
    k_row_stride: tl.constexpr,
    cache_page_stride: tl.constexpr,
    EPS: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    APPLY_NORM: tl.constexpr = True,
    SOFTWARE_FP8: tl.constexpr = False,
):
    """Optionally LayerNorm, FP8-quantize, and write DSA keys into planar paged storage."""
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    cols = tl.arange(0, HEAD_DIM)
    x = tl.load(k_raw_ptr + row * k_row_stride + cols).to(tl.float32)
    if APPLY_NORM:
        mean = tl.sum(x, axis=0) / HEAD_DIM
        centered = x - mean
        var = tl.sum(centered * centered, axis=0) / HEAD_DIM
        inv_std = tl.rsqrt(var + EPS)
        w = tl.load(weight_ptr + cols).to(tl.float32)
        b = tl.load(bias_ptr + cols).to(tl.float32)
        # Round through BF16 after LayerNorm to match reference LayerNorm precision.
        x = (centered * inv_std * w + b).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x), axis=0), AMAX_FLOOR)
    scale = amax / 448.0
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    clamped = tl.clamp(x * inv, -448.0, 448.0)
    if SOFTWARE_FP8:
        k_u8 = f32_to_e4m3fn_u8(clamped)
    else:
        k_u8 = clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    page = slot // PAGE_TOKENS
    off = slot - page * PAGE_TOKENS
    page_base = cache_u8_ptr + page * cache_page_stride
    tl.store(page_base + off * HEAD_DIM + cols, k_u8)
    scale_ptr = (page_base + PAGE_TOKENS * HEAD_DIM + off * 4).to(
        tl.pointer_type(tl.float32)
    )
    tl.store(scale_ptr, scale)


register_native_triton_jit(
    quantize_dsa_queries_and_weights_kernel,
    norm_and_write_dsa_index_keys_kernel,
)


def quantize_dsa_queries_and_weights(
    q_raw: torch.Tensor,
    raw_weights: torch.Tensor,
    q_fp8: torch.Tensor,
    query_weights: torch.Tensor,
    *,
    weights_scale: float = 1.0,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
    num_warps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 DSA queries to FP8 E4M3FN and fold scales into query weights."""
    tokens, heads, head_dim = map(int, q_fp8.shape)
    if head_dim != INDEX_HEAD_DIM:
        raise ValueError(f"DSA indexer requires head_dim={INDEX_HEAD_DIM}, got {head_dim}")
    q_2d = q_raw.reshape(tokens, heads * head_dim)
    software_fp8 = uses_software_fp8(q_fp8.device)
    quantize_dsa_queries_and_weights_kernel[(tokens, heads)](
        q_2d,
        raw_weights,
        q_fp8.view(torch.uint8),
        query_weights,
        q_row_stride=int(q_2d.stride(0)),
        raw_w_row_stride=int(raw_weights.stride(0)),
        WEIGHTS_SCALE=float(weights_scale),
        AMAX_FLOOR=float(amax_floor),
        HEADS=heads,
        HEAD_DIM=head_dim,
        SOFTWARE_FP8=software_fp8,
        num_warps=num_warps,
    )
    return q_fp8, query_weights


def norm_and_write_dsa_index_keys(
    k_raw: torch.Tensor,
    slots: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
    page_size: int = PAGE_SIZE,
    num_warps: int = 2,
) -> torch.Tensor:
    """Apply optional LayerNorm, FP8-quantize keys, and write planar index cache pages."""
    tokens = int(k_raw.shape[0])
    if page_size != PAGE_SIZE:
        raise ValueError(f"DSA index cache requires page_size={PAGE_SIZE}, got {page_size}")
    apply_norm = weight is not None and bias is not None
    if (weight is None) != (bias is None):
        raise ValueError("weight and bias must be supplied together or both omitted")
    w_arg = k_raw if weight is None else weight
    b_arg = k_raw if bias is None else bias
    software_fp8 = uses_software_fp8(index_k_cache.device)
    total_slots = int(index_k_cache.shape[0]) * page_size
    norm_and_write_dsa_index_keys_kernel[(tokens,)](
        k_raw,
        w_arg,
        b_arg,
        slots,
        index_k_cache,
        total_slots,
        k_row_stride=int(k_raw.stride(0)),
        cache_page_stride=int(index_k_cache.stride(0)),
        EPS=float(eps),
        AMAX_FLOOR=float(amax_floor),
        HEAD_DIM=INDEX_HEAD_DIM,
        PAGE_TOKENS=page_size,
        APPLY_NORM=apply_norm,
        SOFTWARE_FP8=software_fp8,
        num_warps=num_warps,
    )
    return index_k_cache


# ---------------------------------------------------------------------------
# SM80/SM86/SM89 BF16 Tensor Core paged supertile scorer
# ---------------------------------------------------------------------------


class Sm80PagedSupertileKernel:
    """SM80/SM86/SM89 BF16 Tensor Core paged DSA indexer scorer feeding ``tiled_topk``."""

    def __init__(
        self,
        num_heads: int,
        tile_block_q: int = TILE_BLOCK_Q,
        tile_block_k: int = TILE_BLOCK_K,
        shared_pt: bool = True,
    ) -> None:
        self.num_heads = int(num_heads)
        self.tile_block_q = int(tile_block_q)
        self.tile_block_k = int(tile_block_k)
        self.shared_pt = bool(shared_pt)
        self.tile_q = 16 if self.shared_pt else 1

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        k_quant_bytes: cute.Tensor,
        k_scales: cute.Tensor,
        real_page_table: cute.Tensor,
        seqlens_per_query: cute.Tensor,
        active_width,
        source_page_offset: Int32,
        output_width_tokens: Int32,
        tile_logits: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = q_bytes.shape[0]
        num_pages = output_width_tokens // Int32(PAGE_SIZE)
        grid_y = (num_pages + Int32(_PAGES_PER_CTA - 1)) // Int32(_PAGES_PER_CTA)
        q_blocks = (rows + Int32(self.tile_q - 1)) // Int32(self.tile_q)
        self.kernel(
            q_bytes,
            weights,
            k_quant_bytes,
            k_scales,
            real_page_table,
            seqlens_per_query,
            active_width,
            source_page_offset,
            output_width_tokens,
            num_pages,
            grid_y,
            tile_logits,
        ).launch(grid=(q_blocks, grid_y, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _store_logit(
        self,
        tile_logits: cute.Tensor,
        q_row: Int32,
        local_page: Int32,
        k_in_page: Int32,
        num_k_tiles: Int32,
        val: Float32,
    ):
        local_k = local_page * Int32(PAGE_SIZE) + k_in_page
        q_tile = q_row // Int32(self.tile_block_q)
        q_local = q_row - q_tile * Int32(self.tile_block_q)
        k_tile = local_k // Int32(self.tile_block_k)
        k_local = local_k - k_tile * Int32(self.tile_block_k)
        tile_size = Int64(self.tile_block_q * self.tile_block_k)
        out_idx = (
            Int64(q_tile) * Int64(num_k_tiles) * tile_size
            + Int64(q_local) * Int64(self.tile_block_k)
            + Int64(k_tile) * tile_size
            + Int64(k_local)
        )
        tile_logits[out_idx] = val

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        k_quant_bytes: cute.Tensor,
        k_scales: cute.Tensor,
        real_page_table: cute.Tensor,
        seqlens_per_query: cute.Tensor,
        active_width,
        source_page_offset: Int32,
        output_width_tokens: Int32,
        num_pages: Int32,
        grid_y: Int32,
        tile_logits: cute.Tensor,
    ):
        q_block, bid_y, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        q_block = Int32(q_block)
        bid_y = Int32(bid_y)
        tid = Int32(tid)

        max_pages = Int32(real_page_table.shape[1])
        first_global_page = source_page_offset + bid_y
        has_work = (bid_y < num_pages) and (first_global_page < max_pages)
        live_width = Int32(0)
        if cutlass.const_expr(active_width is not None):
            live_width = Int32(active_width[Int32(0)])
            has_work = has_work and (first_global_page * Int32(PAGE_SIZE) < live_width)

        if has_work:
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            gid = lane >> Int32(2)
            t4 = lane & Int32(3)

            rows = Int32(q_bytes.shape[0])
            q_base = q_block * Int32(self.tile_q)
            num_k_tiles = output_width_tokens // Int32(self.tile_block_k)

            # Static SMEM: 16 KiB K + 8 KiB double-buffered Q + 256 B K-scales + 64 B seq = 24.3 KiB
            # (4 CTAs/SM on SM86/SM89).
            allocator = cutlass.memory.SmemAllocator()
            smem_k = allocator.allocate_tensor(
                Uint32, cute.make_layout((64, 64)), byte_alignment=16
            )
            smem_q = allocator.allocate_tensor(
                Uint32, cute.make_layout((2, 16, 64)), byte_alignment=16
            )
            smem_ks = allocator.allocate_tensor(
                Float32, cute.make_layout((64,)), byte_alignment=16
            )
            smem_seq = allocator.allocate_tensor(
                Int32, cute.make_layout((16,)), byte_alignment=16
            )

            if tid < Int32(16):
                qr = q_base + tid
                if cutlass.const_expr(self.tile_q == 1):
                    smem_seq[tid] = (
                        Int32(seqlens_per_query[q_base])
                        if tid == Int32(0)
                        else Int32(0)
                    )
                else:
                    smem_seq[tid] = (
                        Int32(seqlens_per_query[qr]) if qr < rows else Int32(0)
                    )
            cute.arch.sync_threads()

            max_seq = Int32(0)
            for qi in cutlass.range_constexpr(self.tile_q):
                s_i = smem_seq[Int32(qi)]
                if s_i > max_seq:
                    max_seq = s_i

            smem_k_base = shared_ptr_to_u32(smem_k.iterator)
            smem_q_base = shared_ptr_to_u32(smem_q.iterator)
            k_base_ptr = Int64(k_quant_bytes.iterator.toint())
            k_page_stride = Int64(k_quant_bytes.stride[0])
            k_tok_stride = Int64(k_quant_bytes.stride[1])
            q_base_ptr = Int64(q_bytes.iterator.toint())
            q_row_stride = Int64(q_bytes.stride[0])
            q_head_stride = Int64(q_bytes.stride[1])

            k_warp_base = warp * Int32(16)
            ldm_q_row = lane & Int32(15)
            ldm_q_row_base = smem_q_base + ldm_q_row * Int32(256)
            ldm_q_half = lane >> Int32(4)
            ldm_q_swz = ldm_q_row & Int32(7)

            ldm_k_row = (
                k_warp_base + ((lane >> Int32(4)) * Int32(8)) + (lane & Int32(7))
            )
            ldm_k_row_base = smem_k_base + ldm_k_row * Int32(256)
            ldm_k_half = (lane >> Int32(3)) & Int32(1)
            ldm_k_swz = ldm_k_row & Int32(7)

            pt_row = Int32(0) if cutlass.const_expr(self.shared_pt) else q_base
            qr0 = q_base + gid
            qr1 = q_base + gid + Int32(8)
            qr0_valid = (gid < Int32(self.tile_q)) and (qr0 < rows)
            qr1_valid = (self.tile_q > 8) and (qr1 < rows)
            neg_inf = Float32(-float("inf"))
            zero = Float32(0.0)

            for p in cutlass.range(_PAGES_PER_CTA, unroll=1):
                local_page = bid_y + Int32(p) * grid_y
                global_page = source_page_offset + local_page
                global_token_base = global_page * Int32(PAGE_SIZE)
                page_in_range = (local_page < num_pages) and (global_page < max_pages)
                if cutlass.const_expr(active_width is not None):
                    page_in_range = page_in_range and (global_token_base < live_width)

                if page_in_range:
                    phys_page = Int32(real_page_table[pt_row, global_page])

                    if global_token_base >= max_seq or phys_page < Int32(0):
                        if cutlass.const_expr(self.tile_q == 1):
                            if tid < Int32(64):
                                self._store_logit(
                                    tile_logits,
                                    q_base,
                                    local_page,
                                    tid,
                                    num_k_tiles,
                                    neg_inf,
                                )
                        else:
                            for it in cutlass.range_constexpr(8):
                                idx = Int32(it * 128) + tid
                                qi = idx >> Int32(6)
                                ki = idx & Int32(63)
                                qr = q_base + qi
                                if qr < rows:
                                    self._store_logit(
                                        tile_logits,
                                        qr,
                                        local_page,
                                        ki,
                                        num_k_tiles,
                                        neg_inf,
                                    )
                    else:
                        if tid < Int32(64):
                            smem_ks[tid] = Float32(k_scales[phys_page, tid])

                        k_page_addr = k_base_ptr + Int64(phys_page) * k_page_stride
                        for c in cutlass.range_constexpr(4):
                            chunk_id = Int32(c * 128) + tid
                            k_tok = chunk_id >> Int32(3)
                            d_chunk = chunk_id & Int32(7)
                            g_addr = (
                                k_page_addr
                                + Int64(k_tok) * k_tok_stride
                                + Int64(d_chunk * Int32(16))
                            )
                            x0, x1, x2, x3 = ld_global_nc_v4_u32(g_addr)
                            y00, y01 = fp8x4_e4m3_to_bfloat2x2_sm8x(x0)
                            y10, y11 = fp8x4_e4m3_to_bfloat2x2_sm8x(x1)
                            y20, y21 = fp8x4_e4m3_to_bfloat2x2_sm8x(x2)
                            y30, y31 = fp8x4_e4m3_to_bfloat2x2_sm8x(x3)
                            k_swz = k_tok & Int32(7)
                            c0 = (d_chunk * Int32(2)) ^ k_swz
                            c1 = (d_chunk * Int32(2) + Int32(1)) ^ k_swz
                            row_base = smem_k_base + k_tok * Int32(256)
                            st_shared_v4_u32(
                                row_base + c0 * Int32(16), y00, y01, y10, y11
                            )
                            st_shared_v4_u32(
                                row_base + c1 * Int32(16), y20, y21, y30, y31
                            )

                        acc0_0 = Float32(0.0)
                        acc0_1 = Float32(0.0)
                        acc0_2 = Float32(0.0)
                        acc0_3 = Float32(0.0)
                        acc1_0 = Float32(0.0)
                        acc1_1 = Float32(0.0)
                        acc1_2 = Float32(0.0)
                        acc1_3 = Float32(0.0)

                        qi_load = tid >> Int32(3)
                        d_chunk_load = tid & Int32(7)
                        q_swz = qi_load & Int32(7)
                        qc0 = (d_chunk_load * Int32(2)) ^ q_swz
                        qc1 = (d_chunk_load * Int32(2) + Int32(1)) ^ q_swz
                        q_row_smem = smem_q_base + qi_load * Int32(256)
                        qr_load = q_base + qi_load
                        q_load_valid = (qi_load < Int32(self.tile_q)) and (
                            qr_load < rows
                        )
                        q_row_gmem = (
                            q_base_ptr
                            + Int64(qr_load) * q_row_stride
                            + Int64(d_chunk_load * Int32(16))
                        )

                        for h in cutlass.range(self.num_heads, unroll=1):
                            q_buf_off = (h & Int32(1)) * Int32(4096)
                            q_row_cur = q_row_smem + q_buf_off
                            if q_load_valid:
                                q_addr = q_row_gmem + Int64(h) * q_head_stride
                                qx0, qx1, qx2, qx3 = ld_global_nc_v4_u32(q_addr)
                                qy00, qy01 = fp8x4_e4m3_to_bfloat2x2_sm8x(qx0)
                                qy10, qy11 = fp8x4_e4m3_to_bfloat2x2_sm8x(qx1)
                                qy20, qy21 = fp8x4_e4m3_to_bfloat2x2_sm8x(qx2)
                                qy30, qy31 = fp8x4_e4m3_to_bfloat2x2_sm8x(qx3)
                                st_shared_v4_u32(
                                    q_row_cur + qc0 * Int32(16),
                                    qy00,
                                    qy01,
                                    qy10,
                                    qy11,
                                )
                                st_shared_v4_u32(
                                    q_row_cur + qc1 * Int32(16),
                                    qy20,
                                    qy21,
                                    qy30,
                                    qy31,
                                )
                            else:
                                st_shared_v4_u32(
                                    q_row_cur + qc0 * Int32(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                st_shared_v4_u32(
                                    q_row_cur + qc1 * Int32(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )

                            cute.arch.sync_threads()

                            d0_0 = Float32(0.0)
                            d0_1 = Float32(0.0)
                            d0_2 = Float32(0.0)
                            d0_3 = Float32(0.0)
                            d1_0 = Float32(0.0)
                            d1_1 = Float32(0.0)
                            d1_2 = Float32(0.0)
                            d1_3 = Float32(0.0)
                            q_ldm_cur = ldm_q_row_base + q_buf_off
                            for k16 in cutlass.range_constexpr(8):
                                q_chunk = (Int32(k16 * 2) + ldm_q_half) ^ ldm_q_swz
                                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                                    q_ldm_cur + q_chunk * Int32(16)
                                )
                                k_chunk = (Int32(k16 * 2) + ldm_k_half) ^ ldm_k_swz
                                b0_0, b0_1, b1_0, b1_1 = ldmatrix_m8n8x4_b16(
                                    ldm_k_row_base + k_chunk * Int32(16)
                                )
                                d0_0, d0_1, d0_2, d0_3 = bf16_mma_m16n8k16_f32(
                                    d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1
                                )
                                d1_0, d1_1, d1_2, d1_3 = bf16_mma_m16n8k16_f32(
                                    d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1
                                )

                            w0 = Float32(weights[qr0, h]) if qr0_valid else zero
                            w1 = Float32(weights[qr1, h]) if qr1_valid else zero
                            if d0_0 > zero:
                                acc0_0 = acc0_0 + w0 * d0_0
                            if d0_1 > zero:
                                acc0_1 = acc0_1 + w0 * d0_1
                            if d0_2 > zero:
                                acc0_2 = acc0_2 + w1 * d0_2
                            if d0_3 > zero:
                                acc0_3 = acc0_3 + w1 * d0_3
                            if d1_0 > zero:
                                acc1_0 = acc1_0 + w0 * d1_0
                            if d1_1 > zero:
                                acc1_1 = acc1_1 + w0 * d1_1
                            if d1_2 > zero:
                                acc1_2 = acc1_2 + w1 * d1_2
                            if d1_3 > zero:
                                acc1_3 = acc1_3 + w1 * d1_3

                        k0 = k_warp_base + t4 * Int32(2)
                        k1 = k0 + Int32(1)
                        k2 = k0 + Int32(8)
                        k3 = k1 + Int32(8)
                        ks0 = smem_ks[k0]
                        ks1 = smem_ks[k1]
                        ks2 = smem_ks[k2]
                        ks3 = smem_ks[k3]

                        if qr0_valid:
                            seq0 = smem_seq[gid]
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k0,
                                num_k_tiles,
                                acc0_0 * ks0
                                if (global_token_base + k0) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k1,
                                num_k_tiles,
                                acc0_1 * ks1
                                if (global_token_base + k1) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k2,
                                num_k_tiles,
                                acc1_0 * ks2
                                if (global_token_base + k2) < seq0
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr0,
                                local_page,
                                k3,
                                num_k_tiles,
                                acc1_1 * ks3
                                if (global_token_base + k3) < seq0
                                else neg_inf,
                            )

                        if qr1_valid:
                            seq1 = smem_seq[gid + Int32(8)]
                            self._store_logit(
                                tile_logits,
                                qr1,
                                local_page,
                                k0,
                                num_k_tiles,
                                acc0_2 * ks0
                                if (global_token_base + k0) < seq1
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr1,
                                local_page,
                                k1,
                                num_k_tiles,
                                acc0_3 * ks1
                                if (global_token_base + k1) < seq1
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr1,
                                local_page,
                                k2,
                                num_k_tiles,
                                acc1_2 * ks2
                                if (global_token_base + k2) < seq1
                                else neg_inf,
                            )
                            self._store_logit(
                                tile_logits,
                                qr1,
                                local_page,
                                k3,
                                num_k_tiles,
                                acc1_3 * ks3
                                if (global_token_base + k3) < seq1
                                else neg_inf,
                            )
                        cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Cache splitting, scratch planning, compilation, and runtime execution
# ---------------------------------------------------------------------------


def split_index_k_cache_views(
    index_k_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split planar ``[pages, 64 * 132]`` uint8 index cache into FP8 bytes and FP32 scales."""
    if index_k_cache.ndim != 2 or index_k_cache.dtype != torch.uint8:
        raise ValueError(
            "index_k_cache must be uint8 [pages, page_size * (128 + 4)], "
            f"got {index_k_cache.dtype} {tuple(index_k_cache.shape)}"
        )
    if index_k_cache.stride(-1) != 1:
        raise ValueError(
            f"index_k_cache must have unit inner stride, got {index_k_cache.stride()}"
        )
    expected_cols = PAGE_SIZE * INDEX_ROW_BYTES
    if int(index_k_cache.shape[1]) < expected_cols:
        raise ValueError(
            f"index_k_cache row width must be at least {expected_cols}, got {index_k_cache.shape[1]}"
        )
    num_pages = int(index_k_cache.shape[0])
    data_bytes = PAGE_SIZE * INDEX_HEAD_DIM
    k_quant_bytes = index_k_cache.narrow(1, 0, data_bytes).view(
        num_pages, PAGE_SIZE, INDEX_HEAD_DIM
    )
    k_scales = (
        index_k_cache.narrow(1, data_bytes, PAGE_SIZE * SCALE_BYTES)
        .view(num_pages, PAGE_SIZE, SCALE_BYTES)
        .view(torch.float32)
        .squeeze(-1)
    )
    return k_quant_bytes, k_scales


def _to_kernel_tensor(
    tensor: torch.Tensor,
    dtype: type[cutlass.Numeric],
    *,
    assumed_align: int = 16,
    dynamic_1d: bool = False,
) -> cute.Tensor:
    min_dynamic_ndim = 1 if dynamic_1d else 2
    if tensor.device.type == "meta" or (
        compile_only_launches_enabled() and hasattr(tensor, "fake_mode")
    ):
        leading_dim = next((i for i, s in enumerate(tensor.stride()) if s == 1), None)
        if leading_dim is not None and tensor.ndim >= min_dynamic_ndim:
            shape = tuple(cute.sym_int(32) for _ in tensor.shape)
            strides = tuple(
                0 if int(s) == 0 else (1 if i == leading_dim else cute.sym_int(64))
                for i, s in enumerate(tensor.stride())
            )
        else:
            shape, strides = tuple(tensor.shape), tuple(tensor.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=assumed_align)
    cute_tensor = from_dlpack(tensor, assumed_align=assumed_align)
    cute_tensor.element_type = dtype
    leading_dim = next((i for i, s in enumerate(tensor.stride()) if s == 1), None)
    if leading_dim is not None and tensor.ndim >= min_dynamic_ndim:
        cute_tensor = cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)
    return cute_tensor


def _resolve_supertile_tokens(
    *,
    q_rows: int,
    max_pages: int,
    requested_supertile_k: int = 0,
) -> int:
    max_tokens = max(PAGE_SIZE, int(max_pages) * PAGE_SIZE)
    aligned_max = ((max_tokens + TILE_BLOCK_K - 1) // TILE_BLOCK_K) * TILE_BLOCK_K
    if int(requested_supertile_k) > 0:
        req = ((int(requested_supertile_k) + TILE_BLOCK_K - 1) // TILE_BLOCK_K) * TILE_BLOCK_K
        return max(TILE_BLOCK_K, min(aligned_max, req))
    num_q_tiles = (int(q_rows) + TILE_BLOCK_Q - 1) // TILE_BLOCK_Q
    bytes_per_k_tile = num_q_tiles * TILE_BLOCK_Q * TILE_BLOCK_K * 4
    budget_k_tiles = max(1, _DEFAULT_TILE_LOGITS_BYTES_BUDGET // bytes_per_k_tile)
    budget_tokens = min(_DEFAULT_MAX_SUPERTILE_K, budget_k_tiles * TILE_BLOCK_K)
    return max(TILE_BLOCK_K, min(aligned_max, budget_tokens))


@dataclass(frozen=True)
class _Sm8xIndexerLayout:
    q_rows: int
    num_heads: int
    max_pages: int
    topk: int
    shared_pt: bool
    has_active_width: bool
    output_physical_slots: bool
    supertile_tokens: int
    supertile_pages: int
    supertile_k_tiles: int
    num_chunks: int
    tile_logits_elems: int
    offsets: Mapping[str, int]
    total_bytes: int

    @classmethod
    def build(
        cls,
        *,
        q_rows: int,
        num_heads: int,
        max_pages: int,
        topk: int,
        shared_pt: bool,
        has_active_width: bool,
        output_physical_slots: bool,
        requested_supertile_k: int = 0,
    ) -> _Sm8xIndexerLayout:
        supertile_tokens = _resolve_supertile_tokens(
            q_rows=q_rows,
            max_pages=max_pages,
            requested_supertile_k=requested_supertile_k,
        )
        supertile_pages = max(1, supertile_tokens // PAGE_SIZE)
        supertile_k_tiles = supertile_tokens // TILE_BLOCK_K
        num_chunks = max(1, (int(max_pages) + supertile_pages - 1) // supertile_pages)
        num_q_tiles = (int(q_rows) + TILE_BLOCK_Q - 1) // TILE_BLOCK_Q
        tile_logits_elems = num_q_tiles * supertile_k_tiles * TILE_BLOCK_Q * TILE_BLOCK_K

        regions: list[tuple[str, int, torch.dtype]] = [
            ("tile_logits", tile_logits_elems, torch.float32),
            ("scratch_values", int(q_rows) * int(topk), torch.float32),
        ]
        if num_chunks > 1 and output_physical_slots:
            regions.append(("carry_values", int(q_rows) * int(topk), torch.float32))
            regions.append(("carry_indices", int(q_rows) * int(topk), torch.int32))
        offsets: dict[str, int] = {}
        cursor = 0
        for name, elems, dtype in regions:
            cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
            offsets[name] = cursor
            cursor += elems * dtype_nbytes(dtype)
        return cls(
            q_rows=int(q_rows),
            num_heads=int(num_heads),
            max_pages=int(max_pages),
            topk=int(topk),
            shared_pt=bool(shared_pt),
            has_active_width=bool(has_active_width),
            output_physical_slots=bool(output_physical_slots),
            supertile_tokens=supertile_tokens,
            supertile_pages=supertile_pages,
            supertile_k_tiles=supertile_k_tiles,
            num_chunks=num_chunks,
            tile_logits_elems=tile_logits_elems,
            offsets=offsets,
            total_bytes=cursor,
        )

    def scratch_specs(self, device: torch.device):
        return (scratch_buffer_spec(COMPONENT_ID, nbytes=self.total_bytes, device=device),)

    def views(self, scratch: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out["tile_logits"], _ = materialize_scratch_view(
            scratch,
            offset_bytes=self.offsets["tile_logits"],
            shape=(self.tile_logits_elems,),
            dtype=torch.float32,
        )
        out["scratch_values"], _ = materialize_scratch_view(
            scratch,
            offset_bytes=self.offsets["scratch_values"],
            shape=(self.q_rows, self.topk),
            dtype=torch.float32,
        )
        if "carry_values" in self.offsets:
            out["carry_values"], _ = materialize_scratch_view(
                scratch,
                offset_bytes=self.offsets["carry_values"],
                shape=(self.q_rows, self.topk),
                dtype=torch.float32,
            )
            out["carry_indices"], _ = materialize_scratch_view(
                scratch,
                offset_bytes=self.offsets["carry_indices"],
                shape=(self.q_rows, self.topk),
                dtype=torch.int32,
            )
        return out


def _compile_or_get_scorer(
    *,
    ordinal: int,
    num_heads: int,
    shared_pt: bool,
    has_active_width: bool,
    tile_block_q: int = TILE_BLOCK_Q,
    tile_block_k: int = TILE_BLOCK_K,
):
    key = (
        int(ordinal),
        int(num_heads),
        bool(shared_pt),
        bool(has_active_width),
        int(tile_block_q),
        int(tile_block_k),
    )
    cached = _SCORER_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = Sm80PagedSupertileKernel(
        num_heads=num_heads,
        tile_block_q=tile_block_q,
        tile_block_k=tile_block_k,
        shared_pt=shared_pt,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)

    q_fake = make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int(32), cute.sym_int(32), cute.sym_int(32)),
        (cute.sym_int(64), cute.sym_int(64), 1),
        assumed_align=16,
    )
    w_fake = make_fake_tensor(
        cutlass.Float32,
        (cute.sym_int(32), cute.sym_int(32)),
        (cute.sym_int(64), 1),
        assumed_align=4,
    )
    kq_fake = make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int(32), cute.sym_int(32), cute.sym_int(32)),
        (cute.sym_int(64), cute.sym_int(64), 1),
        assumed_align=16,
    )
    ks_fake = make_fake_tensor(
        cutlass.Float32,
        (cute.sym_int(32), cute.sym_int(32)),
        (cute.sym_int(64), 1),
        assumed_align=4,
    )
    pt_fake = make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(32), cute.sym_int(32)),
        (cute.sym_int(64), 1),
        assumed_align=4,
    )
    seq_fake = make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(32),),
        (1,),
        assumed_align=4,
    )
    aw_fake = (
        make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
        if has_active_width
        else None
    )
    logits_fake = make_fake_tensor(
        cutlass.Float32,
        (cute.sym_int(32),),
        (1,),
        assumed_align=4,
    )
    compiled = b12x_compile(
        kernel,
        q_fake,
        w_fake,
        kq_fake,
        ks_fake,
        pt_fake,
        seq_fake,
        aw_fake,
        Int32(0),
        Int32(tile_block_k),
        logits_fake,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "attention.dsa_indexer_sm8x.supertile",
            1,
            (num_heads, shared_pt, has_active_width, tile_block_q, tile_block_k),
        ),
    )
    _SCORER_CACHE[key] = compiled
    return compiled


def run_sm80_paged_supertile_logits(
    *,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    real_page_table: torch.Tensor,
    seqlens_per_query: torch.Tensor,
    tile_logits: torch.Tensor,
    source_page_offset: int,
    output_width_tokens: int,
    active_width: torch.Tensor | None = None,
    tile_block_q: int = TILE_BLOCK_Q,
    tile_block_k: int = TILE_BLOCK_K,
    launcher=None,
) -> torch.Tensor:
    """Launch ``Sm80PagedSupertileKernel`` to score one supertile into ``tile_logits``."""
    k_quant_bytes, k_scales = split_index_k_cache_views(index_k_cache)
    shared_pt = int(real_page_table.shape[0]) == 1 or int(real_page_table.stride(0)) == 0
    pt_view = real_page_table[:1] if shared_pt else real_page_table
    if launcher is None:
        ordinal = 0 if q_fp8.device.index is None else int(q_fp8.device.index)
        launcher = _compile_or_get_scorer(
            ordinal=ordinal,
            num_heads=int(q_fp8.shape[1]),
            shared_pt=shared_pt,
            has_active_width=active_width is not None,
            tile_block_q=tile_block_q,
            tile_block_k=tile_block_k,
        )
    args = (
        _to_kernel_tensor(q_fp8.view(torch.uint8), cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(weights, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(k_quant_bytes, cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(k_scales, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(pt_view, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(seqlens_per_query, cutlass.Int32, assumed_align=4, dynamic_1d=True),
        None
        if active_width is None
        else _to_kernel_tensor(active_width, cutlass.Int32, assumed_align=4),
        Int32(int(source_page_offset)),
        Int32(int(output_width_tokens)),
        _to_kernel_tensor(tile_logits, cutlass.Float32, assumed_align=4, dynamic_1d=True),
        current_cuda_stream(),
    )
    run_compiled(launcher, args)
    return tile_logits


def run_sm8x_paged_indexer(
    *,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    output_indices: torch.Tensor,
    output_scores: torch.Tensor | None = None,
    active_width: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    layout: _Sm8xIndexerLayout | None = None,
    scorer_launcher=None,
    tiled_launchers: Mapping[tuple[object, ...], object] | None = None,
    tiled_launcher_sink: dict[tuple[object, ...], object] | None = None,
    output_physical_slots: bool = False,
    supertile_k: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run SM8x paged supertile scoring followed by ``run_tiled_topk`` selection."""
    q_rows = int(q_fp8.shape[0])
    num_heads = int(q_fp8.shape[1])
    max_pages = int(page_table.shape[1])
    topk = int(output_indices.shape[1])
    shared_pt = int(page_table.shape[0]) == 1 or int(page_table.stride(0)) == 0

    if layout is None:
        layout = _Sm8xIndexerLayout.build(
            q_rows=q_rows,
            num_heads=num_heads,
            max_pages=max_pages,
            topk=topk,
            shared_pt=shared_pt,
            has_active_width=active_width is not None,
            output_physical_slots=output_physical_slots,
            requested_supertile_k=supertile_k,
        )
    if scratch is None:
        scratch = torch.empty(layout.total_bytes, dtype=torch.uint8, device=q_fp8.device)
    views = layout.views(scratch)
    tile_logits = views["tile_logits"]
    write_final_values = output_scores is not None
    final_values = output_scores if output_scores is not None else views["scratch_values"]
    final_indices = output_indices
    has_separate_carry = layout.num_chunks > 1 and layout.output_physical_slots

    for chunk_idx in range(layout.num_chunks):
        page_begin = chunk_idx * layout.supertile_pages
        chunk_pages = min(layout.supertile_pages, max_pages - page_begin)
        chunk_width_tokens = chunk_pages * PAGE_SIZE
        chunk_start_token = page_begin * PAGE_SIZE

        run_sm80_paged_supertile_logits(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=page_table,
            seqlens_per_query=cache_lengths,
            tile_logits=tile_logits,
            source_page_offset=page_begin,
            output_width_tokens=layout.supertile_tokens,
            active_width=active_width,
            tile_block_q=TILE_BLOCK_Q,
            tile_block_k=TILE_BLOCK_K,
            launcher=scorer_launcher,
        )

        is_first = chunk_idx == 0
        is_last = chunk_idx == layout.num_chunks - 1
        if layout.num_chunks == 1:
            carry_values = None
            carry_indices = None
            out_values = final_values
            out_indices = final_indices
            in_place_carry = False
        elif not has_separate_carry:
            carry_values = None if is_first else final_values
            carry_indices = None if is_first else final_indices
            out_values = final_values
            out_indices = final_indices
            in_place_carry = not is_first
        else:
            carry_v = views["carry_values"]
            carry_i = views["carry_indices"]
            carry_values = None if is_first else carry_v
            carry_indices = None if is_first else carry_i
            out_values = final_values if is_last else carry_v
            out_indices = final_indices if is_last else carry_i
            in_place_carry = (not is_first) and (not is_last)

        run_tiled_topk(
            tile_logits=tile_logits,
            k_start=None,
            lengths=cache_lengths,
            topk=topk,
            block_q=TILE_BLOCK_Q,
            block_k=TILE_BLOCK_K,
            output_values=out_values,
            output_indices=out_indices,
            num_k_tiles=layout.supertile_k_tiles,
            input_index_offset=chunk_start_token,
            input_extent=chunk_width_tokens,
            output_index_offset=chunk_start_token,
            zero_row_start=True,
            carry_values=carry_values,
            carry_indices=carry_indices,
            is_first=is_first,
            output_page_table=(
                page_table if (is_last and layout.output_physical_slots) else None
            ),
            output_page_size=PAGE_SIZE,
            write_values=not is_last or write_final_values,
            in_place_carry=in_place_carry,
            launcher=tiled_launchers,
            launcher_sink=tiled_launcher_sink,
        )

    return final_indices, output_scores


# ---------------------------------------------------------------------------
# PreparationSession integration and PreparedSparseIndexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sm8xIndexerQuery:
    q_rows: int
    num_heads: int
    max_pages: int
    topk: int
    shared_pt: bool
    has_active_width: bool
    has_scores: bool
    output_physical_slots: bool
    supertile_k: int


_SM8X_INDEXER_CONTRACT = make_fixed_contract(
    component_id=COMPONENT_ID,
    query_type=_Sm8xIndexerQuery,
    backend="cutedsl",
)


@dataclass(frozen=True)
class _Sm8xIndexerState:
    layout: _Sm8xIndexerLayout
    scorer_launcher: object
    tiled_launchers: dict[tuple[object, ...], object]


@program_cache(scope="preparation")
def compile_sm8x_indexer(query: _Sm8xIndexerQuery, ordinal: int) -> _Sm8xIndexerState:
    """Compile SM8x supertile scorer and all required ``run_tiled_topk`` launchers."""
    layout = _Sm8xIndexerLayout.build(
        q_rows=query.q_rows,
        num_heads=query.num_heads,
        max_pages=query.max_pages,
        topk=query.topk,
        shared_pt=query.shared_pt,
        has_active_width=query.has_active_width,
        output_physical_slots=query.output_physical_slots,
        requested_supertile_k=query.supertile_k,
    )
    with torch.cuda.device(ordinal):
        scorer = _compile_or_get_scorer(
            ordinal=ordinal,
            num_heads=query.num_heads,
            shared_pt=query.shared_pt,
            has_active_width=query.has_active_width,
        )
        tiled_launchers: dict[tuple[object, ...], object] = {}
        # Compile the exact run_tiled_topk variants used by this layout under compile_only_launches.
        meta = torch.device("meta")
        tile_logits = torch.empty((layout.tile_logits_elems,), dtype=torch.float32, device=meta)
        lengths = torch.empty((layout.q_rows,), dtype=torch.int32, device=meta)
        out_indices = torch.empty((layout.q_rows, layout.topk), dtype=torch.int32, device=meta)
        out_values = torch.empty((layout.q_rows, layout.topk), dtype=torch.float32, device=meta)
        page_table = (
            torch.empty((1, layout.max_pages), dtype=torch.int32, device=meta).expand(
                layout.q_rows, layout.max_pages
            )
            if layout.shared_pt
            else torch.empty((layout.q_rows, layout.max_pages), dtype=torch.int32, device=meta)
        )
        has_separate_carry = layout.num_chunks > 1 and layout.output_physical_slots
        carry_v = (
            torch.empty((layout.q_rows, layout.topk), dtype=torch.float32, device=meta)
            if has_separate_carry
            else out_values
        )
        carry_i = (
            torch.empty((layout.q_rows, layout.topk), dtype=torch.int32, device=meta)
            if has_separate_carry
            else out_indices
        )
        with compile_only_launches():
            for chunk_idx in range(layout.num_chunks):
                page_begin = chunk_idx * layout.supertile_pages
                chunk_pages = min(layout.supertile_pages, layout.max_pages - page_begin)
                chunk_width_tokens = chunk_pages * PAGE_SIZE
                chunk_start_token = page_begin * PAGE_SIZE
                is_first = chunk_idx == 0
                is_last = chunk_idx == layout.num_chunks - 1
                if layout.num_chunks == 1:
                    cv = ci = None
                    ov, oi = out_values, out_indices
                    in_place = False
                elif not has_separate_carry:
                    cv = None if is_first else out_values
                    ci = None if is_first else out_indices
                    ov, oi = out_values, out_indices
                    in_place = not is_first
                else:
                    cv = None if is_first else carry_v
                    ci = None if is_first else carry_i
                    ov = out_values if is_last else carry_v
                    oi = out_indices if is_last else carry_i
                    in_place = (not is_first) and (not is_last)
                run_tiled_topk(
                    tile_logits=tile_logits,
                    k_start=None,
                    lengths=lengths,
                    topk=layout.topk,
                    block_q=TILE_BLOCK_Q,
                    block_k=TILE_BLOCK_K,
                    output_values=ov,
                    output_indices=oi,
                    num_k_tiles=layout.supertile_k_tiles,
                    input_index_offset=chunk_start_token,
                    input_extent=chunk_width_tokens,
                    output_index_offset=chunk_start_token,
                    zero_row_start=True,
                    carry_values=cv,
                    carry_indices=ci,
                    is_first=is_first,
                    output_page_table=(
                        page_table if (is_last and layout.output_physical_slots) else None
                    ),
                    output_page_size=PAGE_SIZE,
                    write_values=not is_last or query.has_scores,
                    in_place_carry=in_place,
                    launcher_sink=tiled_launchers,
                )
    state = _Sm8xIndexerState(
        layout=layout,
        scorer_launcher=scorer,
        tiled_launchers=tiled_launchers,
    )
    attach_programs(state, scorer, *tiled_launchers.values())
    return state


@torch.library.custom_op(
    "flare_sm8x::sparse_indexer",
    mutates_args=("output", "scores", "scratch"),
)
def _select_sm8x(
    query: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    active: torch.Tensor | None,
    output: torch.Tensor,
    scores: torch.Tensor | None,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    p = plan_from_handle(handle)
    state = require_prepared(p, COMPONENT_ID, query.device)
    run_sm8x_paged_indexer(
        q_fp8=query,
        weights=weights,
        index_k_cache=cache,
        page_table=pages,
        cache_lengths=lengths,
        output_indices=output,
        output_scores=scores,
        active_width=active,
        scratch=scratch,
        layout=state.layout,
        scorer_launcher=state.scorer_launcher,
        tiled_launchers=state.tiled_launchers,
        output_physical_slots=state.layout.output_physical_slots,
    )


@_select_sm8x.register_fake
def _fake_select_sm8x(
    query, weights, cache, pages, lengths, active, output, scores, scratch, handle
) -> None:
    pass


class PreparedSparseIndexer:
    """SM80/SM86/SM89 prepared FP8 DSA sparse indexer with shared scratch.

    Matches the constructor, ``rebind_cache``, ``functional``, and ``__call__``
    contract used by Mistral 5's backbone attention and MTP drafter.
    """

    def __init__(
        self,
        query: torch.Tensor,
        weights: torch.Tensor,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        active_width: torch.Tensor | None,
        output: torch.Tensor,
        *,
        caps,
        session,
        name: str,
        workspace,
        scores: torch.Tensor | None = None,
    ) -> None:
        if query.ndim != 3 or int(query.shape[2]) != INDEX_HEAD_DIM:
            raise ValueError(
                f"PreparedSparseIndexer query must be [rows, heads, {INDEX_HEAD_DIM}], "
                f"got {tuple(query.shape)}"
            )
        if query.dtype != torch.float8_e4m3fn:
            raise TypeError(f"PreparedSparseIndexer query must be float8_e4m3fn, got {query.dtype}")
        if weights.dtype != torch.float32 or tuple(weights.shape) != tuple(query.shape[:2]):
            raise ValueError(
                f"PreparedSparseIndexer weights must be float32 {tuple(query.shape[:2])}, "
                f"got {weights.dtype} {tuple(weights.shape)}"
            )
        if output.dtype != torch.int32 or output.ndim != 2 or int(output.shape[0]) != int(query.shape[0]):
            raise ValueError(
                f"PreparedSparseIndexer output must be int32 [{query.shape[0]}, topk], "
                f"got {output.dtype} {tuple(output.shape)}"
            )
        if scores is not None and (
            scores.dtype != torch.float32 or tuple(scores.shape) != tuple(output.shape)
        ):
            raise ValueError(
                f"PreparedSparseIndexer scores must be float32 {tuple(output.shape)}, "
                f"got {scores.dtype} {tuple(scores.shape)}"
            )
        page_size = int(getattr(caps, "page_size", PAGE_SIZE))
        if page_size != PAGE_SIZE:
            raise ValueError(
                f"PreparedSparseIndexer requires page_size={PAGE_SIZE}, got {page_size}"
            )

        self.inputs: dict[str, torch.Tensor | None] = {
            "q_fp8": query,
            "query_weights": weights,
            "index_k_cache": cache,
            "page_table": page_table,
            "cache_lengths": lengths,
            "active_width": active_width,
            "output_indices": output,
            "output_scores": scores,
        }
        self.output = output
        self.scores = scores
        self.scratch: torch.Tensor | None = None
        self._state: _Sm8xIndexerState | None = None

        shared_pt = int(page_table.shape[0]) == 1 or int(page_table.stride(0)) == 0
        output_physical_slots = str(getattr(caps, "output_index_space", "logical")) == "physical"
        supertile_k = int(getattr(caps, "supertile_k", 0) or 0)
        q_spec = _Sm8xIndexerQuery(
            q_rows=int(query.shape[0]),
            num_heads=int(query.shape[1]),
            max_pages=int(page_table.shape[1]),
            topk=int(output.shape[1]),
            shared_pt=shared_pt,
            has_active_width=active_width is not None,
            has_scores=scores is not None,
            output_physical_slots=output_physical_slots,
            supertile_k=supertile_k,
        )
        device = query.device

        def _memory(_config, _dev):
            layout = _Sm8xIndexerLayout.build(
                q_rows=q_spec.q_rows,
                num_heads=q_spec.num_heads,
                max_pages=q_spec.max_pages,
                topk=q_spec.topk,
                shared_pt=q_spec.shared_pt,
                has_active_width=q_spec.has_active_width,
                output_physical_slots=q_spec.output_physical_slots,
                requested_supertile_k=q_spec.supertile_k,
            )
            return MemoryRequirements(scratch=layout.scratch_specs(device))

        def _materialize(_selection, dev):
            state = compile_sm8x_indexer(q_spec, dev.ordinal)
            load_programs(state.scorer_launcher)
            load_programs(state.tiled_launchers)
            return state

        self.plan = custom_plan(
            contract=_SM8X_INDEXER_CONTRACT,
            query=q_spec,
            compile_jobs=lambda _config, dev: (
                CompileJob.create(
                    "hyperflare_ampere_ada_recipes.components.dsa_indexer_sm8x:compile_sm8x_indexer",
                    q_spec,
                    dev.ordinal,
                ),
            ),
            memory_requirements=_memory,
            materialize=_materialize,
            device=device,
        )

        if session is not None:
            declaration = self.inputs

            def _prepare_call(state: _Sm8xIndexerState):
                storage = planned_scratch(state.layout.scratch_specs(device), workspace)
                # Warm up on zero-length synthetic rows so preparation never touches live cache pages.
                zero_lengths = torch.zeros_like(lengths)
                out_tmp = torch.empty_like(output)
                scores_tmp = None if scores is None else torch.empty_like(scores)
                return PreparedCall(
                    run=lambda: run_sm8x_paged_indexer(
                        q_fp8=declaration["q_fp8"],
                        weights=declaration["query_weights"],
                        index_k_cache=declaration["index_k_cache"],
                        page_table=declaration["page_table"],
                        cache_lengths=zero_lengths,
                        output_indices=out_tmp,
                        output_scores=scores_tmp,
                        active_width=declaration["active_width"],
                        scratch=storage,
                        layout=state.layout,
                        scorer_launcher=state.scorer_launcher,
                        tiled_launchers=state.tiled_launchers,
                        output_physical_slots=state.layout.output_physical_slots,
                    ),
                    output=out_tmp,
                    owners=prime_owners(workspace, storage, (zero_lengths, out_tmp, scores_tmp)),
                )

            declare(session, (self.plan.request(name=name, prepare_call=_prepare_call),))

            def _finalize():
                if self.output is None:
                    return
                self._state = require_prepared(self.plan, COMPONENT_ID, device)
                self.scratch = planned_scratch(self.plan.scratch_specs(), workspace)

            self._finalize = _finalize
            register_finalizer(session, _finalize, workspace=workspace)
        else:
            ordinal = 0 if device.index is None else int(device.index)
            self._state = compile_sm8x_indexer(q_spec, ordinal)
            load_programs(self._state.scorer_launcher)
            load_programs(self._state.tiled_launchers)
            self.scratch = planned_scratch(self._state.layout.scratch_specs(device), workspace)
            self._finalize = None

    def rebind_cache(self, cache: torch.Tensor) -> None:
        """Bind a replacement index cache before capture; its page count is a runtime bound."""
        self.inputs["index_k_cache"] = cache
        if self._finalize is not None:
            self._finalize()

    def functional(self, *, session) -> PreparedSparseIndexer:
        assert self.output is not None
        self.output_layout = (
            tuple(self.output.shape),
            tuple(self.output.stride()),
            self.output.dtype,
        )
        self.score_layout = (
            None
            if self.scores is None
            else (
                tuple(self.scores.shape),
                tuple(self.scores.stride()),
                self.scores.dtype,
            )
        )
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self) -> None:
        self.scratch_layout = tuple(
            (tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs()
        )
        self.inputs = {"index_k_cache": self.inputs["index_k_cache"]}
        self.output = self.scores = self.scratch = self._state = self._finalize = None

    def __call__(
        self,
        query: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        page_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        active_width: torch.Tensor | None = None,
        *,
        cache: torch.Tensor | None = None,
    ):
        if self.output is not None:
            if self._state is None:
                raise RuntimeError("PreparedSparseIndexer must be finalized before execution")
            assert self.scratch is not None
            run_sm8x_paged_indexer(
                q_fp8=self.inputs["q_fp8"],
                weights=self.inputs["query_weights"],
                index_k_cache=self.inputs["index_k_cache"] if cache is None else cache,
                page_table=self.inputs["page_table"],
                cache_lengths=self.inputs["cache_lengths"],
                output_indices=self.output,
                output_scores=self.scores,
                active_width=self.inputs["active_width"],
                scratch=self.scratch,
                layout=self._state.layout,
                scorer_launcher=self._state.scorer_launcher,
                tiled_launchers=self._state.tiled_launchers,
                output_physical_slots=self._state.layout.output_physical_slots,
            )
            return self.output if self.scores is None else (self.output, self.scores)

        assert query is not None and weights is not None and page_table is not None and lengths is not None
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        scores = (
            None
            if self.score_layout is None
            else torch.empty_strided(
                self.score_layout[0],
                self.score_layout[1],
                dtype=self.score_layout[2],
                device=query.device,
            )
        )
        (scratch,) = (
            torch.empty(s_shape, dtype=s_dtype, device=query.device)
            for s_shape, s_dtype in self.scratch_layout
        )
        _select_sm8x(
            query,
            weights,
            self.inputs["index_k_cache"] if cache is None else cache,
            page_table,
            lengths,
            active_width,
            output,
            scores,
            scratch,
            self.plan.handle,
        )
        return output if scores is None else (output, scores)


def clear_caches() -> None:
    """Clear in-process SM8x DSA indexer scorer caches."""
    _SCORER_CACHE.clear()


__all__ = [
    "COMPONENT_ID",
    "DEFAULT_AMAX_FLOOR",
    "INDEX_HEAD_DIM",
    "INDEX_ROW_BYTES",
    "PAGE_SIZE",
    "PreparedSparseIndexer",
    "SCALE_BYTES",
    "Sm80PagedSupertileKernel",
    "TILE_BLOCK_K",
    "TILE_BLOCK_Q",
    "clear_caches",
    "compile_sm8x_indexer",
    "merge_tiled_topk_candidates",
    "norm_and_write_dsa_index_keys",
    "norm_and_write_dsa_index_keys_kernel",
    "quantize_dsa_queries_and_weights",
    "quantize_dsa_queries_and_weights_kernel",
    "run_sm80_paged_supertile_logits",
    "run_sm8x_paged_indexer",
    "run_tiled_topk",
    "split_index_k_cache_views",
]
