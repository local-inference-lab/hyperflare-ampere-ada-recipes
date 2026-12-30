# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone ExLlamaV3 (MUL1) weights and CUDA-graph-safe operators for SM80/SM86/SM89.

Provides shared EXL3 MUL1 validation helpers and composable operators backed by
stock ``b12x`` W4A16 ``trellis_t256`` kernels, standalone CuTe DSL Hadamard-128
transforms (``.hadamard``), and single-/two-kernel Ampere/Ada small-M kernels
(``.exl3_small_m_gemv``, ``.exl3_small_m_moe``):

- ``EXL3TrellisWeight`` / ``TrellisProjection``: dense EXL3 linear projections.
  Dispatches ``M <= 16`` MUL1 shapes to ``.exl3_small_m_gemv``, large-M MUL1
  shapes (``M >= 128``) to ``.exl3_dequant_gemm`` + FP16-accumulating cuBLAS,
  and intermediate shapes to ``b12x.gemm.trellis_linear`` with direct
  mixed-dtype ``.hadamard.had_r_128`` pre/post rotations and pre-allocated
  session-pool rotation scratch so zero temporary allocations happen during
  CUDA graph capture.
- ``EXL3EmbeddingWeight`` / ``PreparedEXL3Embedding``: 4-bit row-table EXL3
  embedding lookup with fused 256-point FWHT and sign vectors.
- ``EXL3RoutedExpertsWeight`` / ``PreparedEXL3RoutedExperts`` and
  ``EXL3SwiGLURoutedExpertsWeight`` / ``PreparedEXL3SwiGLURoutedExperts``:
  uniform-bitrate routed EXL3 MoE execution using the 2-kernel fused small-M
  path for ``T <= 16`` on SM80/SM86/SM89, ``.exl3_1bit_grouped_gemm``
  (``BM=32``, 1..6 bpw on SM86/SM89 and 1-bit on SM80) or ``b12x`` W4A16
  grouped GEMMs + Hadamard-128 pipeline otherwise.
- ``EXL3MixedRateRoutedExpertsWeight`` / ``PreparedEXL3MixedRateRoutedExperts``:
  per-expert mixed-bitrate (MCKP) clamped-ReLU^2 routed EXL3 MoE execution
  grouped into bitrate buckets with Triton route remapping and optional
  hoisted Hadamard transforms for prefill.

Scratch pools, split-K barrier lock buffers, and small-M reduction counters are
scoped to ``PreparationSession`` and partitioned by ``(device, workspace)`` so
concurrent streams never alias mutable barrier state and session teardown
releases all GPU scratch buffers.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any
import weakref

import torch
import triton
import triton.language as tl

from b12x.preparation import PreparationSession, PreparedCall
from ignition.preparation.persistent import active_core_storage
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare, register_finalizer

from .exl3_metadata import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    EXL3_MUL1_SENTINEL,
    _exl3_bits_from_tile_i16,
    _exl3_half_bits,
    _normalize_exl3_bits,
    exl3_bits_from_shape as _exl3_bits_from_shape,
    is_exl3_quantization,
    validate_mul1_sentinel_value as _validate_mul1_sentinel_value,
)

_LOCK_ELEMENTS = 262_144
_SMALL_M_MOE_FALLBACK_CHUNK_TOKENS = 128
_MAX_SMALL_M_MOE_TOKENS = 16
_DEQUANT_GEMM_MIN_TOKENS = 128
_DEQUANT_GEMM_MAX_WEIGHT_ELEMS = 48_000_000


def _noop_hadamard_128(
    inp: torch.Tensor,
    out: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    del inp, out, pre_scale, post_scale, scale


def _stock_b12x_supports_trellis_bits(bits: int | float) -> bool:
    """Return True when the installed b12x W4A16 backend supports ``bits``."""
    from b12x.moe._shared.trellis_codebooks import TRELLIS256_BITS

    canonical = _normalize_exl3_bits(bits, allowed=EXL3_DENSE_BITS)
    return any(
        type(v) is type(canonical) and v == canonical for v in TRELLIS256_BITS
    )


def retained_storage_context():
    """Return a context routing retained mutable allocations outside any active transient pool."""
    storage = active_core_storage()
    return nullcontext() if storage is None else storage.retained_storage()


def exl3_bits_from_trellis(
    trellis: torch.Tensor | tuple[int, ...],
    *,
    name: str = "trellis",
    allowed: tuple[int | float, ...] = EXL3_EXPERT_BITS,
) -> int | float:
    """Decode canonical EXL3 bitrate from a ``[K//16, N//16, 16*bits]`` int16 trellis shape."""
    shape = (
        tuple(trellis.shape) if isinstance(trellis, torch.Tensor) else tuple(trellis)
    )
    return _exl3_bits_from_shape(shape, name=name, allowed=allowed)


def validate_mul1_sentinel(value: torch.Tensor | int, *, name: str = "mul1") -> None:
    """Reject any EXL3 tensor or integer whose codebook sentinel does not equal MUL1 ``0x83DCD12D``."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{name}: expected scalar .mul1 sentinel, got shape {tuple(value.shape)}"
            )
        if value.dtype not in (torch.int32, torch.uint32, torch.int64):
            raise TypeError(
                f"{name}: expected int32/uint32 .mul1 sentinel, got {value.dtype}"
            )
        raw = int(value.item())
    else:
        raw = value
    _validate_mul1_sentinel_value(raw, name=name)


# ---------------------------------------------------------------------------
# Session-scoped device helpers and per-stream/workspace scratch pools
# ---------------------------------------------------------------------------


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if device.type == "cuda":
        return int(torch.cuda.current_device())
    return -1


class _TrellisStreamPool:
    """Fixed-address shared scratch, split-K locks, and small-M counters for dense EXL3 projections."""

    def __init__(self, device: torch.device, *, locks: torch.Tensor) -> None:
        self.device = device
        self.locks = locks
        self._sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self._c_tmp_elems = max(
            self._required_c_tmp_elements(size_n=262_144, route_slots=64),
            64 * self._sms * 4 * 256,
        )
        with retained_storage_context():
            self.c_tmp = torch.empty(
                (self._c_tmp_elems,), dtype=torch.float32, device=device
            )
        self._in_elems = 0
        self._out_elems = 0
        self._f16_in_elems = 0
        self._f16_out_elems = 0
        self._small_m_partials_elems = 0
        self._small_m_counters_elems = 0
        self._dequant_f16_elems = 0
        self._staging_elems_by_dtype: dict[torch.dtype, int] = {}
        self.input_f16: torch.Tensor | None = None
        self.rotated_f16: torch.Tensor | None = None
        self.gemm_output: torch.Tensor | None = None
        self.output_f16: torch.Tensor | None = None
        self.small_m_partials: torch.Tensor | None = None
        self.small_m_counters: torch.Tensor | None = None
        self.dequant_f16: torch.Tensor | None = None
        self.staging_by_dtype: dict[torch.dtype, torch.Tensor] = {}

    def _required_c_tmp_elements(self, *, size_n: int, route_slots: int) -> int:
        from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements

        return int(
            packed_gemm_scratch_elements(
                size_n=size_n,
                route_slots=route_slots,
                moe_block_size=64,
                sms=self._sms,
                weight_layout="trellis_t256",
            )
        )

    def reserve(
        self,
        in_elems: int,
        out_elems: int,
        staging_elems: int = 0,
        *,
        staging_dtype: torch.dtype = torch.bfloat16,
        size_n: int = 0,
        route_slots: int = 0,
        needs_f16_io: bool = False,
        small_m_partials_elems: int = 0,
        small_m_counters_elems: int = 0,
        dequant_f16_elems: int = 0,
    ) -> None:
        if in_elems > self._in_elems:
            self._in_elems = in_elems
        if out_elems > self._out_elems:
            self._out_elems = out_elems
        if needs_f16_io:
            if in_elems > self._f16_in_elems:
                self._f16_in_elems = in_elems
            if out_elems > self._f16_out_elems:
                self._f16_out_elems = out_elems
        if small_m_partials_elems > self._small_m_partials_elems:
            self._small_m_partials_elems = int(small_m_partials_elems)
        if small_m_counters_elems > self._small_m_counters_elems:
            self._small_m_counters_elems = int(small_m_counters_elems)
        if dequant_f16_elems > self._dequant_f16_elems:
            self._dequant_f16_elems = int(dequant_f16_elems)
        if staging_elems > 0:
            prev = self._staging_elems_by_dtype.get(staging_dtype, 0)
            if staging_elems > prev:
                self._staging_elems_by_dtype[staging_dtype] = staging_elems
        if size_n > 0 and route_slots > 0:
            needed = self._required_c_tmp_elements(
                size_n=size_n, route_slots=route_slots
            )
            if needed > self._c_tmp_elems:
                raise RuntimeError(
                    f"_TrellisStreamPool c_tmp capacity {self._c_tmp_elems} < required {needed}; "
                    "cannot reallocate after TrellisProjection plans capture c_tmp"
                )

    def staging_for(self, dtype: torch.dtype) -> torch.Tensor | None:
        return self.staging_by_dtype.get(dtype)

    def ensure_allocated(self) -> None:
        from .exl3_small_m_gemv import small_m_counters_bucket

        with retained_storage_context():
            if self._f16_in_elems > 0 and (
                self.input_f16 is None or self.input_f16.numel() < self._f16_in_elems
            ):
                self.input_f16 = torch.empty(
                    (self._f16_in_elems,), dtype=torch.float16, device=self.device
                )
            if self._in_elems > 0 and (
                self.rotated_f16 is None or self.rotated_f16.numel() < self._in_elems
            ):
                self.rotated_f16 = torch.empty(
                    (self._in_elems,), dtype=torch.float16, device=self.device
                )
            if self._out_elems > 0 and (
                self.gemm_output is None or self.gemm_output.numel() < self._out_elems
            ):
                self.gemm_output = torch.empty(
                    (self._out_elems,), dtype=torch.float16, device=self.device
                )
            if self._f16_out_elems > 0 and (
                self.output_f16 is None or self.output_f16.numel() < self._f16_out_elems
            ):
                self.output_f16 = torch.empty(
                    (self._f16_out_elems,), dtype=torch.float16, device=self.device
                )
            if self._small_m_partials_elems > 0:
                if self.c_tmp.numel() >= self._small_m_partials_elems:
                    self.small_m_partials = self.c_tmp
                elif (
                    self.small_m_partials is None
                    or self.small_m_partials.numel() < self._small_m_partials_elems
                ):
                    self.small_m_partials = torch.empty(
                        (self._small_m_partials_elems,),
                        dtype=torch.float32,
                        device=self.device,
                    )
            if self._small_m_counters_elems > 0:
                bucket = small_m_counters_bucket(self._small_m_counters_elems)
                if (
                    self.small_m_counters is None
                    or self.small_m_counters.numel() < bucket
                ):
                    self.small_m_counters = torch.zeros(
                        (bucket,), dtype=torch.uint32, device=self.device
                    )
            if self._dequant_f16_elems > 0 and (
                self.dequant_f16 is None
                or self.dequant_f16.numel() < self._dequant_f16_elems
            ):
                self.dequant_f16 = torch.empty(
                    (self._dequant_f16_elems,),
                    dtype=torch.float16,
                    device=self.device,
                )
            for dtype, elems in self._staging_elems_by_dtype.items():
                buf = self.staging_by_dtype.get(dtype)
                if elems > 0 and (buf is None or buf.numel() < elems):
                    self.staging_by_dtype[dtype] = torch.empty(
                        (elems,), dtype=dtype, device=self.device
                    )


class _EXL3MoEStreamPool:
    """Fixed-address shared scratch, split-K locks, and small-M counters for EXL3 routed MoE layers."""

    def __init__(
        self,
        device: torch.device,
        *,
        locks: torch.Tensor,
        shared_c_tmp_getter=None,
    ) -> None:
        self.device = device
        self.locks = locks
        self._shared_c_tmp_getter = shared_c_tmp_getter
        self._sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self._max_c_tmp_elems = 0
        self.c_tmp: torch.Tensor | None = None
        self._max_small_m_counters = 0
        self.small_m_counters: torch.Tensor | None = None
        self._max_w13_counters = 0
        self.w13_counters: torch.Tensor | None = None
        self._max_tk = 0
        self._max_in_elems = 0
        self._max_inter_elems = 0
        self._max_experts = 0
        self._max_packed_slots = 0
        self._max_blocks = 0
        self._needs_w1_up_out = False
        self.pre_in: torch.Tensor | None = None
        self.w1_out: torch.Tensor | None = None
        self.w1_up_out: torch.Tensor | None = None
        self.w2_in: torch.Tensor | None = None
        self.w2_out: torch.Tensor | None = None
        self.ones_w: torch.Tensor | None = None
        self.packed_route_indices: torch.Tensor | None = None
        self.block_expert_ids: torch.Tensor | None = None
        self.packed_route_count: torch.Tensor | None = None
        self.expert_offsets: torch.Tensor | None = None
        self.expert_counts: torch.Tensor | None = None
        self.bucket_ids: torch.Tensor | None = None
        self.bucket_weights: torch.Tensor | None = None
        self.packed_ids: torch.Tensor | None = None
        self._max_batched_tk = 0
        self._max_batched_counts = 0
        self.batched_bucket_ids: torch.Tensor | None = None
        self.batched_bucket_weights: torch.Tensor | None = None
        self.batched_bucket_counts: torch.Tensor | None = None
        self.batched_bucket_out_by_dtype: dict[torch.dtype, torch.Tensor] = {}
        self._max_batched_bucket_out_by_dtype: dict[torch.dtype, int] = {}
        self.bucket_out_by_dtype: dict[torch.dtype, torch.Tensor] = {}
        self._max_bucket_out_by_dtype: dict[torch.dtype, int] = {}
        self._max_bucket_accum_elems = 0
        self.bucket_accum_f32: torch.Tensor | None = None
        self._bucket_route_slots: dict[int, int] = {}
        self._bucket_route_blocks: dict[int, int] = {}
        self.bucket_route_indices: dict[int, torch.Tensor] = {}
        self.bucket_expert_ids: dict[int, torch.Tensor] = {}
        self.bucket_route_count: dict[int, torch.Tensor] = {}

    def reserve_mixed_rate(
        self,
        *,
        tk: int,
        out_elems: int = 0,
        out_dtype: torch.dtype | None = None,
        accum_f32_elems: int = 0,
        batched_buckets: int = 0,
        batched_tokens: int = 0,
        batched_out_elems: int = 0,
    ) -> None:
        self._max_tk = max(self._max_tk, tk)
        if out_elems > 0 and out_dtype is not None:
            prev = self._max_bucket_out_by_dtype.get(out_dtype, 0)
            if out_elems > prev:
                self._max_bucket_out_by_dtype[out_dtype] = out_elems
        if accum_f32_elems > self._max_bucket_accum_elems:
            self._max_bucket_accum_elems = accum_f32_elems
        if batched_buckets > 0 and batched_tokens > 0:
            self._max_batched_tk = max(self._max_batched_tk, batched_buckets * tk)
            self._max_batched_counts = max(
                self._max_batched_counts, batched_buckets * batched_tokens
            )
            if batched_out_elems > 0 and out_dtype is not None:
                prev_b = self._max_batched_bucket_out_by_dtype.get(out_dtype, 0)
                if batched_out_elems > prev_b:
                    self._max_batched_bucket_out_by_dtype[out_dtype] = batched_out_elems

    def reserve_bucket_routes(
        self, bucket_idx: int, *, max_blocks: int, moe_block_size: int
    ) -> None:
        slots = max_blocks * moe_block_size
        if slots > self._bucket_route_slots.get(bucket_idx, 0):
            self._bucket_route_slots[bucket_idx] = slots
        if max_blocks > self._bucket_route_blocks.get(bucket_idx, 0):
            self._bucket_route_blocks[bucket_idx] = max_blocks

    def reserve(
        self,
        *,
        tk: int,
        hidden: int,
        inter: int,
        num_experts: int,
        moe_block_size: int,
        small_m_c_tmp_elems: int = 0,
        small_m_counters_slots: int = 0,
        w13_counters_slots: int = 0,
        needs_w1_up_out: bool = False,
    ) -> int:
        from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements

        # Worst-case route blocks for pack_topk_routes_by_expert:
        # at most min(num_experts, tk) + tk // moe_block_size blocks, padded safely.
        max_blocks = ((tk + num_experts * (moe_block_size - 1)) // moe_block_size) + 1
        max_blocks = max(max_blocks, 16)
        packed_slots = max_blocks * moe_block_size
        gemm_c_tmp = int(
            packed_gemm_scratch_elements(
                size_n=max(hidden, inter),
                route_slots=packed_slots,
                moe_block_size=moe_block_size,
                sms=self._sms,
                weight_layout="trellis_t256",
            )
        )
        self._max_c_tmp_elems = max(
            self._max_c_tmp_elems, gemm_c_tmp, int(small_m_c_tmp_elems)
        )
        self._max_small_m_counters = max(
            self._max_small_m_counters, int(small_m_counters_slots)
        )
        self._max_w13_counters = max(
            self._max_w13_counters, int(w13_counters_slots)
        )
        if needs_w1_up_out:
            self._needs_w1_up_out = True
        self._max_tk = max(self._max_tk, tk)
        self._max_in_elems = max(self._max_in_elems, tk * hidden)
        self._max_inter_elems = max(self._max_inter_elems, tk * inter)
        self._max_experts = max(self._max_experts, num_experts)
        self._max_packed_slots = max(self._max_packed_slots, packed_slots)
        self._max_blocks = max(self._max_blocks, max_blocks)
        return max_blocks

    def ensure_remap_allocated(self) -> None:
        """Allocate route-remap scratch buffers needed during Triton specialization."""
        with retained_storage_context():
            if self._max_tk > 0 and (
                self.bucket_ids is None or self.bucket_ids.numel() < self._max_tk
            ):
                self.bucket_ids = torch.empty(
                    (self._max_tk,), dtype=torch.int32, device=self.device
                )
                self.bucket_weights = torch.empty(
                    (self._max_tk,), dtype=torch.float32, device=self.device
                )
            if self._max_tk > 0 and (
                self.packed_ids is None or self.packed_ids.numel() < self._max_tk
            ):
                self.packed_ids = torch.empty(
                    (self._max_tk,), dtype=torch.int32, device=self.device
                )
            for dtype, elems in self._max_bucket_out_by_dtype.items():
                cur = self.bucket_out_by_dtype.get(dtype)
                if cur is None or cur.numel() < elems:
                    self.bucket_out_by_dtype[dtype] = torch.empty(
                        (elems,), dtype=dtype, device=self.device
                    )
            if self._max_batched_tk > 0 and (
                self.batched_bucket_ids is None
                or self.batched_bucket_ids.numel() < self._max_batched_tk
            ):
                self.batched_bucket_ids = torch.empty(
                    (self._max_batched_tk,), dtype=torch.int32, device=self.device
                )
                self.batched_bucket_weights = torch.empty(
                    (self._max_batched_tk,), dtype=torch.float32, device=self.device
                )
            if self._max_batched_counts > 0 and (
                self.batched_bucket_counts is None
                or self.batched_bucket_counts.numel() < self._max_batched_counts
            ):
                self.batched_bucket_counts = torch.empty(
                    (self._max_batched_counts,), dtype=torch.int32, device=self.device
                )
            for dtype, elems in self._max_batched_bucket_out_by_dtype.items():
                cur = self.batched_bucket_out_by_dtype.get(dtype)
                if cur is None or cur.numel() < elems:
                    self.batched_bucket_out_by_dtype[dtype] = torch.empty(
                        (elems,), dtype=dtype, device=self.device
                    )
            if self._max_bucket_accum_elems > 0 and (
                self.bucket_accum_f32 is None
                or self.bucket_accum_f32.numel() < self._max_bucket_accum_elems
            ):
                self.bucket_accum_f32 = torch.empty(
                    (self._max_bucket_accum_elems,),
                    dtype=torch.float32,
                    device=self.device,
                )

    def ensure_allocated(self) -> None:
        self.ensure_remap_allocated()
        with retained_storage_context():
            if self._max_c_tmp_elems > 0 and (
                self.c_tmp is None or self.c_tmp.numel() < self._max_c_tmp_elems
            ):
                reused = None
                if self._shared_c_tmp_getter is not None:
                    cand = self._shared_c_tmp_getter()
                    if cand is not None and cand.numel() >= self._max_c_tmp_elems:
                        reused = cand
                if reused is not None:
                    self.c_tmp = reused
                else:
                    self.c_tmp = torch.empty(
                        (self._max_c_tmp_elems,),
                        dtype=torch.float32,
                        device=self.device,
                    )
            if self._max_small_m_counters > 0:
                needed = max(1024, self._max_small_m_counters)
                bucket = 1 << (needed - 1).bit_length()
                if (
                    self.small_m_counters is None
                    or self.small_m_counters.numel() < bucket
                ):
                    self.small_m_counters = torch.zeros(
                        (bucket,), dtype=torch.uint32, device=self.device
                    )
            if self._max_w13_counters > 0:
                needed = max(1024, self._max_w13_counters)
                bucket = 1 << (needed - 1).bit_length()
                if self.w13_counters is None or self.w13_counters.numel() < bucket:
                    self.w13_counters = torch.zeros(
                        (bucket,), dtype=torch.uint32, device=self.device
                    )
            if self._max_in_elems > 0 and (
                self.pre_in is None or self.pre_in.numel() < self._max_in_elems
            ):
                self.pre_in = torch.empty(
                    (self._max_in_elems,), dtype=torch.float16, device=self.device
                )
            # pre_in is dead once W1 completes, so w2_out safely aliases pre_in.
            self.w2_out = self.pre_in
            if self._max_inter_elems > 0 and (
                self.w1_out is None or self.w1_out.numel() < self._max_inter_elems
            ):
                self.w1_out = torch.empty(
                    (self._max_inter_elems,), dtype=torch.float16, device=self.device
                )
                self.w2_in = torch.empty(
                    (self._max_inter_elems,), dtype=torch.float16, device=self.device
                )
            if self._needs_w1_up_out and self._max_inter_elems > 0 and (
                self.w1_up_out is None or self.w1_up_out.numel() < self._max_inter_elems
            ):
                self.w1_up_out = torch.empty(
                    (self._max_inter_elems,), dtype=torch.float16, device=self.device
                )
            if self._max_tk > 0 and (
                self.ones_w is None or self.ones_w.numel() < self._max_tk
            ):
                self.ones_w = torch.ones(
                    (self._max_tk,), dtype=torch.float32, device=self.device
                )
            if self._max_packed_slots > 0 and (
                self.packed_route_indices is None
                or self.packed_route_indices.numel() < self._max_packed_slots
            ):
                self.packed_route_indices = torch.empty(
                    (self._max_packed_slots,), dtype=torch.int32, device=self.device
                )
            if self._max_blocks > 0 and (
                self.block_expert_ids is None
                or self.block_expert_ids.numel() < self._max_blocks
            ):
                self.block_expert_ids = torch.empty(
                    (self._max_blocks,), dtype=torch.int32, device=self.device
                )
            if self.packed_route_count is None:
                self.packed_route_count = torch.zeros(
                    (1,), dtype=torch.int32, device=self.device
                )
            for b_idx, slots in self._bucket_route_slots.items():
                cur = self.bucket_route_indices.get(b_idx)
                if cur is None or cur.numel() < slots:
                    self.bucket_route_indices[b_idx] = torch.empty(
                        (slots,), dtype=torch.int32, device=self.device
                    )
            for b_idx, blocks in self._bucket_route_blocks.items():
                cur = self.bucket_expert_ids.get(b_idx)
                if cur is None or cur.numel() < blocks:
                    self.bucket_expert_ids[b_idx] = torch.empty(
                        (blocks,), dtype=torch.int32, device=self.device
                    )
                if b_idx not in self.bucket_route_count:
                    self.bucket_route_count[b_idx] = torch.zeros(
                        (1,), dtype=torch.int32, device=self.device
                    )
            if self._max_experts > 0 and (
                self.expert_counts is None
                or self.expert_counts.numel() < self._max_experts
            ):
                self.expert_counts = torch.empty(
                    (self._max_experts,), dtype=torch.int32, device=self.device
                )
                self.expert_offsets = torch.empty(
                    (self._max_experts + 1,), dtype=torch.int32, device=self.device
                )


class _EXL3SessionState:
    """Session-owned EXL3 helpers, per-stream split-K lock buffers, and scratch pools.

    Retains strong references to keyed ``workspace`` objects for the lifetime of
    the ``PreparationSession`` so Python GC cannot recycle an ``id(workspace)``
    address into another stream's pool. Dropping the session or calling
    ``release()`` frees all Python references cleanly.
    """

    def __init__(self) -> None:
        self._device_shared: dict[int, dict[str, torch.Tensor]] = {}
        self._workspaces: dict[int, object] = {}
        self._stream_locks: dict[tuple[int, int], torch.Tensor] = {}
        self._trellis_pools: dict[tuple[int, int], _TrellisStreamPool] = {}
        self._moe_pools: dict[tuple[int, int], _EXL3MoEStreamPool] = {}
        self._prepared_weights: dict[tuple[int, int], Any] = {}
        self._weight_refs: dict[int, object] = {}
        self._paired_staging: dict[tuple[int, int, torch.dtype], list[torch.Tensor]] = {}

    def _workspace_key(self, workspace: object | None) -> int:
        if workspace is None:
            return 0
        key = id(workspace)
        self._workspaces[key] = workspace
        return key

    def device_shared(self, device: torch.device) -> dict[str, torch.Tensor]:
        idx = _device_index(device)
        state = self._device_shared.get(idx)
        if state is None:
            with retained_storage_context():
                state = {
                    "mul1": torch.tensor(
                        EXL3_MUL1_SENTINEL, dtype=torch.int64, device=device
                    ).to(torch.int32),
                    "dummy_scale": torch.zeros((16,), dtype=torch.int32, device=device),
                    "dummy_scale_u8": torch.zeros(
                        (4,), dtype=torch.uint8, device=device
                    ),
                    "dummy_global_1": torch.ones(
                        (1,), dtype=torch.float32, device=device
                    ),
                }
            self._device_shared[idx] = state
        return state

    def device_global_ones(
        self, device: torch.device, num_experts: int
    ) -> torch.Tensor:
        state = self.device_shared(device)
        key = f"dummy_global_{num_experts}"
        tensor = state.get(key)
        if tensor is None:
            with retained_storage_context():
                tensor = torch.ones((num_experts,), dtype=torch.float32, device=device)
            state[key] = tensor
        return tensor

    def stream_locks(
        self, device: torch.device, workspace: object | None
    ) -> torch.Tensor:
        """Return a split-K barrier lock buffer disjoint across ``(device, workspace)`` streams."""
        key = (_device_index(device), self._workspace_key(workspace))
        locks = self._stream_locks.get(key)
        if locks is None:
            with retained_storage_context():
                locks = torch.zeros(
                    (_LOCK_ELEMENTS,), dtype=torch.int32, device=device
                )
            self._stream_locks[key] = locks
        return locks

    def trellis_pool(
        self, device: torch.device, workspace: object | None
    ) -> _TrellisStreamPool:
        ws_key = self._workspace_key(workspace)
        key = (_device_index(device), ws_key)
        pool = self._trellis_pools.get(key)
        if pool is None:
            locks = self.stream_locks(device, workspace)
            pool = _TrellisStreamPool(device, locks=locks)
            self._trellis_pools[key] = pool
        return pool

    def moe_pool(
        self, device: torch.device, workspace: object | None
    ) -> _EXL3MoEStreamPool:
        ws_key = self._workspace_key(workspace)
        key = (_device_index(device), ws_key)
        pool = self._moe_pools.get(key)
        if pool is None:
            locks = self.stream_locks(device, workspace)

            def _get_shared_c_tmp():
                tp = self._trellis_pools.get(key)
                return None if tp is None else tp.c_tmp

            pool = _EXL3MoEStreamPool(
                device, locks=locks, shared_c_tmp_getter=_get_shared_c_tmp
            )
            self._moe_pools[key] = pool
        return pool

    def prepared_trellis_weight(
        self, weight: EXL3TrellisWeight, *, locks: torch.Tensor
    ):
        """Return a zero-copy ``PreparedTrellis256DenseWeight`` bound to ``locks``."""
        w_key = id(weight)
        self._weight_refs[w_key] = weight
        base_key = (_device_index(weight.device), w_key)
        base_pw = self._prepared_weights.get(base_key)
        if base_pw is None:
            from b12x.gemm import trellis_linear

            shared = self.device_shared(weight.device)
            with retained_storage_context():
                pw = trellis_linear.prepare_weight(
                    weight.trellis,
                    weight.suh,
                    weight.svh,
                    mul1=shared["mul1"],
                    codebook=weight.codebook,
                    params_dtype=torch.float16,
                    dummy_scale=shared["dummy_scale_u8"],
                )
            base_pw = replace(
                pw, workspace=locks, global_scale=shared["dummy_global_1"]
            )
            self._prepared_weights[base_key] = base_pw
            return base_pw
        if base_pw.workspace is locks:
            return base_pw
        return replace(base_pw, workspace=locks)

    def release(self) -> None:
        self._device_shared.clear()
        self._workspaces.clear()
        self._stream_locks.clear()
        self._trellis_pools.clear()
        self._moe_pools.clear()
        self._prepared_weights.clear()
        self._weight_refs.clear()
        self._paired_staging.clear()


_SESSION_STATES: weakref.WeakKeyDictionary[object, _EXL3SessionState] = (
    weakref.WeakKeyDictionary()
)


def _session_state(session: object) -> _EXL3SessionState:
    state = _SESSION_STATES.get(session)
    if state is None:
        state = _EXL3SessionState()
        _SESSION_STATES[session] = state
    return state


def exl3_disposable_tensors(session: Any) -> list[torch.Tensor]:
    """Return every disposable EXL3 scratch tensor owned by ``session``.

    Collects per-stream scratch, split-K barrier lock buffers, route-remap
    scratch, and small-M reduction counters from all ``_TrellisStreamPool`` and
    ``_EXL3MoEStreamPool`` pools attached to ``session``, excluding constant
    pre-initialized buffers such as ``ones_w``. Returns ``[]`` when ``session``
    has no EXL3 pools.
    """
    if session is None:
        return []
    try:
        state = _SESSION_STATES.get(session)
    except TypeError:
        return []
    if state is None:
        return []

    seen: set[int] = set()
    tensors: list[torch.Tensor] = []

    def _add(tensor: torch.Tensor | None) -> None:
        if tensor is None:
            return
        tid = id(tensor)
        if tid not in seen:
            seen.add(tid)
            tensors.append(tensor)

    for locks in state._stream_locks.values():
        _add(locks)

    for pool in state._trellis_pools.values():
        _add(pool.locks)
        _add(pool.c_tmp)
        _add(pool.input_f16)
        _add(pool.rotated_f16)
        _add(pool.gemm_output)
        _add(pool.output_f16)
        _add(pool.small_m_partials)
        _add(pool.small_m_counters)
        _add(getattr(pool, "dequant_f16", None))
        for buf in pool.staging_by_dtype.values():
            _add(buf)

    for pool in state._moe_pools.values():
        _add(pool.locks)
        _add(pool.c_tmp)
        _add(pool.small_m_counters)
        _add(getattr(pool, "w13_counters", None))
        _add(pool.pre_in)
        _add(pool.w1_out)
        _add(getattr(pool, "w1_up_out", None))
        _add(pool.w2_in)
        _add(pool.w2_out)
        _add(pool.packed_route_indices)
        _add(pool.block_expert_ids)
        _add(pool.packed_route_count)
        _add(pool.expert_offsets)
        _add(pool.expert_counts)
        _add(pool.bucket_ids)
        _add(pool.bucket_weights)
        _add(pool.packed_ids)
        _add(getattr(pool, "batched_bucket_ids", None))
        _add(getattr(pool, "batched_bucket_weights", None))
        _add(getattr(pool, "batched_bucket_counts", None))
        _add(pool.bucket_accum_f32)
        for buf in pool.bucket_out_by_dtype.values():
            _add(buf)
        for buf in getattr(pool, "batched_bucket_out_by_dtype", {}).values():
            _add(buf)
        for buf in pool.bucket_route_indices.values():
            _add(buf)
        for buf in pool.bucket_expert_ids.values():
            _add(buf)
        for buf in pool.bucket_route_count.values():
            _add(buf)

    for pair in state._paired_staging.values():
        for buf in pair:
            _add(buf)

    return tensors


def get_paired_staging(
    session: object | None,
    device: torch.device,
    dtype: torch.dtype,
    rows: int,
    w0: int,
    w1: int,
    *,
    workspace: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return session-shared contiguous staging views ``([rows, w0], [rows, w1])``.

    Backing buffers grow monotonically during preparation, are reused across
    serialized layers and graphs, and are included in ``exl3_disposable_tensors``.
    """
    need_a = int(rows) * int(w0)
    need_b = int(rows) * int(w1)
    if session is None:
        return (
            torch.empty((rows, w0), dtype=dtype, device=device),
            torch.empty((rows, w1), dtype=dtype, device=device),
        )
    state = _session_state(session)
    key = (_device_index(device), state._workspace_key(workspace), dtype)
    pair = state._paired_staging.get(key)
    if pair is None:
        pair = [
            torch.empty((need_a,), dtype=dtype, device=device),
            torch.empty((need_b,), dtype=dtype, device=device),
        ]
        state._paired_staging[key] = pair
    else:
        if pair[0].numel() < need_a:
            pair[0] = torch.empty((need_a,), dtype=dtype, device=device)
        if pair[1].numel() < need_b:
            pair[1] = torch.empty((need_b,), dtype=dtype, device=device)
    return pair[0][:need_a].view(rows, w0), pair[1][:need_b].view(rows, w1)


def release_exl3_session_state(session: object | None) -> None:
    """Release all EXL3 scratch pools and helper references associated with ``session``."""
    if session is None:
        return
    from .exl3_dynamic_lru_moe import release_exl3_dynamic_lru_session_state

    release_exl3_dynamic_lru_session_state(session)
    try:
        state = _SESSION_STATES.pop(session, None)
    except TypeError:
        return
    if state is not None:
        state.release()


# ---------------------------------------------------------------------------
# 1. Dense EXL3 Trellis Weight + Projection
# ---------------------------------------------------------------------------


@weight_container(("trellis", "suh", "svh"))
@dataclass(frozen=True)
class EXL3TrellisWeight:
    """Resident EXL3 MUL1 dense linear weight (zero-copy wrapper around checkpoint tensors)."""

    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    bits: int | float
    in_features: int
    out_features: int
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.trellis.device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    def prepared(self, *, session: PreparationSession, locks: torch.Tensor):
        """Return a ``PreparedTrellis256DenseWeight`` bound to the caller's stream ``locks`` buffer."""
        return _session_state(session).prepared_trellis_weight(self, locks=locks)


class TrellisProjection:
    """Prepared CUDA-graph-safe dense EXL3 MUL1 projection for SM80/SM86/SM89.

    For ``1 <= M <= 8`` MUL1 shapes on SM80/SM86/SM89, dispatches directly to
    ``.exl3_small_m_gemv`` (single fused launch with inline H128 pre/post
    rotations and zero intermediate buffers); 1-bit dense shapes with ``M > 8``
    chunk through ``.exl3_small_m_gemv`` in 8-row slices. For larger multi-bit
    batches, dispatches to ``b12x.gemm.trellis_linear`` using direct
    mixed-dtype ``.hadamard.had_r_128`` pre/post rotations with pre-allocated
    session-pool ``rotated_f16`` and ``gemm_output`` scratch buffers so zero
    temporary allocations occur during CUDA graph capture.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight: EXL3TrellisWeight,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        activation_mode: str = "auto",
    ) -> None:
        del activation_mode
        if source.ndim != 2 or output.ndim != 2:
            raise ValueError(
                f"{name}: TrellisProjection requires 2D source and output tensors"
            )
        if source.shape[1] != weight.in_features or output.shape != (
            source.shape[0],
            weight.out_features,
        ):
            raise ValueError(
                f"{name}: shape mismatch source={tuple(source.shape)} "
                f"weight={(weight.out_features, weight.in_features)} "
                f"output={tuple(output.shape)}"
            )
        if source.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"{name}: TrellisProjection expects BF16 or FP16 source, got {source.dtype}"
            )
        if output.device != source.device or weight.device != source.device:
            raise ValueError(
                f"{name}: TrellisProjection source, weight, and output must share one device"
            )

        self.name = name
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.in_features = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.source_dtype = source.dtype
        self.output_dtype = output.dtype
        self.weight = weight
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        from b12x.moe._shared.trellis_codebooks import MUL1
        from .exl3_small_m_gemv import (
            _MAX_SMALL_M_ROWS,
            _MUL1_SMALL_M_BITS,
            _SMALL_M_SUPPORTED_CCS,
            _SM8X_MAX_SHARED_BYTES,
            compile_small_m_gemv,
            small_m_gemv_scratch_elements,
            small_m_gemv_shared_memory_bytes,
        )

        props = torch.cuda.get_device_properties(self.device)
        cc = (int(props.major), int(props.minor))
        sms = int(props.multi_processor_count)
        canonical_bits = _normalize_exl3_bits(weight.bits, allowed=EXL3_DENSE_BITS)
        needs_small_m_fallback = not _stock_b12x_supports_trellis_bits(canonical_bits)
        bits_supported_for_small_m = any(
            type(v) is type(canonical_bits) and v == canonical_bits
            for v in _MUL1_SMALL_M_BITS
        )
        from .hadamard import had_r_128, precompile_hadamard_128

        can_dequant_gemm = (
            cc in _SMALL_M_SUPPORTED_CCS
            and self.tokens >= _DEQUANT_GEMM_MIN_TOKENS
            and self.in_features % 128 == 0
            and self.out_features % 128 == 0
            and (self.in_features * self.out_features) <= _DEQUANT_GEMM_MAX_WEIGHT_ELEMS
            and str(weight.codebook).strip().lower() == MUL1
            and bits_supported_for_small_m
            and weight.trellis.is_contiguous()
            and int(weight.trellis.data_ptr()) % 16 == 0
            and self.source_dtype in (torch.bfloat16, torch.float16)
            and self.output_dtype in (torch.bfloat16, torch.float16)
            and bool(getattr(had_r_128, "_supports_mixed_dtype", False))
        )
        chunk_m = min(self.tokens, _MAX_SMALL_M_ROWS)
        tail_m = self.tokens % _MAX_SMALL_M_ROWS if self.tokens > _MAX_SMALL_M_ROWS else 0
        self._use_small_m = (
            (not can_dequant_gemm)
            and cc in _SMALL_M_SUPPORTED_CCS
            and self.tokens >= 1
            and (self.tokens <= _MAX_SMALL_M_ROWS or needs_small_m_fallback)
            and str(weight.codebook).strip().lower() == MUL1
            and self.in_features % 128 == 0
            and self.out_features % 128 == 0
            and bits_supported_for_small_m
            and small_m_gemv_shared_memory_bytes(
                m_rows=chunk_m,
                size_k=self.in_features,
                size_n=self.out_features,
                bits=canonical_bits,
                sm_count=sms,
            )
            <= _SM8X_MAX_SHARED_BYTES
            and (
                tail_m == 0
                or small_m_gemv_shared_memory_bytes(
                    m_rows=tail_m,
                    size_k=self.in_features,
                    size_n=self.out_features,
                    bits=canonical_bits,
                    sm_count=sms,
                )
                <= _SM8X_MAX_SHARED_BYTES
            )
        )
        if needs_small_m_fallback and not self._use_small_m and not can_dequant_gemm:
            raise ValueError(
                f"{name}: EXL3 dense projection with bitrate {canonical_bits} requires "
                "exl3_small_m_gemv execution because the installed b12x W4A16 backend "
                f"does not support it, but configuration (cc={cc}, tokens={self.tokens}, "
                f"K={self.in_features}, N={self.out_features}, codebook={weight.codebook!r}) "
                "does not satisfy the exl3_small_m_gemv contract"
            )

        state = _session_state(session)
        self._pool = state.trellis_pool(self.device, workspace)
        self._input_f16: torch.Tensor | None = None
        self._rotated_f16: torch.Tensor | None = None
        self._gemm_output: torch.Tensor | None = None
        self._output_f16: torch.Tensor | None = None
        self._staging: torch.Tensor | None = None
        self._small_m_compiled = None
        self._small_m_tail_compiled = None
        self._small_m_chunk_rows = chunk_m
        self._small_m_tail_rows = tail_m
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None
        self._small_m_out_dtype: torch.dtype | None = None
        self._use_direct_hadamard = False
        self._direct_out_dtype: torch.dtype | None = None
        self._use_dequant_gemm = False
        self._use_fp16_accum = (
            cc in ((8, 6), (8, 9))
            and self.in_features <= 8192
            and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
        )
        self._dequant_compiled = None
        self._dequant_w_nk: torch.Tensor | None = None
        self.plan = None

        if self._use_small_m:
            in_dtype_name = (
                "bfloat16" if self.source_dtype == torch.bfloat16 else "float16"
            )
            if self.output_dtype in (torch.bfloat16, torch.float16):
                out_dtype_name = (
                    "bfloat16" if self.output_dtype == torch.bfloat16 else "float16"
                )
                self._small_m_out_dtype = self.output_dtype
            else:
                out_dtype_name = in_dtype_name
                self._small_m_out_dtype = self.source_dtype
            self._needs_f16_io = False
            self._needs_staging = (
                (not output.is_contiguous())
                or (int(output.data_ptr()) % 16 != 0)
                or (self.output_dtype != self._small_m_out_dtype)
            )
            self._staging_dtype = self._small_m_out_dtype
            out_elems = self.tokens * self.out_features
            staging_elems = out_elems if self._needs_staging else 0
            req_partials = small_m_gemv_scratch_elements(
                m_rows=chunk_m,
                size_k=self.in_features,
                size_n=self.out_features,
                bits=canonical_bits,
                sm_count=sms,
            )
            if tail_m > 0:
                req_partials = max(
                    req_partials,
                    small_m_gemv_scratch_elements(
                        m_rows=tail_m,
                        size_k=self.in_features,
                        size_n=self.out_features,
                        bits=canonical_bits,
                        sm_count=sms,
                    ),
                )
            req_counters = self.out_features // 128
            self._pool.reserve(
                0,
                0,
                staging_elems,
                staging_dtype=self._staging_dtype,
                small_m_partials_elems=req_partials,
                small_m_counters_elems=req_counters,
            )
            self._small_m_compiled = compile_small_m_gemv(
                chunk_m,
                self.in_features,
                self.out_features,
                canonical_bits,
                in_dtype_name,
                out_dtype_name,
                sms,
                _device_index(self.device),
            )
            if tail_m > 0:
                self._small_m_tail_compiled = compile_small_m_gemv(
                    tail_m,
                    self.in_features,
                    self.out_features,
                    canonical_bits,
                    in_dtype_name,
                    out_dtype_name,
                    sms,
                    _device_index(self.device),
                )
            register_finalizer(session, self._finalize)
            return

        # Large-M dense EXL3 MUL1: dequantize trellis into shared FP16 scratch + cuBLAS TN GEMM.
        self._use_dequant_gemm = can_dequant_gemm
        if self._use_dequant_gemm:
            from .exl3_dequant_gemm import compile_exl3_mul1_dequant_to_f16

            self._needs_f16_io = False
            self._direct_out_dtype = self.output_dtype
            self._needs_staging = (
                (not output.is_contiguous())
                or (int(output.data_ptr()) % 16 != 0)
                or (output.dtype != self._direct_out_dtype)
            )
            self._staging_dtype = self._direct_out_dtype
            precompile_hadamard_128(
                source.dtype,
                torch.float16,
                self.weight.suh.dtype,
                has_pre=True,
                has_post=False,
                device=self.device,
            )
            precompile_hadamard_128(
                torch.float16,
                self._staging_dtype,
                self.weight.svh.dtype,
                has_pre=False,
                has_post=True,
                device=self.device,
            )
            in_elems = self.tokens * self.in_features
            out_elems = self.tokens * self.out_features
            staging_elems = out_elems if self._needs_staging else 0
            self._pool.reserve(
                in_elems,
                out_elems,
                staging_elems,
                staging_dtype=self._staging_dtype,
                dequant_f16_elems=self.in_features * self.out_features,
            )
            self._dequant_compiled = compile_exl3_mul1_dequant_to_f16(
                size_k=self.in_features,
                size_n=self.out_features,
                bits=canonical_bits,
                device_index=_device_index(self.device),
            )
            register_finalizer(session, self._finalize)
            return

        from b12x.gemm import trellis_linear

        self._use_direct_hadamard = bool(
            getattr(had_r_128, "_supports_mixed_dtype", False)
        )
        if self._use_direct_hadamard:
            self._needs_f16_io = False
            self._direct_out_dtype = (
                self.output_dtype
                if self.output_dtype in (torch.bfloat16, torch.float16)
                else self.source_dtype
            )
            self._needs_staging = (
                (not output.is_contiguous())
                or (int(output.data_ptr()) % 16 != 0)
                or (output.dtype != self._direct_out_dtype)
            )
            self._staging_dtype = self._direct_out_dtype
            precompile_hadamard_128(
                source.dtype,
                torch.float16,
                self.weight.suh.dtype,
                has_pre=True,
                has_post=False,
                device=self.device,
            )
            precompile_hadamard_128(
                torch.float16,
                self._staging_dtype,
                self.weight.svh.dtype,
                has_pre=False,
                has_post=True,
                device=self.device,
            )
        else:
            self._needs_f16_io = self.source_dtype == torch.bfloat16
            self._needs_staging = (
                (not output.is_contiguous())
                or (int(output.data_ptr()) % 16 != 0)
                or (output.dtype != self.source_dtype)
            )
            self._staging_dtype = self.source_dtype

        in_elems = self.tokens * self.in_features
        out_elems = self.tokens * self.out_features
        staging_elems = out_elems if self._needs_staging else 0
        self._pool.reserve(
            in_elems,
            out_elems,
            staging_elems,
            staging_dtype=self._staging_dtype,
            size_n=self.out_features,
            route_slots=max(64, self.tokens),
            needs_f16_io=self._needs_f16_io,
        )

        pw = weight.prepared(session=session, locks=self._pool.locks)
        if self._use_direct_hadamard:
            query = trellis_linear.query_from_weight(
                pw,
                max_rows=self.tokens,
                input_dtype=torch.float16,
                output_mode="provided",
                c_tmp_mode="provided",
                hadamard_128=_noop_hadamard_128,
                gemm_output_provided=True,
                input_f16_provided=False,
                rotated_f16_provided=True,
                output_f16_provided=False,
            )
            self.plan = trellis_linear.plan(
                query,
                weight=pw,
                c_tmp=self._pool.c_tmp,
                hadamard_128=_noop_hadamard_128,
            )
        else:
            query = trellis_linear.query_from_weight(
                pw,
                max_rows=self.tokens,
                input_dtype=source.dtype,
                output_mode="provided",
                c_tmp_mode="provided",
                hadamard_128=had_r_128,
                gemm_output_provided=True,
                input_f16_provided=self._needs_f16_io,
                rotated_f16_provided=True,
                output_f16_provided=self._needs_f16_io,
            )
            self.plan = trellis_linear.plan(
                query,
                weight=pw,
                c_tmp=self._pool.c_tmp,
                hadamard_128=had_r_128,
            )

        def _make_call(plan_state, *, random_input: bool):
            self._pool.ensure_allocated()
            self._bind_views()
            prime_out = self._staging if self._needs_staging else output
            if self._use_direct_hadamard:
                def _run_direct():
                    plan_state.run(
                        self._rotated_f16,
                        output=self._gemm_output,
                        gemm_output=self._gemm_output,
                        rotated_f16=self._rotated_f16,
                    )

                if random_input:
                    self._rotated_f16.normal_(0.0, 0.2)
                    return PreparedCall(
                        run=_run_direct,
                        produce=lambda: None,
                        output=self._gemm_output,
                    )
                self._rotated_f16.zero_()
                return PreparedCall(
                    run=_run_direct,
                    output=self._gemm_output,
                )

            if random_input:
                source.normal_(0.0, 0.2)
                return PreparedCall(
                    run=lambda: plan_state.run(
                        source,
                        output=prime_out,
                        gemm_output=self._gemm_output,
                        input_f16=self._input_f16,
                        rotated_f16=self._rotated_f16,
                        output_f16=self._output_f16,
                    ),
                    produce=lambda: None,
                    output=prime_out,
                )
            source.zero_()
            prime_x = source
            return PreparedCall(
                run=lambda: plan_state.run(
                    prime_x,
                    output=prime_out,
                    gemm_output=self._gemm_output,
                    input_f16=self._input_f16,
                    rotated_f16=self._rotated_f16,
                    output_f16=self._output_f16,
                ),
                output=prime_out,
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda st: _make_call(st, random_input=False),
                    benchmark_call=lambda st: _make_call(st, random_input=True),
                ),
            ),
        )
        register_finalizer(session, self._finalize)

    def _bind_views(self) -> None:
        t, k, n = self.tokens, self.in_features, self.out_features
        if self._use_small_m:
            assert (
                self._pool.small_m_partials is not None
                and self._pool.small_m_counters is not None
            )
            self._small_m_partials = self._pool.small_m_partials
            self._small_m_counters = self._pool.small_m_counters
        else:
            assert (
                self._pool.rotated_f16 is not None
                and self._pool.gemm_output is not None
            )
            if self._needs_f16_io:
                assert (
                    self._pool.input_f16 is not None
                    and self._pool.output_f16 is not None
                )
                self._input_f16 = self._pool.input_f16[: t * k].view(t, k)
                self._output_f16 = self._pool.output_f16[: t * n].view(t, n)
            else:
                self._input_f16 = None
                self._output_f16 = None
            self._rotated_f16 = self._pool.rotated_f16[: t * k].view(t, k)
            self._gemm_output = self._pool.gemm_output[: t * n].view(t, n)
            if self._use_dequant_gemm:
                assert self._pool.dequant_f16 is not None
                self._dequant_w_nk = self._pool.dequant_f16[: k * n].view(n, k)

        if self._needs_staging:
            staging_buf = self._pool.staging_for(self._staging_dtype)
            assert staging_buf is not None
            self._staging = staging_buf[: t * n].view(t, n)
        else:
            self._staging = None

    def _views_stale(self) -> bool:
        if self._use_small_m:
            if (
                self._small_m_partials is None
                or self._pool.small_m_partials is None
                or self._small_m_counters is None
                or self._pool.small_m_counters is None
            ):
                return True
            if (
                self._small_m_partials.untyped_storage().data_ptr()
                != self._pool.small_m_partials.untyped_storage().data_ptr()
            ):
                return True
            if (
                self._small_m_counters.untyped_storage().data_ptr()
                != self._pool.small_m_counters.untyped_storage().data_ptr()
            ):
                return True
        else:
            if self._rotated_f16 is None or self._pool.rotated_f16 is None:
                return True
            if self._gemm_output is None or self._pool.gemm_output is None:
                return True
            if (
                self._rotated_f16.untyped_storage().data_ptr()
                != self._pool.rotated_f16.untyped_storage().data_ptr()
            ):
                return True
            if (
                self._gemm_output.untyped_storage().data_ptr()
                != self._pool.gemm_output.untyped_storage().data_ptr()
            ):
                return True
            if self._use_dequant_gemm:
                if (
                    self._dequant_w_nk is None
                    or self._pool.dequant_f16 is None
                    or self._dequant_w_nk.untyped_storage().data_ptr()
                    != self._pool.dequant_f16.untyped_storage().data_ptr()
                ):
                    return True
            if self._needs_f16_io:
                if (
                    self._input_f16 is None
                    or self._pool.input_f16 is None
                    or self._output_f16 is None
                    or self._pool.output_f16 is None
                ):
                    return True
                if (
                    self._input_f16.untyped_storage().data_ptr()
                    != self._pool.input_f16.untyped_storage().data_ptr()
                ):
                    return True
                if (
                    self._output_f16.untyped_storage().data_ptr()
                    != self._pool.output_f16.untyped_storage().data_ptr()
                ):
                    return True
        if self._needs_staging:
            staging_buf = self._pool.staging_for(self._staging_dtype)
            if self._staging is None or staging_buf is None:
                return True
            if (
                self._staging.untyped_storage().data_ptr()
                != staging_buf.untyped_storage().data_ptr()
            ):
                return True
        return False

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()

    def functional(
        self, *, session: PreparationSession, release_weight: bool = False
    ) -> TrellisProjection:
        del session, release_weight
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        weight=None,
    ) -> torch.Tensor:
        del weight
        if (
            source.ndim != 2
            or tuple(source.shape) != (self.tokens, self.in_features)
            or source.dtype != self.source_dtype
            or source.device != self.device
        ):
            raise ValueError(
                f"{self.name}: TrellisProjection expects {self.source_dtype} "
                f"{(self.tokens, self.in_features)} source on {self.device}, "
                f"got {source.dtype} {tuple(source.shape)} on {source.device}"
            )

        if self._views_stale():
            self._finalize()

        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.out_features)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: TrellisProjection expects {self.output_dtype} "
                f"{(self.tokens, self.out_features)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if not source.is_contiguous():
            source = source.contiguous()

        if self._use_small_m:
            from .exl3_small_m_gemv import run_small_m_gemv

            assert (
                self._small_m_compiled is not None
                and self._small_m_partials is not None
                and self._small_m_counters is not None
                and self._small_m_out_dtype is not None
            )
            needs_copy = (
                (not dst.is_contiguous())
                or (int(dst.data_ptr()) % 16 != 0)
                or (dst.dtype != self._small_m_out_dtype)
            )
            target = self._staging if needs_copy else dst
            if needs_copy and target is None:
                raise ValueError(
                    "TrellisProjection received an unaligned, non-contiguous, or dtype-mismatched "
                    "output without pre-reserved staging storage"
                )
            assert target is not None
            if self.tokens <= self._small_m_chunk_rows:
                run_small_m_gemv(
                    source,
                    self.weight,
                    compiled=self._small_m_compiled,
                    partials=self._small_m_partials,
                    counters=self._small_m_counters,
                    output=target,
                )
            else:
                step = self._small_m_chunk_rows
                for start in range(0, self.tokens, step):
                    end = min(start + step, self.tokens)
                    compiled = (
                        self._small_m_compiled
                        if (end - start) == step
                        else self._small_m_tail_compiled
                    )
                    assert compiled is not None
                    run_small_m_gemv(
                        source[start:end],
                        self.weight,
                        compiled=compiled,
                        partials=self._small_m_partials,
                        counters=self._small_m_counters,
                        output=target[start:end],
                    )
            if needs_copy:
                dst.copy_(target)
            return dst

        if self._use_dequant_gemm:
            from .exl3_dequant_gemm import run_exl3_mul1_dequant_to_f16
            from .hadamard import had_r_128

            assert (
                self._rotated_f16 is not None
                and self._gemm_output is not None
                and self._dequant_w_nk is not None
                and self._dequant_compiled is not None
                and self._direct_out_dtype is not None
            )
            needs_copy = (
                (not dst.is_contiguous())
                or (int(dst.data_ptr()) % 16 != 0)
                or (dst.dtype != self._direct_out_dtype)
            )
            target = self._staging if needs_copy else dst
            if needs_copy and target is None:
                raise ValueError(
                    "TrellisProjection received an unaligned, non-contiguous, or dtype-mismatched "
                    "output without pre-reserved staging storage"
                )
            assert target is not None
            had_r_128(source, self._rotated_f16, self.weight.suh, None, 1.0)
            run_exl3_mul1_dequant_to_f16(
                self.weight.trellis,
                self._dequant_w_nk,
                compiled=self._dequant_compiled,
            )
            if self._use_fp16_accum:
                prev_fp16_acc = torch.backends.cuda.matmul.allow_fp16_accumulation
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
                try:
                    torch.mm(
                        self._rotated_f16,
                        self._dequant_w_nk.t(),
                        out=self._gemm_output,
                    )
                finally:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
            else:
                torch.mm(
                    self._rotated_f16,
                    self._dequant_w_nk.t(),
                    out=self._gemm_output,
                )
            had_r_128(self._gemm_output, target, None, self.weight.svh, 1.0)
            if needs_copy:
                dst.copy_(target)
            return dst

        from b12x.gemm import trellis_linear

        assert self.plan is not None
        if self._use_direct_hadamard:
            from .hadamard import had_r_128

            assert (
                self._rotated_f16 is not None
                and self._gemm_output is not None
                and self._direct_out_dtype is not None
            )
            needs_copy = (
                (not dst.is_contiguous())
                or (int(dst.data_ptr()) % 16 != 0)
                or (dst.dtype != self._direct_out_dtype)
            )
            target = self._staging if needs_copy else dst
            if needs_copy and target is None:
                raise ValueError(
                    "TrellisProjection received an unaligned, non-contiguous, or dtype-mismatched "
                    "output without pre-reserved staging storage"
                )
            assert target is not None
            had_r_128(source, self._rotated_f16, self.weight.suh, None, 1.0)
            trellis_linear.run(
                self._rotated_f16,
                plan=self.plan,
                output=self._gemm_output,
                gemm_output=self._gemm_output,
                rotated_f16=self._rotated_f16,
            )
            had_r_128(self._gemm_output, target, None, self.weight.svh, 1.0)
            if needs_copy:
                dst.copy_(target)
            return dst

        needs_copy = (
            (not dst.is_contiguous())
            or (int(dst.data_ptr()) % 16 != 0)
            or (dst.dtype != self.source_dtype)
        )
        if needs_copy:
            if self._staging is None:
                raise ValueError(
                    "TrellisProjection received an unaligned, non-contiguous, or dtype-mismatched "
                    "output without pre-reserved staging storage"
                )
            trellis_linear.run(
                source,
                plan=self.plan,
                output=self._staging,
                gemm_output=self._gemm_output,
                input_f16=self._input_f16,
                rotated_f16=self._rotated_f16,
                output_f16=self._output_f16,
            )
            dst.copy_(self._staging)
        else:
            trellis_linear.run(
                source,
                plan=self.plan,
                output=dst,
                gemm_output=self._gemm_output,
                input_f16=self._input_f16,
                rotated_f16=self._rotated_f16,
                output_f16=self._output_f16,
            )
        return dst


class PairedTrellisProjection:
    """Prepared CUDA-graph-safe paired EXL3 MUL1 projection for SM80/SM86/SM89.

    Executes two same-input projections ``(weight_a, weight_b)`` in a single
    ``TrellisMul1PairedSmallMKernel`` launch for ``1 <= M <= 8`` when both
    weights share ``(in_features, bits, codebook='mul1')`` on SM80/SM86/SM89
    with contiguous 16-byte-aligned BF16/FP16 outputs. For larger prefill
    batches or mismatched bitwidths, delegates transparently to two standard
    ``TrellisProjection`` instances.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight_a: EXL3TrellisWeight,
        weight_b: EXL3TrellisWeight,
        output_a: torch.Tensor,
        output_b: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
    ) -> None:
        if source.ndim != 2 or output_a.ndim != 2 or output_b.ndim != 2:
            raise ValueError(
                f"{name}: PairedTrellisProjection requires 2D source and output tensors"
            )
        if (
            source.shape[1] != weight_a.in_features
            or source.shape[1] != weight_b.in_features
            or output_a.shape != (source.shape[0], weight_a.out_features)
            or output_b.shape != (source.shape[0], weight_b.out_features)
        ):
            raise ValueError(
                f"{name}: shape mismatch source={tuple(source.shape)} "
                f"weight_a={(weight_a.out_features, weight_a.in_features)} "
                f"weight_b={(weight_b.out_features, weight_b.in_features)} "
                f"output_a={tuple(output_a.shape)} output_b={tuple(output_b.shape)}"
            )
        if source.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"{name}: PairedTrellisProjection expects BF16 or FP16 source, got {source.dtype}"
            )
        if (
            output_a.device != source.device
            or output_b.device != source.device
            or weight_a.device != source.device
            or weight_b.device != source.device
        ):
            raise ValueError(
                f"{name}: PairedTrellisProjection tensors must share one device"
            )

        self.name = name
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.in_features = int(weight_a.in_features)
        self.out_features_a = int(weight_a.out_features)
        self.out_features_b = int(weight_b.out_features)
        self.source_dtype = source.dtype
        self.output_dtype_a = output_a.dtype
        self.output_dtype_b = output_b.dtype
        self.weight_a = weight_a
        self.weight_b = weight_b
        self.output_a: torch.Tensor | None = output_a
        self.output_b: torch.Tensor | None = output_b
        self._output_layout_a: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._output_layout_b: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        from b12x.moe._shared.trellis_codebooks import MUL1
        from .exl3_small_m_gemv import (
            _MAX_SMALL_M_ROWS,
            _MUL1_SMALL_M_BITS,
            _SMALL_M_SUPPORTED_CCS,
            _SM8X_MAX_SHARED_BYTES,
            compile_paired_small_m_gemv,
            small_m_gemv_scratch_elements,
            small_m_gemv_shared_memory_bytes,
        )

        props = torch.cuda.get_device_properties(self.device)
        cc = (int(props.major), int(props.minor))
        sms = int(props.multi_processor_count)
        bits_a = _normalize_exl3_bits(weight_a.bits, allowed=EXL3_DENSE_BITS)
        bits_b = _normalize_exl3_bits(weight_b.bits, allowed=EXL3_DENSE_BITS)
        same_bits = type(bits_a) is type(bits_b) and bits_a == bits_b
        bits_supported = same_bits and any(
            type(v) is type(bits_a) and v == bits_a for v in _MUL1_SMALL_M_BITS
        )
        total_n = self.out_features_a + self.out_features_b
        self._use_paired_small_m = (
            cc in _SMALL_M_SUPPORTED_CCS
            and 1 <= self.tokens <= _MAX_SMALL_M_ROWS
            and bits_supported
            and str(weight_a.codebook).strip().lower() == MUL1
            and str(weight_b.codebook).strip().lower() == MUL1
            and self.in_features > 0
            and self.out_features_a > 0
            and self.out_features_b > 0
            and self.in_features % 128 == 0
            and self.out_features_a % 128 == 0
            and self.out_features_b % 128 == 0
            and output_a.dtype == output_b.dtype
            and output_a.dtype in (torch.bfloat16, torch.float16)
            and output_a.is_contiguous()
            and output_b.is_contiguous()
            and int(output_a.data_ptr()) % 16 == 0
            and int(output_b.data_ptr()) % 16 == 0
            and small_m_gemv_shared_memory_bytes(
                m_rows=self.tokens,
                size_k=self.in_features,
                size_n=total_n,
                bits=bits_a,
                sm_count=sms,
            )
            <= _SM8X_MAX_SHARED_BYTES
        )

        self._proj_a: TrellisProjection | None = None
        self._proj_b: TrellisProjection | None = None
        self._pool: _TrellisStreamPool | None = None
        self._paired_compiled = None
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None

        if self._use_paired_small_m:
            state = _session_state(session)
            self._pool = state.trellis_pool(self.device, workspace)
            in_dtype_name = (
                "bfloat16" if self.source_dtype == torch.bfloat16 else "float16"
            )
            out_dtype_name = (
                "bfloat16" if self.output_dtype_a == torch.bfloat16 else "float16"
            )
            req_partials = small_m_gemv_scratch_elements(
                m_rows=self.tokens,
                size_k=self.in_features,
                size_n=total_n,
                bits=bits_a,
                sm_count=sms,
            )
            req_counters = total_n // 128
            self._pool.reserve(
                0,
                0,
                0,
                small_m_partials_elems=req_partials,
                small_m_counters_elems=req_counters,
            )
            self._paired_compiled = compile_paired_small_m_gemv(
                self.tokens,
                self.in_features,
                self.out_features_a,
                self.out_features_b,
                bits_a,
                in_dtype_name,
                out_dtype_name,
                sms,
                _device_index(self.device),
            )
            register_finalizer(session, self._finalize)
        else:
            self._proj_a = TrellisProjection(
                source,
                weight_a,
                output_a,
                session=session,
                name=f"{name}.a",
                workspace=workspace,
            )
            self._proj_b = TrellisProjection(
                source,
                weight_b,
                output_b,
                session=session,
                name=f"{name}.b",
                workspace=workspace,
            )

    def _bind_views(self) -> None:
        assert self._pool is not None
        assert (
            self._pool.small_m_partials is not None
            and self._pool.small_m_counters is not None
        )
        self._small_m_partials = self._pool.small_m_partials
        self._small_m_counters = self._pool.small_m_counters

    def _views_stale(self) -> bool:
        assert self._pool is not None
        if (
            self._small_m_partials is None
            or self._pool.small_m_partials is None
            or self._small_m_counters is None
            or self._pool.small_m_counters is None
        ):
            return True
        if (
            self._small_m_partials.untyped_storage().data_ptr()
            != self._pool.small_m_partials.untyped_storage().data_ptr()
        ):
            return True
        if (
            self._small_m_counters.untyped_storage().data_ptr()
            != self._pool.small_m_counters.untyped_storage().data_ptr()
        ):
            return True
        return False

    def _finalize(self) -> None:
        if not self._use_paired_small_m:
            assert self._proj_a is not None and self._proj_b is not None
            self._proj_a._finalize()
            self._proj_b._finalize()
            return
        assert self._pool is not None
        self._pool.ensure_allocated()
        self._bind_views()

    def functional(
        self, *, session: PreparationSession, release_weight: bool = False
    ) -> PairedTrellisProjection:
        if not self._use_paired_small_m:
            assert self._proj_a is not None and self._proj_b is not None
            self._proj_a.functional(session=session, release_weight=release_weight)
            self._proj_b.functional(session=session, release_weight=release_weight)
        if self.output_a is not None:
            self._output_layout_a = (
                tuple(self.output_a.shape),
                self.output_a.stride(),
                self.output_a.dtype,
            )
            self.output_a = None
        if self.output_b is not None:
            self._output_layout_b = (
                tuple(self.output_b.shape),
                self.output_b.stride(),
                self.output_b.dtype,
            )
            self.output_b = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        output_a: torch.Tensor | None = None,
        output_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._use_paired_small_m:
            assert self._proj_a is not None and self._proj_b is not None
            out_a = self._proj_a(source, output=output_a)
            out_b = self._proj_b(source, output=output_b)
            return out_a, out_b

        if (
            source.ndim != 2
            or tuple(source.shape) != (self.tokens, self.in_features)
            or source.dtype != self.source_dtype
            or source.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PairedTrellisProjection expects {self.source_dtype} "
                f"{(self.tokens, self.in_features)} source on {self.device}, "
                f"got {source.dtype} {tuple(source.shape)} on {source.device}"
            )
        if self._views_stale():
            self._finalize()

        if self.output_a is None:
            assert self._output_layout_a is not None
            sa, sta, da = self._output_layout_a
            dst_a = (
                torch.empty_strided(sa, sta, dtype=da, device=self.device)
                if output_a is None
                else output_a
            )
        else:
            dst_a = self.output_a if output_a is None else output_a

        if self.output_b is None:
            assert self._output_layout_b is not None
            sb, stb, db = self._output_layout_b
            dst_b = (
                torch.empty_strided(sb, stb, dtype=db, device=self.device)
                if output_b is None
                else output_b
            )
        else:
            dst_b = self.output_b if output_b is None else output_b

        for label, dst, out_n, out_dt in (
            ("output_a", dst_a, self.out_features_a, self.output_dtype_a),
            ("output_b", dst_b, self.out_features_b, self.output_dtype_b),
        ):
            if (
                dst.ndim != 2
                or tuple(dst.shape) != (self.tokens, out_n)
                or dst.dtype != out_dt
                or dst.device != self.device
                or not dst.is_contiguous()
                or int(dst.data_ptr()) % 16 != 0
            ):
                raise ValueError(
                    f"{self.name}: PairedTrellisProjection expects contiguous 16-byte-aligned "
                    f"{out_dt} {(self.tokens, out_n)} {label} on {self.device}"
                )

        if not source.is_contiguous():
            source = source.contiguous()

        from .exl3_small_m_gemv import run_paired_small_m_gemv

        assert (
            self._paired_compiled is not None
            and self._small_m_partials is not None
            and self._small_m_counters is not None
        )
        return run_paired_small_m_gemv(
            source,
            self.weight_a,
            self.weight_b,
            compiled=self._paired_compiled,
            partials=self._small_m_partials,
            counters=self._small_m_counters,
            output_a=dst_a,
            output_b=dst_b,
        )


# ---------------------------------------------------------------------------
# 2. EXL3 4-bit Row-Table Embedding Weight + Prepared Lookup
# ---------------------------------------------------------------------------


@triton.jit
def _fwht256_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (256,))


@triton.jit
def _exl3_embed_k4_kernel(
    trellis_ptr,
    signs_ptr,
    token_ids_ptr,
    num_rows_ptr,
    out_ptr,
    trellis_row_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
    WORDS_PER_GROUP: tl.constexpr,
    HAS_NUM_ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, 256)
    out_col = g * 256 + i
    out_mask = out_col < HIDDEN

    if HAS_NUM_ROWS:
        live = tl.load(num_rows_ptr).to(tl.int64)
        if row >= live:
            tl.store(
                out_ptr + row * out_row_stride + out_col,
                tl.zeros((256,), dtype=tl.bfloat16),
                mask=out_mask,
            )
            return

    tok = tl.load(token_ids_ptr + row).to(tl.int64)
    if tok < 0 or tok >= VOCAB_SIZE:
        tl.store(
            out_ptr + row * out_row_stride + out_col,
            tl.zeros((256,), dtype=tl.bfloat16),
            mask=out_mask,
        )
        return

    grp_base = tok * trellis_row_stride + g * WORDS_PER_GROUP
    scale_i16 = tl.load(trellis_ptr + grp_base)
    scale = scale_i16.to(tl.float16, bitcast=True).to(tl.float32)

    state = tl.zeros((256,), dtype=tl.uint32)
    for j in tl.static_range(4):
        pos = (i - j) & 255
        w_idx = (pos >> 2) + 1
        w = (
            tl.load(trellis_ptr + grp_base + w_idx)
            .to(tl.uint16, bitcast=True)
            .to(tl.uint32)
        )
        sym = (w >> ((pos & 3) * 4)) & 15
        state = state | (sym << (j * 4))

    prod = state * tl.full((256,), 0x83DCD12D, dtype=tl.uint32)
    bsum = (
        (prod & 255)
        + ((prod >> 8) & 255)
        + ((prod >> 16) & 255)
        + ((prod >> 24) & 255)
    )
    h = (1024 + bsum).to(tl.float32)
    val_f16 = (h * 0.00676727294921875 + (-10.3828125)).to(tl.float16)
    x = val_f16.to(tl.float32) * scale

    x = _fwht256_stage(x, 128, 1)
    x = _fwht256_stage(x, 64, 2)
    x = _fwht256_stage(x, 32, 4)
    x = _fwht256_stage(x, 16, 8)
    x = _fwht256_stage(x, 8, 16)
    x = _fwht256_stage(x, 4, 32)
    x = _fwht256_stage(x, 2, 64)
    x = _fwht256_stage(x, 1, 128)
    x = x * 0.0625

    sign = tl.load(signs_ptr + g * 256 + i).to(tl.float32)
    y = (x * sign).to(tl.bfloat16)
    tl.store(out_ptr + row * out_row_stride + out_col, y, mask=out_mask)


@weight_container(("trellis", "signs"))
@dataclass(frozen=True)
class EXL3EmbeddingWeight:
    """Resident EXL3 4-bit row-table embedding weight (``trellis [V, G*65] I16``, ``signs [G, 256] F16``)."""

    trellis: torch.Tensor
    signs: torch.Tensor
    vocab_size: int
    hidden_size: int
    words_per_group: int = 65

    @property
    def device(self) -> torch.device:
        return self.trellis.device

    @property
    def shape(self) -> tuple[int, int]:
        return (self.vocab_size, self.hidden_size)


class PreparedEXL3Embedding:
    """Prepared CUDA-graph-safe EXL3 embedding lookup.

    Compiles both ``HAS_NUM_ROWS=False`` and ``HAS_NUM_ROWS=True``
    specializations at preparation time and dispatches on ``num_rows is not
    None`` at call time so both bound and ``functional(dynamic_inputs=True)``
    callers preserve exact ``num_rows`` semantics.
    """

    def __init__(
        self,
        weight: EXL3EmbeddingWeight,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        num_rows: torch.Tensor | None = None,
    ) -> None:
        del name
        if (
            output.ndim != 2
            or output.shape[1] != weight.hidden_size
            or output.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"PreparedEXL3Embedding requires BF16 [rows, {weight.hidden_size}] output, "
                f"got {output.dtype} {tuple(output.shape)}"
            )
        self.weight = weight
        self.ids = ids
        self.output: torch.Tensor | None = output
        self.num_rows = num_rows
        self.output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._dummy_num_rows = _session_state(session).device_shared(weight.device)[
            "dummy_scale"
        ][:1]
        rows = int(output.shape[0])
        groups = int(weight.signs.shape[0])
        if weight.trellis.ndim != 2 or int(weight.trellis.shape[0]) < int(weight.vocab_size):
            raise ValueError(
                f"PreparedEXL3Embedding requires 2D trellis with >= {weight.vocab_size} rows, "
                f"got {tuple(weight.trellis.shape)}"
            )
        self._grid = (rows, groups, 1)
        self._base_options = dict(
            trellis_row_stride=int(weight.trellis.stride(0)),
            out_row_stride=int(output.stride(0)),
            VOCAB_SIZE=int(weight.vocab_size),
            HIDDEN=int(weight.hidden_size),
            GROUPS=groups,
            WORDS_PER_GROUP=int(weight.words_per_group),
            num_warps=4,
        )
        nr_probe = self._dummy_num_rows if num_rows is None else num_rows
        with torch.cuda.device(weight.device):
            self._compiled_no_num_rows = prepare_triton(
                _exl3_embed_k4_kernel,
                (weight.trellis, weight.signs, ids, nr_probe, output),
                self._grid,
                HAS_NUM_ROWS=False,
                **self._base_options,
            ).compiled
            self._compiled_with_num_rows = prepare_triton(
                _exl3_embed_k4_kernel,
                (weight.trellis, weight.signs, ids, nr_probe, output),
                self._grid,
                HAS_NUM_ROWS=True,
                **self._base_options,
            ).compiled

    def functional(
        self, *, session: PreparationSession, dynamic_inputs: bool = False
    ) -> PreparedEXL3Embedding:
        del session
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
        if dynamic_inputs:
            self.ids = self.num_rows = None
        return self

    def __call__(
        self,
        ids: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        num_rows: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        ids = self.ids if ids is None else ids
        assert ids is not None
        effective_num_rows = self.num_rows if num_rows is None else num_rows
        dst = output if output is not None else self.output
        if dst is None:
            assert self.output_layout is not None
            shape, stride, dtype = self.output_layout
            dst = torch.empty_strided(
                shape, stride, dtype=dtype, device=ids.device
            )
        has_num_rows = effective_num_rows is not None
        compiled = (
            self._compiled_with_num_rows
            if has_num_rows
            else self._compiled_no_num_rows
        )
        nr_arg = effective_num_rows if has_num_rows else self._dummy_num_rows
        with torch.cuda.device(self.weight.device):
            launch_triton(
                _exl3_embed_k4_kernel,
                compiled,
                (self.weight.trellis, self.weight.signs, ids, nr_arg, dst),
                self._grid,
                HAS_NUM_ROWS=has_num_rows,
                **self._base_options,
            )
        return dst


# ---------------------------------------------------------------------------
# 3. EXL3 Routed MoE Experts (Uniform & Per-Expert Mixed-Rate Clamped-ReLU^2)
# ---------------------------------------------------------------------------


@weight_container(("w1_trellis", "w1_suh", "w1_svh", "w2_trellis", "w2_suh", "w2_svh"))
@dataclass(frozen=True)
class EXL3RoutedExpertsWeight:
    """Resident stacked EXL3 MUL1 routed expert weights for ungated clamped-ReLU^2 MoE."""

    w1_trellis: torch.Tensor  # [E, H//16, I//16, 16*w1_bits] int16
    w1_suh: torch.Tensor  # [E, H] float16
    w1_svh: torch.Tensor  # [E, I] float16
    w2_trellis: torch.Tensor  # [E, I//16, H//16, 16*w2_bits] int16
    w2_suh: torch.Tensor  # [E, I] float16
    w2_svh: torch.Tensor  # [E, H] float16
    w1_bits: int | float
    w2_bits: int | float
    num_experts: int
    hidden_size: int
    intermediate_size: int
    clamp_scale: float = 16.0
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.w1_trellis.device


@weight_container(
    (
        "buckets",
        "expert_to_bucket",
        "expert_to_slot",
        "expert_to_packed",
        "packed_w1_suh",
        "packed_w1_svh",
        "packed_w2_suh",
        "packed_w2_svh",
    )
)
@dataclass(frozen=True)
class EXL3MixedRateRoutedExpertsWeight:
    """Resident per-expert mixed-bitrate EXL3 MUL1 clamped-ReLU^2 routed expert weights grouped by rate bucket."""

    buckets: tuple[EXL3RoutedExpertsWeight, ...]
    expert_to_bucket: torch.Tensor  # [E] int32
    expert_to_slot: torch.Tensor  # [E] int32
    num_experts: int
    hidden_size: int
    intermediate_size: int
    clamp_scale: float = 16.0
    codebook: str = "mul1"
    expert_to_packed: torch.Tensor | None = None  # [E] int32 bijection into bucket-ordered packed scales
    packed_w1_suh: torch.Tensor | None = None  # [E, H] float16
    packed_w1_svh: torch.Tensor | None = None  # [E, I] float16
    packed_w2_suh: torch.Tensor | None = None  # [E, I] float16
    packed_w2_svh: torch.Tensor | None = None  # [E, H] float16

    @property
    def device(self) -> torch.device:
        return self.expert_to_bucket.device


@triton.jit
def _map_to_packed_ids_kernel(
    ids_ptr,
    e2p_ptr,
    out_ids_ptr,
    valid_tokens_ptr,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    n_elems: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    n_valid = tl.load(valid_tokens_ptr)
    tok = offs // top_k
    eid = tl.load(ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (tok < n_valid) & (eid >= 0) & (eid < num_experts)
    safe_eid = tl.where(valid, eid, 0)
    packed = tl.load(e2p_ptr + safe_eid, mask=valid, other=-1)
    tl.store(out_ids_ptr + offs, tl.where(valid, packed, -1), mask=mask)


@triton.jit
def _remap_mixed_rate_routes_kernel(
    ids_ptr,
    wts_ptr,
    e2b_ptr,
    e2s_ptr,
    out_ids_ptr,
    out_wts_ptr,
    valid_tokens_ptr,
    bucket_id: tl.constexpr,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    n_elems: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    n_valid = tl.load(valid_tokens_ptr)
    tok = offs // top_k
    eid = tl.load(ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (tok < n_valid) & (eid >= 0) & (eid < num_experts)
    safe_eid = tl.where(valid, eid, 0)
    b = tl.load(e2b_ptr + safe_eid, mask=valid, other=-1)
    s = tl.load(e2s_ptr + safe_eid, mask=valid, other=-1)
    hit = valid & (b == bucket_id)
    w = tl.load(wts_ptr + offs, mask=hit, other=0.0)
    tl.store(out_ids_ptr + offs, tl.where(hit, s, -1), mask=mask)
    tl.store(out_wts_ptr + offs, tl.where(hit, w, 0.0), mask=mask)


@triton.jit
def _remap_mixed_rate_routes_batched_kernel(
    ids_ptr,
    wts_ptr,
    e2b_ptr,
    e2s_ptr,
    bucket_sizes_ptr,
    out_ids_ptr,
    out_wts_ptr,
    out_counts_ptr,
    valid_tokens_ptr,
    num_experts: tl.constexpr,
    num_tokens: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b_idx = tl.program_id(0)
    tok = tl.program_id(1)
    n_valid = tl.load(valid_tokens_ptr)
    k_offs = tl.arange(0, BLOCK_K)
    mask = k_offs < top_k
    in_offs = tok * top_k + k_offs
    eid = tl.load(ids_ptr + in_offs, mask=mask, other=-1)
    valid = mask & (tok < n_valid) & (eid >= 0) & (eid < num_experts)
    safe_eid = tl.where(valid, eid, 0)
    b = tl.load(e2b_ptr + safe_eid, mask=valid, other=-1)
    s = tl.load(e2s_ptr + safe_eid, mask=valid, other=-1)
    b_size = tl.load(bucket_sizes_ptr + b_idx)
    hit = valid & (b == b_idx) & (s >= 0) & (s < b_size)
    w = tl.load(wts_ptr + in_offs, mask=hit, other=0.0)
    out_offs = (b_idx * num_tokens + tok) * top_k + k_offs
    tl.store(out_ids_ptr + out_offs, tl.where(hit, s, -1), mask=mask)
    tl.store(out_wts_ptr + out_offs, tl.where(hit, w, 0.0), mask=mask)
    active_cnt = tl.sum(hit.to(tl.int32), axis=0)
    tl.store(out_counts_ptr + b_idx * num_tokens + tok, active_cnt)


@triton.jit
def _reduce_mixed_rate_buckets_fp32_kernel(
    bucket_outs_ptr,
    bucket_counts_ptr,
    out_ptr,
    num_buckets: tl.constexpr,
    num_tokens: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < hidden_size
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for b in tl.static_range(num_buckets):
        cnt = tl.load(bucket_counts_ptr + b * num_tokens + tok)
        if cnt > 0:
            src_offs = (b * num_tokens + tok) * hidden_size + h_offs
            vals = tl.load(bucket_outs_ptr + src_offs, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = acc + vals
    out_offs = tok * hidden_size + h_offs
    tl.store(out_ptr + out_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


class PreparedEXL3RoutedExperts:
    """Prepared CUDA-graph-safe uniform-rate EXL3 clamped-ReLU^2 routed MoE pipeline.

    On SM80/SM86/SM89 with ``tokens <= 8``, dispatches to the 2-kernel fused
    ``.exl3_small_m_moe`` path when shared memory fits. Otherwise executes:
      1. ``pack_topk_routes_by_expert`` on ``topk_ids.reshape(T*K, 1)``
      2. ``had_r_128_expert_pre`` (gather latent * ``w1_suh[e]`` -> H128 -> FP16)
      3. W1 ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      4. ``had_r_128_expert_clamped_relu2_bridge`` (post-W1 H128 * ``w1_svh`` -> ``clamped_relu2`` -> * ``w2_suh`` -> pre-W2 H128)
      5. W2 ``W4A16GemmKernel`` (``trellis_t256``, ``mul1``, ``top_k=1``)
      6. ``had_r_128_expert_post_reduce`` (post-W2 H128 * ``w2_svh`` * ``topk_weights``, summed over ``k`` -> BF16/FP16)
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3RoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
        route_bucket_idx: int | None = None,
        use_active_counts: bool = False,
    ) -> None:
        if (
            hidden.ndim != 2
            or output.shape != hidden.shape
            or hidden.shape[1] != weights.hidden_size
        ):
            raise ValueError(
                f"{name}: PreparedEXL3RoutedExperts requires matching 2D [T, {weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if (
            topk_ids.ndim != 2
            or topk_ids.shape[0] != hidden.shape[0]
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError(
                f"{name}: PreparedEXL3RoutedExperts requires [T, K] topk_ids and topk_weights matching "
                f"T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(
                f"{name}: PreparedEXL3RoutedExperts inputs and output must share one device"
            )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.num_experts = int(weights.num_experts)
        self.top_k = int(topk_ids.shape[1])
        if self.tokens <= 0 or self.top_k <= 0:
            raise ValueError(
                f"{name}: tokens ({self.tokens}) and top_k ({self.top_k}) must be positive"
            )
        self.tk = self.tokens * self.top_k
        self.clamp_scale = float(weights.clamp_scale)
        self.hidden_dtype = hidden.dtype
        self.output_dtype = output.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._moe_block_size = 16
        self._route_bucket_idx = route_bucket_idx
        self._use_active_counts = bool(use_active_counts)

        props = torch.cuda.get_device_properties(self.device)
        total_sms = int(props.multi_processor_count)
        self._sms = max(1, total_sms - int(reserve_sms))
        self._max_smem = int(props.shared_memory_per_block_optin)

        state = _session_state(session)
        self._state = state
        self._pool = state.moe_pool(self.device, workspace)
        self._locks = self._pool.locks

        from .exl3_small_m_gemv import _SMALL_M_SUPPORTED_CCS, _SM8X_MAX_SHARED_BYTES
        from .exl3_small_m_moe import (
            choose_moe_small_m_schedule,
            compile_moe_small_m_w1_bridge,
            compile_moe_small_m_w2_reduce,
            moe_small_m_w1_shared_memory_bytes,
            moe_small_m_w2_shared_memory_bytes,
        )

        cc = (int(props.major), int(props.minor))
        w1_w4a16_supported = _stock_b12x_supports_trellis_bits(weights.w1_bits)
        w2_w4a16_supported = _stock_b12x_supports_trellis_bits(weights.w2_bits)
        needs_small_m_fallback = not (w1_w4a16_supported and w2_w4a16_supported)
        small_m_candidate = (
            cc in _SMALL_M_SUPPORTED_CCS
            and self.tokens >= 1
            and (self.tokens <= _MAX_SMALL_M_MOE_TOKENS or needs_small_m_fallback)
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )
        w1_wk = w2_wk = w2_sk = 1
        chunk_tokens = min(self.tokens, _SMALL_M_MOE_FALLBACK_CHUNK_TOKENS)
        if small_m_candidate:
            w1_wk, w2_wk, w2_sk = choose_moe_small_m_schedule(
                tokens=chunk_tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=self._sms,
            )
            w1_smem = moe_small_m_w1_shared_memory_bytes(
                size_k=self.hidden_size, bits=weights.w1_bits, warps_k=w1_wk
            )
            w2_smem = moe_small_m_w2_shared_memory_bytes(
                bits=weights.w2_bits, warps_k=w2_wk
            )
            self._use_small_m = (
                w1_smem <= _SM8X_MAX_SHARED_BYTES
                and w2_smem <= _SM8X_MAX_SHARED_BYTES
            )
        else:
            self._use_small_m = False

        if needs_small_m_fallback and not self._use_small_m:
            raise ValueError(
                f"{name}: EXL3 routed experts with bitrates (w1={weights.w1_bits}, "
                f"w2={weights.w2_bits}) require exl3_small_m_moe execution because the "
                "installed b12x W4A16 backend does not support them, but the layer "
                f"configuration (cc={cc}, tokens={self.tokens}, H={self.hidden_size}, "
                f"I={self.intermediate_size}, in_dtype={hidden.dtype}, out_dtype={output.dtype}) "
                "does not satisfy the exl3_small_m_moe contract"
            )

        self._pre_in: torch.Tensor | None = None
        self._w1_out: torch.Tensor | None = None
        self._w2_in: torch.Tensor | None = None
        self._w2_out: torch.Tensor | None = None
        self._ones_w: torch.Tensor | None = None
        self._sorted_idx: torch.Tensor | None = None
        self._expert_ids: torch.Tensor | None = None
        self._num_post: torch.Tensor | None = None
        self._expert_offsets: torch.Tensor | None = None
        self._expert_counts: torch.Tensor | None = None
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None
        self._small_m_w1 = None
        self._small_m_w2 = None
        self._small_m_w2_sk = 1
        self._small_m_chunk_tokens = chunk_tokens
        self._w1_launch = None
        self._w2_launch = None
        self._w1_grid_x = 0
        self._w2_grid_x = 0
        self._dummy_i32: torch.Tensor | None = None
        self._dummy_global: torch.Tensor | None = None
        self._w1_b_flat: torch.Tensor | None = None
        self._w2_b_flat: torch.Tensor | None = None

        if self._use_small_m:
            dev_idx = _device_index(self.device)
            in_dtype_name = (
                "bfloat16" if hidden.dtype == torch.bfloat16 else "float16"
            )
            out_dtype_name = (
                "bfloat16" if output.dtype == torch.bfloat16 else "float16"
            )
            self._small_m_w2_sk = w2_sk
            chunk_tk = self._small_m_chunk_tokens * self.top_k
            small_m_partials_elems = chunk_tk * w2_sk * self.hidden_size
            counter_slots = self._small_m_chunk_tokens * (self.hidden_size // 128)
            self._max_m_blocks = self._pool.reserve(
                tk=self.tk,
                hidden=self.hidden_size,
                inter=self.intermediate_size,
                num_experts=self.num_experts,
                moe_block_size=self._moe_block_size,
                small_m_c_tmp_elems=small_m_partials_elems,
                small_m_counters_slots=counter_slots,
            )
            self._small_m_w1 = compile_moe_small_m_w1_bridge(
                self.hidden_size,
                self.intermediate_size,
                self.top_k,
                weights.w1_bits,
                in_dtype_name,
                dev_idx,
                warps_k=w1_wk,
            )
            self._small_m_w2 = compile_moe_small_m_w2_reduce(
                self.intermediate_size,
                self.hidden_size,
                self.top_k,
                weights.w2_bits,
                out_dtype_name,
                dev_idx,
                warps_k=w2_wk,
                split_k=w2_sk,
                use_active_counts=self._use_active_counts,
            )
            register_finalizer(session, self._finalize)
            return

        self._max_m_blocks = self._pool.reserve(
            tk=self.tk,
            hidden=self.hidden_size,
            inter=self.intermediate_size,
            num_experts=self.num_experts,
            moe_block_size=self._moe_block_size,
        )
        if self._route_bucket_idx is not None:
            self._pool.reserve_bucket_routes(
                self._route_bucket_idx,
                max_blocks=self._max_m_blocks,
                moe_block_size=self._moe_block_size,
            )
        from .hadamard import precompile_hadamard_128_expert

        precompile_hadamard_128_expert(
            self.hidden_dtype,
            self.output_dtype,
            self.top_k,
            device=self.device,
        )
        register_finalizer(session, self._finalize)

    def _prepare_w4a16(self) -> None:
        if self._use_small_m or self._w1_launch is not None:
            return
        assert self._pool.c_tmp is not None

        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            pack_topk_routes_by_expert,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import (
            _compile_w4a16_gemm_launch,
        )
        from .hadamard import (
            had_r_128_expert_clamped_relu2_bridge,
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
        )

        # Compile W1 and W2 W4A16 trellis GEMM kernels once pool capacity is finalized.
        route_slots = self._max_m_blocks * self._moe_block_size
        self._w1_launch = _compile_w4a16_gemm_launch(
            size_m=self.tk,
            size_n=self.intermediate_size,
            size_k=self.hidden_size,
            num_experts=self.num_experts,
            top_k=1,
            mul_topk_weights=False,
            moe_block_size=self._moe_block_size,
            max_m_blocks=self._max_m_blocks,
            element_dtype="fp16",
            packed_route_indices=None,
            route_slots=route_slots,
            sms=self._sms,
            max_shared_mem=self._max_smem,
            device=self.device,
            c_tmp=self._pool.c_tmp,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            trellis_bits=self.weights.w1_bits,
            trellis_codebook=self.weights.codebook,
        )
        self._w2_launch = _compile_w4a16_gemm_launch(
            size_m=self.tk,
            size_n=self.hidden_size,
            size_k=self.intermediate_size,
            num_experts=self.num_experts,
            top_k=1,
            mul_topk_weights=False,
            moe_block_size=self._moe_block_size,
            max_m_blocks=self._max_m_blocks,
            element_dtype="fp16",
            packed_route_indices=None,
            route_slots=route_slots,
            sms=self._sms,
            max_shared_mem=self._max_smem,
            device=self.device,
            c_tmp=self._pool.c_tmp,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            trellis_bits=self.weights.w2_bits,
            trellis_codebook=self.weights.codebook,
        )

        self._w1_grid_x = min(
            self._sms * int(self._w1_launch.kernel.blocks_per_sm),
            max(
                self._max_m_blocks
                * (self.intermediate_size // int(self._w1_launch.kernel.tile_n)),
                1,
            ),
        )
        self._w2_grid_x = min(
            self._sms * int(self._w2_launch.kernel.blocks_per_sm),
            max(
                self._max_m_blocks
                * (self.hidden_size // int(self._w2_launch.kernel.tile_n)),
                1,
            ),
        )

        shared = self._state.device_shared(self.device)
        self._dummy_i32 = shared["dummy_scale"]
        self._dummy_global = self._state.device_global_ones(
            self.device, self.num_experts
        )
        self._w1_b_flat = self.weights.w1_trellis.view(torch.int32).reshape(-1)
        self._w2_b_flat = self.weights.w2_trellis.view(torch.int32).reshape(-1)

        # Pre-compile route packing and Hadamard boundary kernels before session.freeze(),
        # reusing bound caller scratch tensors when present.
        assert (
            self._pre_in is not None
            and self._w1_out is not None
            and self._w2_in is not None
            and self._w2_out is not None
        )
        assert (
            self._sorted_idx is not None
            and self._expert_ids is not None
            and self._num_post is not None
        )
        assert self._expert_offsets is not None and self._expert_counts is not None
        if self.topk_ids is not None:
            self.topk_ids.zero_()
            warm_ids = self.topk_ids
        else:
            warm_ids = torch.zeros(
                (self.tokens, self.top_k),
                dtype=self.topk_ids_dtype,
                device=self.device,
            )
        if self.topk_weights is not None:
            self.topk_weights.zero_()
            warm_w = self.topk_weights
        else:
            warm_w = torch.zeros(
                (self.tokens, self.top_k),
                dtype=self.topk_weights_dtype,
                device=self.device,
            )
        if self.hidden is not None:
            self.hidden.zero_()
            warm_x = self.hidden
        else:
            warm_x = torch.zeros(
                (self.tokens, self.hidden_size),
                dtype=self.hidden_dtype,
                device=self.device,
            )
        warm_out = (
            self.output
            if self.output is not None
            else torch.empty(
                (self.tokens, self.hidden_size),
                dtype=self.output_dtype,
                device=self.device,
            )
        )
        pack_topk_routes_by_expert(
            warm_ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
        )
        had_r_128_expert_pre(warm_x, self._pre_in, self.weights.w1_suh, warm_ids)
        had_r_128_expert_clamped_relu2_bridge(
            self._w1_out,
            self._w2_in,
            self.weights.w1_svh,
            self.weights.w2_suh,
            warm_ids,
            clamp_scale=self.clamp_scale,
        )
        had_r_128_expert_post_reduce(
            self._w2_out, warm_out, self.weights.w2_svh, warm_ids, warm_w
        )

    def _bind_views(self) -> None:
        tk, h, inter = self.tk, self.hidden_size, self.intermediate_size
        assert self._pool.c_tmp is not None
        if self._use_small_m:
            chunk_tk = self._small_m_chunk_tokens * self.top_k
            assert (
                self._pool.w2_in is not None
                and self._pool.small_m_counters is not None
            )
            self._w2_in = self._pool.w2_in[: chunk_tk * inter].view(chunk_tk, inter)
            self._small_m_partials = self._pool.c_tmp[
                : chunk_tk * self._small_m_w2_sk * h
            ].view(chunk_tk * self._small_m_w2_sk, h)
            self._small_m_counters = self._pool.small_m_counters
            return
        slots = self._max_m_blocks * self._moe_block_size
        assert self._pool.pre_in is not None and self._pool.w2_out is not None
        assert self._pool.w1_out is not None and self._pool.w2_in is not None
        assert self._pool.ones_w is not None
        assert (
            self._pool.packed_route_indices is not None
            and self._pool.block_expert_ids is not None
        )
        assert self._pool.packed_route_count is not None
        assert (
            self._pool.expert_offsets is not None
            and self._pool.expert_counts is not None
        )
        self._pre_in = self._pool.pre_in[: tk * h].view(tk, h)
        self._w1_out = self._pool.w1_out[: tk * inter].view(tk, inter)
        self._w2_in = self._pool.w2_in[: tk * inter].view(tk, inter)
        self._w2_out = self._pool.w2_out[: tk * h].view(tk, h)
        self._ones_w = self._pool.ones_w[:tk].view(tk, 1)
        if self._route_bucket_idx is not None:
            b_idx = self._route_bucket_idx
            self._sorted_idx = self._pool.bucket_route_indices[b_idx][:slots]
            self._expert_ids = self._pool.bucket_expert_ids[b_idx][
                : self._max_m_blocks
            ]
            self._num_post = self._pool.bucket_route_count[b_idx]
        else:
            self._sorted_idx = self._pool.packed_route_indices[:slots]
            self._expert_ids = self._pool.block_expert_ids[: self._max_m_blocks]
            self._num_post = self._pool.packed_route_count
        self._expert_offsets = self._pool.expert_offsets[: self.num_experts + 1]
        self._expert_counts = self._pool.expert_counts[: self.num_experts]

    def _views_stale(self) -> bool:
        if self._pool.c_tmp is None:
            return True
        if self._use_small_m:
            if (
                self._w2_in is None
                or self._pool.w2_in is None
                or self._small_m_partials is None
                or self._small_m_counters is None
                or self._pool.small_m_counters is None
            ):
                return True
            if (
                self._w2_in.untyped_storage().data_ptr()
                != self._pool.w2_in.untyped_storage().data_ptr()
            ):
                return True
            if (
                self._small_m_partials.untyped_storage().data_ptr()
                != self._pool.c_tmp.untyped_storage().data_ptr()
            ):
                return True
            if (
                self._small_m_counters.untyped_storage().data_ptr()
                != self._pool.small_m_counters.untyped_storage().data_ptr()
            ):
                return True
            return False
        if self._w1_launch is None or self._w2_launch is None:
            return True
        if self._route_bucket_idx is not None:
            b_idx = self._route_bucket_idx
            route_idx_backing = self._pool.bucket_route_indices.get(b_idx)
            expert_ids_backing = self._pool.bucket_expert_ids.get(b_idx)
            route_cnt_backing = self._pool.bucket_route_count.get(b_idx)
        else:
            route_idx_backing = self._pool.packed_route_indices
            expert_ids_backing = self._pool.block_expert_ids
            route_cnt_backing = self._pool.packed_route_count
        pairs = (
            (self._pre_in, self._pool.pre_in),
            (self._w1_out, self._pool.w1_out),
            (self._w2_in, self._pool.w2_in),
            (self._w2_out, self._pool.w2_out),
            (self._ones_w, self._pool.ones_w),
            (self._sorted_idx, route_idx_backing),
            (self._expert_ids, expert_ids_backing),
            (self._num_post, route_cnt_backing),
            (self._expert_offsets, self._pool.expert_offsets),
            (self._expert_counts, self._pool.expert_counts),
        )
        for view, backing in pairs:
            if view is None or backing is None:
                return True
            if view.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr():
                return True
        return False

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()
        self._prepare_w4a16()

    def functional(self, *, session: PreparationSession) -> PreparedEXL3RoutedExperts:
        del session
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def pack_routes(self, ids: torch.Tensor, stream) -> None:
        """Pack routed expert IDs into this operator's prepared block-aligned route table."""
        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            pack_topk_routes_by_expert,
        )

        assert (
            self._sorted_idx is not None
            and self._expert_ids is not None
            and self._num_post is not None
        )
        assert self._expert_offsets is not None and self._expert_counts is not None
        pack_topk_routes_by_expert(
            ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
            stream=stream,
        )

    def launch_w1(self, p_pre, p_w1_out, stream) -> None:
        """Launch the prepared W1 EXL3 trellis GEMM kernel using pre-packed routes."""
        assert self._w1_launch is not None and self._pool.c_tmp is not None
        self._w1_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._w1_b_flat,
            p_w1_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._w1_grid_x,
            stream,
        )

    def launch_w2(self, p_w2_in, p_w2_out, stream) -> None:
        """Launch the prepared W2 EXL3 trellis GEMM kernel using pre-packed routes."""
        assert self._w2_launch is not None and self._pool.c_tmp is not None
        self._w2_launch.kernel.compiled(
            p_w2_in,
            p_w2_in,
            self._w2_b_flat,
            p_w2_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._w2_grid_x,
            stream,
        )

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_active_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del num_valid_tokens
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}, "
                f"got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}, "
                f"got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3RoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if self._views_stale():
            self._finalize()

        if self._use_small_m:
            from .exl3_small_m_moe import run_moe_small_m

            assert (
                self._w2_in is not None
                and self._small_m_partials is not None
                and self._small_m_counters is not None
                and self._small_m_w1 is not None
                and self._small_m_w2 is not None
            )
            if self.tokens <= self._small_m_chunk_tokens:
                return run_moe_small_m(
                    hidden=x,
                    w1_suh=self.weights.w1_suh,
                    w1_trellis=self.weights.w1_trellis,
                    w1_svh=self.weights.w1_svh,
                    w2_suh=self.weights.w2_suh,
                    w2_trellis=self.weights.w2_trellis,
                    w2_svh=self.weights.w2_svh,
                    topk_ids=ids,
                    topk_weights=wts,
                    w2_in=self._w2_in,
                    partials=self._small_m_partials,
                    counters=self._small_m_counters,
                    output=dst,
                    clamp_scale=self.clamp_scale,
                    w1_compiled=self._small_m_w1,
                    w2_compiled=self._small_m_w2,
                    token_active_counts=token_active_counts,
                )
            for start in range(0, self.tokens, self._small_m_chunk_tokens):
                end = min(start + self._small_m_chunk_tokens, self.tokens)
                chunk_flat = (end - start) * self.top_k
                run_moe_small_m(
                    hidden=x[start:end],
                    w1_suh=self.weights.w1_suh,
                    w1_trellis=self.weights.w1_trellis,
                    w1_svh=self.weights.w1_svh,
                    w2_suh=self.weights.w2_suh,
                    w2_trellis=self.weights.w2_trellis,
                    w2_svh=self.weights.w2_svh,
                    topk_ids=ids[start:end],
                    topk_weights=wts[start:end],
                    w2_in=self._w2_in[:chunk_flat],
                    partials=self._small_m_partials,
                    counters=self._small_m_counters,
                    output=dst[start:end],
                    clamp_scale=self.clamp_scale,
                    w1_compiled=self._small_m_w1,
                    w2_compiled=self._small_m_w2,
                    token_active_counts=(
                        None
                        if token_active_counts is None
                        else token_active_counts[start:end]
                    ),
                )
            return dst

        import cutlass
        import cutlass.cute as cute
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr
        from .hadamard import (
            had_r_128_expert_clamped_relu2_bridge,
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
        )

        assert (
            self._pool.c_tmp is not None
            and self._w1_launch is not None
            and self._w2_launch is not None
        )
        assert (
            self._pre_in is not None
            and self._w1_out is not None
            and self._w2_in is not None
            and self._w2_out is not None
        )

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            # 1. Pack (T*K, 1) routes by expert
            self.pack_routes(ids, stream)
            # 2. Pre-W1 per-expert suh * H128
            had_r_128_expert_pre(x, self._pre_in, self.weights.w1_suh, ids)
            # 3. W1 EXL3 trellis GEMM
            p_pre = make_ptr(
                cutlass.Float16,
                self._pre_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w1_out = make_ptr(
                cutlass.Float16,
                self._w1_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.launch_w1(p_pre, p_w1_out, stream)
            # 4. Fused post-W1 H128 * w1_svh -> clamped_relu2 -> * w2_suh -> pre-W2 H128
            had_r_128_expert_clamped_relu2_bridge(
                self._w1_out,
                self._w2_in,
                self.weights.w1_svh,
                self.weights.w2_suh,
                ids,
                clamp_scale=self.clamp_scale,
            )
            # 5. W2 EXL3 trellis GEMM
            p_w2_in = make_ptr(
                cutlass.Float16,
                self._w2_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w2_out = make_ptr(
                cutlass.Float16,
                self._w2_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.launch_w2(p_w2_in, p_w2_out, stream)
            # 6. Fused post-W2 H128 * w2_svh * topk_weights + sum over k -> BF16/FP16
            had_r_128_expert_post_reduce(
                self._w2_out, dst, self.weights.w2_svh, ids, wts
            )
        return dst


class PreparedEXL3MixedRateRoutedExperts:
    """CUDA-graph-safe per-expert mixed-bitrate EXL3 clamped-ReLU^2 routed MoE dispatcher.

    Remaps ``[T, K]`` global expert IDs into per-bucket local IDs (marking
    experts outside the bucket as ``-1`` with weight ``0.0``) using stream-pool
    scratch buffers and dispatches each bitrate bucket through
    ``PreparedEXL3RoutedExperts``. For prefill graphs when contiguous packed
    Hadamard scales are provided, hoists
    ``had_r_128_expert_{pre,clamped_relu2_bridge,post_reduce}`` outside the
    bucket loop so each Hadamard transform executes once per layer without
    per-bucket output accumulation.
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3MixedRateRoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
    ) -> None:
        if not weights.buckets:
            raise ValueError(
                f"{name}: EXL3MixedRateRoutedExpertsWeight requires >= 1 bucket"
            )
        if (
            hidden.ndim != 2
            or output.shape != hidden.shape
            or hidden.shape[1] != weights.hidden_size
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateRoutedExperts requires matching 2D [T, {weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if (
            topk_ids.ndim != 2
            or topk_ids.shape[0] != hidden.shape[0]
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateRoutedExperts requires [T, K] topk_ids and topk_weights "
                f"matching T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateRoutedExperts inputs and output must share one device"
            )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.top_k = int(topk_ids.shape[1])
        self.tk = self.tokens * self.top_k
        self.num_experts = int(weights.num_experts)
        self.clamp_scale = float(weights.clamp_scale)
        self.hidden_dtype = hidden.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.output_dtype = output.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        for tname, tensor in (
            ("expert_to_bucket", weights.expert_to_bucket),
            ("expert_to_slot", weights.expert_to_slot),
        ):
            if (
                tensor.ndim != 1
                or tuple(tensor.shape) != (self.num_experts,)
                or tensor.dtype != torch.int32
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name}: {tname} must be contiguous int32 [{self.num_experts}] on {self.device}, "
                    f"got {tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
                )

        for b_idx, bw in enumerate(weights.buckets):
            if (
                bw.hidden_size != self.hidden_size
                or bw.intermediate_size != self.intermediate_size
                or str(bw.codebook).strip().lower()
                != str(weights.codebook).strip().lower()
                or float(bw.clamp_scale) != self.clamp_scale
            ):
                raise ValueError(
                    f"{name}: bucket {b_idx} metadata differs from mixed-rate container"
                )

        has_packed_scales = (
            weights.expert_to_packed is not None
            and weights.packed_w1_suh is not None
            and weights.packed_w1_svh is not None
            and weights.packed_w2_suh is not None
            and weights.packed_w2_svh is not None
        )
        if has_packed_scales:
            e2p = weights.expert_to_packed
            assert e2p is not None
            if (
                e2p.ndim != 1
                or tuple(e2p.shape) != (self.num_experts,)
                or e2p.dtype != torch.int32
                or not e2p.is_contiguous()
                or e2p.device != self.device
            ):
                raise ValueError(
                    f"{name}: expert_to_packed must be contiguous int32 [{self.num_experts}] on {self.device}, "
                    f"got {e2p.dtype} {tuple(e2p.shape)} on {e2p.device}"
                )
            for sname, stensor, exp_shape in (
                (
                    "packed_w1_suh",
                    weights.packed_w1_suh,
                    (self.num_experts, self.hidden_size),
                ),
                (
                    "packed_w1_svh",
                    weights.packed_w1_svh,
                    (self.num_experts, self.intermediate_size),
                ),
                (
                    "packed_w2_suh",
                    weights.packed_w2_suh,
                    (self.num_experts, self.intermediate_size),
                ),
                (
                    "packed_w2_svh",
                    weights.packed_w2_svh,
                    (self.num_experts, self.hidden_size),
                ),
            ):
                assert stensor is not None
                if (
                    stensor.ndim != 2
                    or tuple(stensor.shape) != exp_shape
                    or stensor.dtype != torch.float16
                    or not stensor.is_contiguous()
                    or stensor.device != self.device
                ):
                    raise ValueError(
                        f"{name}: {sname} must be contiguous float16 {exp_shape} on {self.device}, "
                        f"got {stensor.dtype} {tuple(stensor.shape)} on {stensor.device}"
                    )

        props = torch.cuda.get_device_properties(self.device)
        from .exl3_small_m_gemv import _SMALL_M_SUPPORTED_CCS, _SM8X_MAX_SHARED_BYTES
        from .exl3_small_m_moe import (
            choose_moe_small_m_schedule,
            moe_small_m_w1_shared_memory_bytes,
            moe_small_m_w2_shared_memory_bytes,
        )

        cc = (int(props.major), int(props.minor))
        eff_sms = max(1, int(props.multi_processor_count) - int(reserve_sms))
        all_small_m = (
            cc in _SMALL_M_SUPPORTED_CCS
            and 1 <= self.tokens <= _MAX_SMALL_M_MOE_TOKENS
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )
        if all_small_m:
            w1_wk, w2_wk, _ = choose_moe_small_m_schedule(
                tokens=self.tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=eff_sms,
            )
            all_small_m = all(
                moe_small_m_w1_shared_memory_bytes(
                    size_k=self.hidden_size, bits=bw.w1_bits, warps_k=w1_wk
                )
                <= _SM8X_MAX_SHARED_BYTES
                and moe_small_m_w2_shared_memory_bytes(
                    bits=bw.w2_bits, warps_k=w2_wk
                )
                <= _SM8X_MAX_SHARED_BYTES
                for bw in weights.buckets
            )

        all_w4a16_supported = all(
            _stock_b12x_supports_trellis_bits(bw.w1_bits)
            and _stock_b12x_supports_trellis_bits(bw.w2_bits)
            for bw in weights.buckets
        )
        self._hoist_hadamard = (
            (not all_small_m) and has_packed_scales and all_w4a16_supported
        )
        self._use_batched_small_m = all_small_m and len(weights.buckets) > 1
        self._needs_fp32_bucket_accum = (
            (not self._hoist_hadamard)
            and (not self._use_batched_small_m)
            and len(weights.buckets) > 1
        )
        self._num_buckets = len(weights.buckets)
        self._bucket_sizes: torch.Tensor | None = None
        if self._use_batched_small_m:
            with retained_storage_context():
                self._bucket_sizes = torch.tensor(
                    [int(bw.num_experts) for bw in weights.buckets],
                    dtype=torch.int32,
                    device=self.device,
                )

        state = _session_state(session)
        self._pool = state.moe_pool(self.device, workspace)
        self._pool.reserve_mixed_rate(
            tk=self.tk,
            out_elems=(
                0 if self._hoist_hadamard else self.tokens * self.hidden_size
            ),
            out_dtype=(
                None if self._hoist_hadamard else self.output_dtype
            ),
            accum_f32_elems=(
                self.tokens * self.hidden_size if self._needs_fp32_bucket_accum else 0
            ),
            batched_buckets=self._num_buckets if self._use_batched_small_m else 0,
            batched_tokens=self.tokens if self._use_batched_small_m else 0,
            batched_out_elems=(
                self._num_buckets * self.tokens * self.hidden_size
                if self._use_batched_small_m
                else 0
            ),
        )
        self._bucket_ids: torch.Tensor | None = None
        self._bucket_weights: torch.Tensor | None = None
        self._packed_ids: torch.Tensor | None = None
        self._bucket_out: torch.Tensor | None = None
        self._bucket_accum_f32: torch.Tensor | None = None
        self._batched_bucket_ids: torch.Tensor | None = None
        self._batched_bucket_weights: torch.Tensor | None = None
        self._batched_bucket_counts: torch.Tensor | None = None
        self._batched_bucket_out: torch.Tensor | None = None

        self._pool.ensure_remap_allocated()
        self._bind_pool_views()

        if self._use_batched_small_m:
            assert (
                self._batched_bucket_ids is not None
                and self._batched_bucket_weights is not None
                and self._batched_bucket_counts is not None
                and self._batched_bucket_out is not None
                and self._bucket_sizes is not None
            )
            self._bucket_ops = tuple(
                PreparedEXL3RoutedExperts(
                    hidden,
                    bw,
                    self._batched_bucket_ids[b_idx],
                    self._batched_bucket_weights[b_idx],
                    self._batched_bucket_out[b_idx],
                    session=session,
                    name=f"{name}.bucket_{b_idx}",
                    workspace=workspace,
                    reserve_sms=reserve_sms,
                    use_active_counts=True,
                )
                for b_idx, bw in enumerate(weights.buckets)
            )
            block_k = max(16, int(triton.next_power_of_2(self.top_k)))
            with retained_storage_context():
                self._default_valid_tokens = torch.tensor(
                    [self.tokens], dtype=torch.int32, device=self.device
                )
            self._batched_remap_grid = (self._num_buckets, self.tokens, 1)
            self._batched_remap_opts = dict(
                num_experts=self.num_experts,
                num_tokens=self.tokens,
                top_k=self.top_k,
                BLOCK_K=block_k,
                num_warps=1,
            )
            self._batched_remap_compiled = prepare_triton(
                _remap_mixed_rate_routes_batched_kernel,
                (
                    topk_ids,
                    topk_weights,
                    weights.expert_to_bucket,
                    weights.expert_to_slot,
                    self._bucket_sizes,
                    self._batched_bucket_ids,
                    self._batched_bucket_weights,
                    self._batched_bucket_counts,
                    self._default_valid_tokens,
                ),
                self._batched_remap_grid,
                **self._batched_remap_opts,
            ).compiled
            block_h = 256
            self._batched_reduce_grid = (
                self.tokens,
                triton.cdiv(self.hidden_size, block_h),
                1,
            )
            self._batched_reduce_opts = dict(
                num_buckets=self._num_buckets,
                num_tokens=self.tokens,
                hidden_size=self.hidden_size,
                BLOCK_H=block_h,
                num_warps=4,
            )
            reduce_target = (
                output
                if (output.is_contiguous() and int(output.data_ptr()) % 16 == 0)
                else self._bucket_out
            )
            assert reduce_target is not None
            self._batched_reduce_compiled = prepare_triton(
                _reduce_mixed_rate_buckets_fp32_kernel,
                (
                    self._batched_bucket_out,
                    self._batched_bucket_counts,
                    reduce_target,
                ),
                self._batched_reduce_grid,
                **self._batched_reduce_opts,
            ).compiled
            self._remap_grid = None
            self._remap_opts = ()
            self._remap_compiled = ()
            self._pack_id_opts = None
            self._pack_id_compiled = None
            register_finalizer(session, self._finalize)
            return

        assert self._bucket_ids is not None and self._bucket_weights is not None
        self._batched_remap_grid = None
        self._batched_remap_opts = None
        self._batched_remap_compiled = None
        self._batched_reduce_grid = None
        self._batched_reduce_opts = None
        self._batched_reduce_compiled = None

        self._bucket_ops = tuple(
            PreparedEXL3RoutedExperts(
                hidden,
                bw,
                self._bucket_ids,
                self._bucket_weights,
                output
                if (self._hoist_hadamard or not self._needs_fp32_bucket_accum)
                else self._bucket_out,
                session=session,
                name=f"{name}.bucket_{b_idx}",
                workspace=workspace,
                reserve_sms=reserve_sms,
                route_bucket_idx=b_idx if self._hoist_hadamard else None,
            )
            for b_idx, bw in enumerate(weights.buckets)
        )
        with retained_storage_context():
            self._default_valid_tokens = torch.tensor(
                [self.tokens], dtype=torch.int32, device=self.device
            )
        block = 256
        self._remap_grid = (triton.cdiv(self.tk, block), 1, 1)
        self._remap_opts = tuple(
            dict(
                bucket_id=b_idx,
                num_experts=self.num_experts,
                top_k=self.top_k,
                n_elems=self.tk,
                BLOCK=block,
                num_warps=4,
            )
            for b_idx in range(len(weights.buckets))
        )
        self._remap_compiled = tuple(
            prepare_triton(
                _remap_mixed_rate_routes_kernel,
                (
                    topk_ids,
                    topk_weights,
                    weights.expert_to_bucket,
                    weights.expert_to_slot,
                    self._bucket_ids,
                    self._bucket_weights,
                    self._default_valid_tokens,
                ),
                self._remap_grid,
                **opts,
            ).compiled
            for opts in self._remap_opts
        )
        self._pack_id_opts: dict[str, int] | None = None
        self._pack_id_compiled = None
        if self._hoist_hadamard:
            assert self._packed_ids is not None and weights.expert_to_packed is not None
            self._pack_id_opts = dict(
                num_experts=self.num_experts,
                top_k=self.top_k,
                n_elems=self.tk,
                BLOCK=block,
                num_warps=4,
            )
            self._pack_id_compiled = prepare_triton(
                _map_to_packed_ids_kernel,
                (
                    topk_ids,
                    weights.expert_to_packed,
                    self._packed_ids,
                    self._default_valid_tokens,
                ),
                self._remap_grid,
                **self._pack_id_opts,
            ).compiled
        register_finalizer(session, self._finalize)

    def _bind_pool_views(self) -> None:
        if self._use_batched_small_m:
            assert (
                self._pool.batched_bucket_ids is not None
                and self._pool.batched_bucket_weights is not None
                and self._pool.batched_bucket_counts is not None
            )
            b_tk = self._num_buckets * self.tk
            self._batched_bucket_ids = self._pool.batched_bucket_ids[:b_tk].view(
                self._num_buckets, self.tokens, self.top_k
            )
            self._batched_bucket_weights = self._pool.batched_bucket_weights[:b_tk].view(
                self._num_buckets, self.tokens, self.top_k
            )
            b_tok = self._num_buckets * self.tokens
            self._batched_bucket_counts = self._pool.batched_bucket_counts[:b_tok].view(
                self._num_buckets, self.tokens
            )
            backing_batched = self._pool.batched_bucket_out_by_dtype[self.output_dtype]
            b_out = self._num_buckets * self.tokens * self.hidden_size
            self._batched_bucket_out = backing_batched[:b_out].view(
                self._num_buckets, self.tokens, self.hidden_size
            )
            backing_out = self._pool.bucket_out_by_dtype[self.output_dtype]
            self._bucket_out = backing_out[: self.tokens * self.hidden_size].view(
                self.tokens, self.hidden_size
            )
            return
        assert (
            self._pool.bucket_ids is not None
            and self._pool.bucket_weights is not None
        )
        self._bucket_ids = self._pool.bucket_ids[: self.tk].view(
            self.tokens, self.top_k
        )
        self._bucket_weights = self._pool.bucket_weights[: self.tk].view(
            self.tokens, self.top_k
        )
        if self._pool.packed_ids is not None:
            self._packed_ids = self._pool.packed_ids[: self.tk].view(
                self.tokens, self.top_k
            )
        if not self._hoist_hadamard:
            backing_out = self._pool.bucket_out_by_dtype[self.output_dtype]
            self._bucket_out = backing_out[: self.tokens * self.hidden_size].view(
                self.tokens, self.hidden_size
            )
            if self._needs_fp32_bucket_accum:
                assert self._pool.bucket_accum_f32 is not None
                self._bucket_accum_f32 = self._pool.bucket_accum_f32[
                    : self.tokens * self.hidden_size
                ].view(self.tokens, self.hidden_size)

    def _views_stale(self) -> bool:
        if self._use_batched_small_m:
            backing_batched = self._pool.batched_bucket_out_by_dtype.get(
                self.output_dtype
            )
            backing_out = self._pool.bucket_out_by_dtype.get(self.output_dtype)
            if (
                self._batched_bucket_ids is None
                or self._pool.batched_bucket_ids is None
                or self._batched_bucket_ids.untyped_storage().data_ptr()
                != self._pool.batched_bucket_ids.untyped_storage().data_ptr()
                or self._batched_bucket_weights is None
                or self._pool.batched_bucket_weights is None
                or self._batched_bucket_weights.untyped_storage().data_ptr()
                != self._pool.batched_bucket_weights.untyped_storage().data_ptr()
                or self._batched_bucket_counts is None
                or self._pool.batched_bucket_counts is None
                or self._batched_bucket_counts.untyped_storage().data_ptr()
                != self._pool.batched_bucket_counts.untyped_storage().data_ptr()
                or self._batched_bucket_out is None
                or backing_batched is None
                or self._batched_bucket_out.untyped_storage().data_ptr()
                != backing_batched.untyped_storage().data_ptr()
                or self._bucket_out is None
                or backing_out is None
                or self._bucket_out.untyped_storage().data_ptr()
                != backing_out.untyped_storage().data_ptr()
            ):
                return True
            return any(op._views_stale() for op in self._bucket_ops)
        if (
            self._bucket_ids is None
            or self._pool.bucket_ids is None
            or self._bucket_ids.untyped_storage().data_ptr()
            != self._pool.bucket_ids.untyped_storage().data_ptr()
            or self._bucket_weights is None
            or self._pool.bucket_weights is None
            or self._bucket_weights.untyped_storage().data_ptr()
            != self._pool.bucket_weights.untyped_storage().data_ptr()
        ):
            return True
        if self._hoist_hadamard:
            if (
                self._packed_ids is None
                or self._pool.packed_ids is None
                or self._packed_ids.untyped_storage().data_ptr()
                != self._pool.packed_ids.untyped_storage().data_ptr()
            ):
                return True
        else:
            backing_out = self._pool.bucket_out_by_dtype.get(self.output_dtype)
            if (
                self._bucket_out is None
                or backing_out is None
                or self._bucket_out.untyped_storage().data_ptr()
                != backing_out.untyped_storage().data_ptr()
            ):
                return True
            if self._needs_fp32_bucket_accum:
                if (
                    self._bucket_accum_f32 is None
                    or self._pool.bucket_accum_f32 is None
                    or self._bucket_accum_f32.untyped_storage().data_ptr()
                    != self._pool.bucket_accum_f32.untyped_storage().data_ptr()
                ):
                    return True
        return any(op._views_stale() for op in self._bucket_ops)

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_pool_views()
        for op in self._bucket_ops:
            if op._views_stale():
                op._finalize()

    def functional(
        self, *, session: PreparationSession
    ) -> PreparedEXL3MixedRateRoutedExperts:
        for op in self._bucket_ops:
            op.functional(session=session)
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_active_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateRoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
            or not ids.is_contiguous()
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateRoutedExperts expects contiguous {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}, "
                f"got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
            or not wts.is_contiguous()
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateRoutedExperts expects contiguous {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}, "
                f"got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateRoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if self._views_stale():
            self._finalize()

        e2b = self.weights.expert_to_bucket
        e2s = self.weights.expert_to_slot

        if self._use_batched_small_m:
            assert (
                self._batched_bucket_ids is not None
                and self._batched_bucket_weights is not None
                and self._batched_bucket_counts is not None
                and self._batched_bucket_out is not None
                and self._bucket_sizes is not None
                and self._batched_remap_grid is not None
                and self._batched_remap_opts is not None
                and self._batched_reduce_grid is not None
                and self._batched_reduce_opts is not None
            )
            n_valid_ptr = (
                num_valid_tokens
                if num_valid_tokens is not None
                else self._default_valid_tokens
            )
            launch_triton(
                _remap_mixed_rate_routes_batched_kernel,
                self._batched_remap_compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_sizes,
                    self._batched_bucket_ids,
                    self._batched_bucket_weights,
                    self._batched_bucket_counts,
                    n_valid_ptr,
                ),
                self._batched_remap_grid,
                **self._batched_remap_opts,
            )
            for b_idx, op in enumerate(self._bucket_ops):
                op(
                    x,
                    self._batched_bucket_ids[b_idx],
                    self._batched_bucket_weights[b_idx],
                    output=self._batched_bucket_out[b_idx],
                    num_valid_tokens=num_valid_tokens,
                    token_active_counts=self._batched_bucket_counts[b_idx],
                )
            direct_dst = dst.is_contiguous() and int(dst.data_ptr()) % 16 == 0
            assert self._bucket_out is not None
            reduce_dst = dst if direct_dst else self._bucket_out
            launch_triton(
                _reduce_mixed_rate_buckets_fp32_kernel,
                self._batched_reduce_compiled,
                (
                    self._batched_bucket_out,
                    self._batched_bucket_counts,
                    reduce_dst,
                ),
                self._batched_reduce_grid,
                **self._batched_reduce_opts,
            )
            if not direct_dst:
                dst.copy_(reduce_dst)
            return dst

        assert self._bucket_ids is not None and self._bucket_weights is not None

        if self._hoist_hadamard:
            import cutlass
            import cutlass.cute as cute
            from b12x._lib.utils.device import current_cuda_stream
            from b12x._lib.utils.pointers import make_ptr
            from .hadamard import (
                had_r_128_expert_clamped_relu2_bridge,
                had_r_128_expert_post_reduce,
                had_r_128_expert_pre,
            )

            assert self._packed_ids is not None and self._pack_id_opts is not None
            assert self.weights.expert_to_packed is not None
            assert (
                self.weights.packed_w1_suh is not None
                and self.weights.packed_w1_svh is not None
                and self.weights.packed_w2_suh is not None
                and self.weights.packed_w2_svh is not None
            )
            op0 = self._bucket_ops[0]
            assert (
                op0._pre_in is not None
                and op0._w1_out is not None
                and op0._w2_in is not None
                and op0._w2_out is not None
            )

            stream = current_cuda_stream()
            n_valid_ptr = (
                num_valid_tokens
                if num_valid_tokens is not None
                else self._default_valid_tokens
            )
            launch_triton(
                _map_to_packed_ids_kernel,
                self._pack_id_compiled,
                (ids, self.weights.expert_to_packed, self._packed_ids, n_valid_ptr),
                self._remap_grid,
                **self._pack_id_opts,
            )
            for op, compiled, opts in zip(
                self._bucket_ops, self._remap_compiled, self._remap_opts, strict=True
            ):
                launch_triton(
                    _remap_mixed_rate_routes_kernel,
                    compiled,
                    (
                        ids,
                        wts,
                        e2b,
                        e2s,
                        self._bucket_ids,
                        self._bucket_weights,
                        n_valid_ptr,
                    ),
                    self._remap_grid,
                    **opts,
                )
                op.pack_routes(self._bucket_ids, stream)

            p_pre = make_ptr(
                cutlass.Float16,
                op0._pre_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w1_out = make_ptr(
                cutlass.Float16,
                op0._w1_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w2_in = make_ptr(
                cutlass.Float16,
                op0._w2_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w2_out = make_ptr(
                cutlass.Float16,
                op0._w2_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

            had_r_128_expert_pre(
                x, op0._pre_in, self.weights.packed_w1_suh, self._packed_ids
            )
            for op in self._bucket_ops:
                op.launch_w1(p_pre, p_w1_out, stream)

            had_r_128_expert_clamped_relu2_bridge(
                op0._w1_out,
                op0._w2_in,
                self.weights.packed_w1_svh,
                self.weights.packed_w2_suh,
                self._packed_ids,
                clamp_scale=self.clamp_scale,
            )
            for op in self._bucket_ops:
                op.launch_w2(p_w2_in, p_w2_out, stream)

            had_r_128_expert_post_reduce(
                op0._w2_out, dst, self.weights.packed_w2_svh, self._packed_ids, wts
            )
            return dst

        assert self._bucket_out is not None
        n_valid_ptr = (
            num_valid_tokens
            if num_valid_tokens is not None
            else self._default_valid_tokens
        )
        if not self._needs_fp32_bucket_accum:
            op, compiled, opts = (
                self._bucket_ops[0],
                self._remap_compiled[0],
                self._remap_opts[0],
            )
            launch_triton(
                _remap_mixed_rate_routes_kernel,
                compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_ids,
                    self._bucket_weights,
                    n_valid_ptr,
                ),
                self._remap_grid,
                **opts,
            )
            op(
                x,
                self._bucket_ids,
                self._bucket_weights,
                output=dst,
                num_valid_tokens=num_valid_tokens,
            )
            return dst

        assert self._bucket_accum_f32 is not None
        self._bucket_accum_f32.zero_()
        for op, compiled, opts in zip(
            self._bucket_ops, self._remap_compiled, self._remap_opts, strict=True
        ):
            launch_triton(
                _remap_mixed_rate_routes_kernel,
                compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_ids,
                    self._bucket_weights,
                    n_valid_ptr,
                ),
                self._remap_grid,
                **opts,
            )
            op(
                x,
                self._bucket_ids,
                self._bucket_weights,
                output=self._bucket_out,
                num_valid_tokens=num_valid_tokens,
            )
            self._bucket_accum_f32.add_(self._bucket_out)
        dst.copy_(self._bucket_accum_f32)
        return dst


@weight_container(
    (
        "gate_trellis",
        "gate_suh",
        "gate_svh",
        "up_trellis",
        "up_suh",
        "up_svh",
        "down_trellis",
        "down_suh",
        "down_svh",
    )
)
@dataclass(frozen=True)
class EXL3SwiGLURoutedExpertsWeight:
    """Resident uniform-bitrate EXL3 MUL1 SwiGLU routed expert weights for one MoE layer."""

    gate_trellis: torch.Tensor  # [E, H//16, I//16, 16*gate_bits] int16
    gate_suh: torch.Tensor  # [E, H] float16
    gate_svh: torch.Tensor  # [E, I] float16
    up_trellis: torch.Tensor  # [E, H//16, I//16, 16*up_bits] int16
    up_suh: torch.Tensor  # [E, H] float16
    up_svh: torch.Tensor  # [E, I] float16
    down_trellis: torch.Tensor  # [E, I//16, H//16, 16*down_bits] int16
    down_suh: torch.Tensor  # [E, I] float16
    down_svh: torch.Tensor  # [E, H] float16
    gate_bits: int | float
    up_bits: int | float
    down_bits: int | float
    num_experts: int
    hidden_size: int
    intermediate_size: int
    codebook: str = "mul1"

    @property
    def device(self) -> torch.device:
        return self.gate_trellis.device


@weight_container(
    (
        "buckets",
        "expert_to_bucket",
        "expert_to_slot",
        "expert_to_packed",
        "packed_gate_suh",
        "packed_gate_svh",
        "packed_up_suh",
        "packed_up_svh",
        "packed_down_suh",
        "packed_down_svh",
    )
)
@dataclass(frozen=True)
class EXL3MixedRateSwiGLURoutedExpertsWeight:
    """Resident per-expert mixed-bitrate EXL3 MUL1 SwiGLU routed expert weights grouped by rate bucket."""

    buckets: tuple[Any, ...]
    expert_to_bucket: torch.Tensor  # [E] int32
    expert_to_slot: torch.Tensor  # [E] int32
    num_experts: int
    hidden_size: int
    intermediate_size: int
    codebook: str = "mul1"
    expert_to_packed: torch.Tensor | None = None  # [E] int32
    packed_gate_suh: torch.Tensor | None = None  # [E, H] float16
    packed_gate_svh: torch.Tensor | None = None  # [E, I] float16
    packed_up_suh: torch.Tensor | None = None  # [E, H] float16
    packed_up_svh: torch.Tensor | None = None  # [E, I] float16
    packed_down_suh: torch.Tensor | None = None  # [E, I] float16
    packed_down_svh: torch.Tensor | None = None  # [E, H] float16

    @property
    def device(self) -> torch.device:
        return self.expert_to_bucket.device


class PreparedEXL3SwiGLURoutedExperts:
    """Prepared CUDA-graph-safe uniform-rate EXL3 SwiGLU routed MoE pipeline.

    On SM80/SM86/SM89 with ``tokens <= 16``, dispatches to the 2-kernel fused
    ``.exl3_small_m_moe`` SwiGLU W13+bridge and W2+reduce kernels. For larger
    prefill shapes, dispatches MUL1 bitrates (``1..6`` bpw on SM86/SM89 and
    ``1`` bpw on SM80) to ``EXL3Mul1GroupedGemmKernel`` (``BM=32``) or ``b12x``
    W4A16 grouped GEMMs with ``had_r_128_expert_{pre,swiglu_bridge,post_reduce}``.
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3SwiGLURoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
        route_bucket_idx: int | None = None,
        use_active_counts: bool = False,
    ) -> None:
        if (
            hidden.ndim != 2
            or output.shape != hidden.shape
            or hidden.shape[1] != weights.hidden_size
        ):
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires matching 2D [T, {weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if (
            topk_ids.ndim != 2
            or topk_ids.shape[0] != hidden.shape[0]
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts requires [T, K] topk_ids and topk_weights matching "
                f"T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(
                f"{name}: PreparedEXL3SwiGLURoutedExperts inputs and output must share one device"
            )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.num_experts = int(weights.num_experts)
        self.top_k = int(topk_ids.shape[1])
        if self.tokens <= 0 or self.top_k <= 0:
            raise ValueError(
                f"{name}: tokens ({self.tokens}) and top_k ({self.top_k}) must be positive"
            )
        self.tk = self.tokens * self.top_k
        self.hidden_dtype = hidden.dtype
        self.output_dtype = output.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        self._route_bucket_idx = route_bucket_idx
        self._use_active_counts = bool(use_active_counts)

        props = torch.cuda.get_device_properties(self.device)
        total_sms = int(props.multi_processor_count)
        self._sms = max(1, total_sms - int(reserve_sms))
        self._max_smem = int(props.shared_memory_per_block_optin)

        state = _session_state(session)
        self._state = state
        self._pool = state.moe_pool(self.device, workspace)
        self._locks = self._pool.locks

        from .exl3_1bit_grouped_gemm import _MUL1_GROUPED_BITS
        from .exl3_small_m_gemv import _SMALL_M_SUPPORTED_CCS, _SM8X_MAX_SHARED_BYTES
        from .exl3_small_m_moe import (
            choose_moe_small_m_swiglu_schedule,
            compile_moe_small_m_swiglu_w13_bridge,
            compile_moe_small_m_w2_reduce,
            moe_small_m_swiglu_w13_partials_elements,
            moe_small_m_swiglu_w13_shared_memory_bytes,
            moe_small_m_w2_shared_memory_bytes,
        )

        cc = (int(props.major), int(props.minor))

        def _use_mul1_grouped(bits: int | float) -> bool:
            if (
                self.hidden_size % 128 != 0
                or self.intermediate_size % 128 != 0
                or str(weights.codebook).strip().lower() != "mul1"
            ):
                return False
            try:
                canon = _normalize_exl3_bits(bits, allowed=EXL3_EXPERT_BITS)
            except ValueError:
                return False
            if type(canon) is int and canon == 1:
                return cc in _SMALL_M_SUPPORTED_CCS
            return cc in ((8, 6), (8, 9)) and any(
                type(v) is type(canon) and v == canon for v in _MUL1_GROUPED_BITS
            )

        self._use_mul1_grouped_gate = _use_mul1_grouped(weights.gate_bits)
        self._use_mul1_grouped_up = _use_mul1_grouped(weights.up_bits)
        self._use_mul1_grouped_down = _use_mul1_grouped(weights.down_bits)
        self._moe_block_size = (
            32
            if (
                self._use_mul1_grouped_gate
                or self._use_mul1_grouped_up
                or self._use_mul1_grouped_down
            )
            else 16
        )

        w4a16_supported = all(
            _stock_b12x_supports_trellis_bits(b) or _use_mul1_grouped(b)
            for b in (weights.gate_bits, weights.up_bits, weights.down_bits)
        )
        needs_small_m_fallback = not w4a16_supported
        small_m_candidate = (
            cc in _SMALL_M_SUPPORTED_CCS
            and self.tokens >= 1
            and (self.tokens <= _MAX_SMALL_M_MOE_TOKENS or needs_small_m_fallback)
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )
        w13_wk = w13_sk = w2_wk = w2_sk = 1
        chunk_tokens = min(self.tokens, _SMALL_M_MOE_FALLBACK_CHUNK_TOKENS)
        if small_m_candidate:
            w13_wk, w13_sk, w2_wk, w2_sk = choose_moe_small_m_swiglu_schedule(
                tokens=chunk_tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=self._sms,
            )
            w13_smem = moe_small_m_swiglu_w13_shared_memory_bytes(
                size_k=self.hidden_size,
                gate_bits=weights.gate_bits,
                up_bits=weights.up_bits,
                warps_k=w13_wk,
                split_k=w13_sk,
            )
            w2_smem = moe_small_m_w2_shared_memory_bytes(
                bits=weights.down_bits, warps_k=w2_wk
            )
            self._use_small_m = (
                w13_smem <= _SM8X_MAX_SHARED_BYTES
                and w2_smem <= _SM8X_MAX_SHARED_BYTES
            )
        else:
            self._use_small_m = False

        if needs_small_m_fallback and not self._use_small_m:
            raise ValueError(
                f"{name}: EXL3 SwiGLU routed experts with bitrates "
                f"(gate={weights.gate_bits}, up={weights.up_bits}, down={weights.down_bits}) "
                "require exl3_small_m_moe execution because the installed b12x W4A16 backend "
                f"does not support them, but configuration (cc={cc}, tokens={self.tokens}, "
                f"H={self.hidden_size}, I={self.intermediate_size}) is ineligible"
            )

        self._pre_in: torch.Tensor | None = None
        self._w1_out: torch.Tensor | None = None
        self._w1_up_out: torch.Tensor | None = None
        self._w2_in: torch.Tensor | None = None
        self._w2_out: torch.Tensor | None = None
        self._ones_w: torch.Tensor | None = None
        self._sorted_idx: torch.Tensor | None = None
        self._expert_ids: torch.Tensor | None = None
        self._num_post: torch.Tensor | None = None
        self._expert_offsets: torch.Tensor | None = None
        self._expert_counts: torch.Tensor | None = None
        self._small_m_partials: torch.Tensor | None = None
        self._small_m_counters: torch.Tensor | None = None
        self._w13_counters: torch.Tensor | None = None
        self._small_m_w13 = None
        self._small_m_w2 = None
        self._small_m_w13_sk = 1
        self._small_m_w2_sk = 1
        self._small_m_chunk_tokens = chunk_tokens
        self._gate_launch = None
        self._up_launch = None
        self._down_launch = None
        self._gate_1bit = None
        self._up_1bit = None
        self._down_1bit = None
        self._gate_grid_x = 0
        self._up_grid_x = 0
        self._down_grid_x = 0
        self._dummy_i32: torch.Tensor | None = None
        self._dummy_global: torch.Tensor | None = None
        self._gate_b_flat: torch.Tensor | None = None
        self._up_b_flat: torch.Tensor | None = None
        self._down_b_flat: torch.Tensor | None = None

        if self._use_small_m:
            dev_idx = _device_index(self.device)
            in_dtype_name = (
                "bfloat16" if hidden.dtype == torch.bfloat16 else "float16"
            )
            out_dtype_name = (
                "bfloat16" if output.dtype == torch.bfloat16 else "float16"
            )
            self._small_m_w13_sk = w13_sk
            self._small_m_w2_sk = w2_sk
            chunk_tk = self._small_m_chunk_tokens * self.top_k
            w13_partials_elems = moe_small_m_swiglu_w13_partials_elements(
                num_flat_rows=chunk_tk,
                intermediate_size=self.intermediate_size,
                split_k=w13_sk,
            )
            w2_partials_elems = chunk_tk * w2_sk * self.hidden_size
            counter_slots = self._small_m_chunk_tokens * (self.hidden_size // 128)
            w13_counter_slots = (
                chunk_tk * (self.intermediate_size // 128) if w13_sk > 1 else 0
            )
            self._max_m_blocks = self._pool.reserve(
                tk=self.tk,
                hidden=self.hidden_size,
                inter=self.intermediate_size,
                num_experts=self.num_experts,
                moe_block_size=self._moe_block_size,
                small_m_c_tmp_elems=max(w13_partials_elems, w2_partials_elems),
                small_m_counters_slots=counter_slots,
                w13_counters_slots=w13_counter_slots,
            )
            self._small_m_w13 = compile_moe_small_m_swiglu_w13_bridge(
                self.hidden_size,
                self.intermediate_size,
                self.top_k,
                weights.gate_bits,
                weights.up_bits,
                in_dtype_name,
                dev_idx,
                warps_k=w13_wk,
                split_k=w13_sk,
            )
            self._small_m_w2 = compile_moe_small_m_w2_reduce(
                self.intermediate_size,
                self.hidden_size,
                self.top_k,
                weights.down_bits,
                out_dtype_name,
                dev_idx,
                warps_k=w2_wk,
                split_k=w2_sk,
                use_active_counts=self._use_active_counts,
            )
            register_finalizer(session, self._finalize)
            return

        self._max_m_blocks = self._pool.reserve(
            tk=self.tk,
            hidden=self.hidden_size,
            inter=self.intermediate_size,
            num_experts=self.num_experts,
            moe_block_size=self._moe_block_size,
            needs_w1_up_out=True,
        )
        if self._route_bucket_idx is not None:
            self._pool.reserve_bucket_routes(
                self._route_bucket_idx,
                max_blocks=self._max_m_blocks,
                moe_block_size=self._moe_block_size,
            )
        from .hadamard import precompile_hadamard_128_expert

        precompile_hadamard_128_expert(
            self.hidden_dtype,
            self.output_dtype,
            self.top_k,
            device=self.device,
            swiglu=True,
            zero_invalid=False,
        )
        register_finalizer(session, self._finalize)

    def _prepare_w4a16(self) -> None:
        if self._use_small_m or (
            self._gate_launch is not None or self._gate_1bit is not None
        ):
            return
        assert self._pool.c_tmp is not None

        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            pack_topk_routes_by_expert,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import (
            _compile_w4a16_gemm_launch,
        )
        from .exl3_1bit_grouped_gemm import compile_exl3_mul1_grouped_gemm
        from .hadamard import (
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
            had_r_128_expert_swiglu_bridge,
        )

        route_slots = self._max_m_blocks * self._moe_block_size
        dev_idx = _device_index(self.device)

        if self._use_mul1_grouped_gate:
            self._gate_1bit = compile_exl3_mul1_grouped_gemm(
                size_k=self.hidden_size,
                size_n=self.intermediate_size,
                num_experts=self.num_experts,
                max_m_blocks=self._max_m_blocks,
                bits=self.weights.gate_bits,
                device_index=dev_idx,
                sms=self._sms,
            )
        else:
            self._gate_launch = _compile_w4a16_gemm_launch(
                size_m=self.tk,
                size_n=self.intermediate_size,
                size_k=self.hidden_size,
                num_experts=self.num_experts,
                top_k=1,
                mul_topk_weights=False,
                moe_block_size=self._moe_block_size,
                max_m_blocks=self._max_m_blocks,
                element_dtype="fp16",
                packed_route_indices=None,
                route_slots=route_slots,
                sms=self._sms,
                max_shared_mem=self._max_smem,
                device=self.device,
                c_tmp=self._pool.c_tmp,
                weight_layout="trellis_t256",
                scale_format="e4m3_k32",
                trellis_bits=self.weights.gate_bits,
                trellis_codebook=self.weights.codebook,
            )
            self._gate_grid_x = min(
                self._sms * int(self._gate_launch.kernel.blocks_per_sm),
                max(
                    self._max_m_blocks
                    * (self.intermediate_size // int(self._gate_launch.kernel.tile_n)),
                    1,
                ),
            )

        if self._use_mul1_grouped_up:
            self._up_1bit = compile_exl3_mul1_grouped_gemm(
                size_k=self.hidden_size,
                size_n=self.intermediate_size,
                num_experts=self.num_experts,
                max_m_blocks=self._max_m_blocks,
                bits=self.weights.up_bits,
                device_index=dev_idx,
                sms=self._sms,
            )
        else:
            self._up_launch = _compile_w4a16_gemm_launch(
                size_m=self.tk,
                size_n=self.intermediate_size,
                size_k=self.hidden_size,
                num_experts=self.num_experts,
                top_k=1,
                mul_topk_weights=False,
                moe_block_size=self._moe_block_size,
                max_m_blocks=self._max_m_blocks,
                element_dtype="fp16",
                packed_route_indices=None,
                route_slots=route_slots,
                sms=self._sms,
                max_shared_mem=self._max_smem,
                device=self.device,
                c_tmp=self._pool.c_tmp,
                weight_layout="trellis_t256",
                scale_format="e4m3_k32",
                trellis_bits=self.weights.up_bits,
                trellis_codebook=self.weights.codebook,
            )
            self._up_grid_x = min(
                self._sms * int(self._up_launch.kernel.blocks_per_sm),
                max(
                    self._max_m_blocks
                    * (self.intermediate_size // int(self._up_launch.kernel.tile_n)),
                    1,
                ),
            )

        if self._use_mul1_grouped_down:
            self._down_1bit = compile_exl3_mul1_grouped_gemm(
                size_k=self.intermediate_size,
                size_n=self.hidden_size,
                num_experts=self.num_experts,
                max_m_blocks=self._max_m_blocks,
                bits=self.weights.down_bits,
                device_index=dev_idx,
                sms=self._sms,
            )
        else:
            self._down_launch = _compile_w4a16_gemm_launch(
                size_m=self.tk,
                size_n=self.hidden_size,
                size_k=self.intermediate_size,
                num_experts=self.num_experts,
                top_k=1,
                mul_topk_weights=False,
                moe_block_size=self._moe_block_size,
                max_m_blocks=self._max_m_blocks,
                element_dtype="fp16",
                packed_route_indices=None,
                route_slots=route_slots,
                sms=self._sms,
                max_shared_mem=self._max_smem,
                device=self.device,
                c_tmp=self._pool.c_tmp,
                weight_layout="trellis_t256",
                scale_format="e4m3_k32",
                trellis_bits=self.weights.down_bits,
                trellis_codebook=self.weights.codebook,
            )
            self._down_grid_x = min(
                self._sms * int(self._down_launch.kernel.blocks_per_sm),
                max(
                    self._max_m_blocks
                    * (self.hidden_size // int(self._down_launch.kernel.tile_n)),
                    1,
                ),
            )

        shared = self._state.device_shared(self.device)
        self._dummy_i32 = shared["dummy_scale"]
        self._dummy_global = self._state.device_global_ones(
            self.device, self.num_experts
        )
        self._gate_b_flat = self.weights.gate_trellis.view(torch.int32).reshape(-1)
        self._up_b_flat = self.weights.up_trellis.view(torch.int32).reshape(-1)
        self._down_b_flat = self.weights.down_trellis.view(torch.int32).reshape(-1)

        assert (
            self._pre_in is not None
            and self._w1_out is not None
            and self._w1_up_out is not None
            and self._w2_in is not None
            and self._w2_out is not None
        )
        assert (
            self._sorted_idx is not None
            and self._expert_ids is not None
            and self._num_post is not None
            and self._expert_offsets is not None
            and self._expert_counts is not None
        )
        warm_ids = torch.zeros(
            (self.tokens, self.top_k),
            dtype=self.topk_ids_dtype,
            device=self.device,
        )
        warm_w = torch.zeros(
            (self.tokens, self.top_k),
            dtype=self.topk_weights_dtype,
            device=self.device,
        )
        warm_x = torch.zeros(
            (self.tokens, self.hidden_size),
            dtype=self.hidden_dtype,
            device=self.device,
        )
        warm_out = torch.empty(
            (self.tokens, self.hidden_size),
            dtype=self.output_dtype,
            device=self.device,
        )
        pack_topk_routes_by_expert(
            warm_ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
        )
        had_r_128_expert_pre(
            warm_x, self._pre_in, self.weights.gate_suh, warm_ids, zero_invalid=False
        )
        had_r_128_expert_swiglu_bridge(
            self._w1_out,
            self._w1_up_out,
            self._w2_in,
            self.weights.gate_svh,
            self.weights.up_svh,
            self.weights.down_suh,
            warm_ids,
            zero_invalid=False,
        )
        had_r_128_expert_post_reduce(
            self._w2_out, warm_out, self.weights.down_svh, warm_ids, warm_w
        )

    def _bind_views(self) -> None:
        tk, h, inter = self.tk, self.hidden_size, self.intermediate_size
        assert self._pool.c_tmp is not None
        if self._use_small_m:
            assert (
                self._pool.w2_in is not None
                and self._pool.small_m_counters is not None
            )
            chunk_tk = self._small_m_chunk_tokens * self.top_k
            self._w2_in = self._pool.w2_in[: chunk_tk * inter].view(chunk_tk, inter)
            self._small_m_partials = self._pool.c_tmp
            self._small_m_counters = self._pool.small_m_counters
            self._w13_counters = (
                self._pool.w13_counters
                if self._small_m_w13_sk > 1
                else self._pool.small_m_counters
            )
            return
        assert (
            self._pool.pre_in is not None
            and self._pool.w1_out is not None
            and self._pool.w1_up_out is not None
            and self._pool.w2_in is not None
            and self._pool.w2_out is not None
            and self._pool.ones_w is not None
            and self._pool.expert_offsets is not None
            and self._pool.expert_counts is not None
        )
        self._pre_in = self._pool.pre_in[: tk * h].view(tk, h)
        self._w1_out = self._pool.w1_out[: tk * inter].view(tk, inter)
        self._w1_up_out = self._pool.w1_up_out[: tk * inter].view(tk, inter)
        self._w2_in = self._pool.w2_in[: tk * inter].view(tk, inter)
        self._w2_out = self._pool.w2_out[: tk * h].view(tk, h)
        self._ones_w = self._pool.ones_w[:tk]
        slots = self._max_m_blocks * self._moe_block_size
        if self._route_bucket_idx is not None:
            b = self._route_bucket_idx
            self._sorted_idx = self._pool.bucket_route_indices[b][:slots]
            self._expert_ids = self._pool.bucket_expert_ids[b][: self._max_m_blocks]
            self._num_post = self._pool.bucket_route_count[b]
        else:
            assert (
                self._pool.packed_route_indices is not None
                and self._pool.block_expert_ids is not None
                and self._pool.packed_route_count is not None
            )
            self._sorted_idx = self._pool.packed_route_indices[:slots]
            self._expert_ids = self._pool.block_expert_ids[: self._max_m_blocks]
            self._num_post = self._pool.packed_route_count
        self._expert_offsets = self._pool.expert_offsets[: self.num_experts + 1]
        self._expert_counts = self._pool.expert_counts[: self.num_experts]

    def _views_stale(self) -> bool:
        if self._use_small_m:
            if (
                self._w2_in is None
                or self._pool.w2_in is None
                or self._w2_in.untyped_storage().data_ptr()
                != self._pool.w2_in.untyped_storage().data_ptr()
                or self._small_m_partials is None
                or self._pool.c_tmp is None
                or self._small_m_partials.untyped_storage().data_ptr()
                != self._pool.c_tmp.untyped_storage().data_ptr()
                or self._small_m_counters is None
                or self._pool.small_m_counters is None
                or self._small_m_counters.untyped_storage().data_ptr()
                != self._pool.small_m_counters.untyped_storage().data_ptr()
            ):
                return True
            if self._small_m_w13_sk > 1 and (
                self._w13_counters is None
                or self._pool.w13_counters is None
                or self._w13_counters.untyped_storage().data_ptr()
                != self._pool.w13_counters.untyped_storage().data_ptr()
            ):
                return True
            return False
        if (
            (self._gate_launch is None and self._gate_1bit is None)
            or self._pre_in is None
            or self._pool.pre_in is None
            or self._pre_in.untyped_storage().data_ptr()
            != self._pool.pre_in.untyped_storage().data_ptr()
            or self._w1_out is None
            or self._pool.w1_out is None
            or self._w1_out.untyped_storage().data_ptr()
            != self._pool.w1_out.untyped_storage().data_ptr()
            or self._w1_up_out is None
            or self._pool.w1_up_out is None
            or self._w1_up_out.untyped_storage().data_ptr()
            != self._pool.w1_up_out.untyped_storage().data_ptr()
            or self._w2_in is None
            or self._pool.w2_in is None
            or self._w2_in.untyped_storage().data_ptr()
            != self._pool.w2_in.untyped_storage().data_ptr()
            or self._w2_out is None
            or self._pool.w2_out is None
            or self._w2_out.untyped_storage().data_ptr()
            != self._pool.w2_out.untyped_storage().data_ptr()
            or self._ones_w is None
            or self._pool.ones_w is None
            or self._ones_w.untyped_storage().data_ptr()
            != self._pool.ones_w.untyped_storage().data_ptr()
            or self._expert_offsets is None
            or self._pool.expert_offsets is None
            or self._expert_offsets.untyped_storage().data_ptr()
            != self._pool.expert_offsets.untyped_storage().data_ptr()
            or self._expert_counts is None
            or self._pool.expert_counts is None
            or self._expert_counts.untyped_storage().data_ptr()
            != self._pool.expert_counts.untyped_storage().data_ptr()
        ):
            return True
        if self._route_bucket_idx is not None:
            b = self._route_bucket_idx
            br = self._pool.bucket_route_indices.get(b)
            be = self._pool.bucket_expert_ids.get(b)
            if (
                self._sorted_idx is None
                or br is None
                or self._sorted_idx.untyped_storage().data_ptr()
                != br.untyped_storage().data_ptr()
                or self._expert_ids is None
                or be is None
                or self._expert_ids.untyped_storage().data_ptr()
                != be.untyped_storage().data_ptr()
            ):
                return True
        elif (
            self._sorted_idx is None
            or self._pool.packed_route_indices is None
            or self._sorted_idx.untyped_storage().data_ptr()
            != self._pool.packed_route_indices.untyped_storage().data_ptr()
            or self._expert_ids is None
            or self._pool.block_expert_ids is None
            or self._expert_ids.untyped_storage().data_ptr()
            != self._pool.block_expert_ids.untyped_storage().data_ptr()
        ):
            return True
        return False

    def rebind_weights(self, weights: EXL3SwiGLURoutedExpertsWeight) -> None:
        """Rebind weight tensor views (same geometry/bitrates) after stage slab reallocation."""
        self.weights = weights
        if self._gate_b_flat is not None:
            self._gate_b_flat = weights.gate_trellis.view(torch.int32).reshape(-1)
        if self._up_b_flat is not None:
            self._up_b_flat = weights.up_trellis.view(torch.int32).reshape(-1)
        if self._down_b_flat is not None:
            self._down_b_flat = weights.down_trellis.view(torch.int32).reshape(-1)

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_views()
        self._prepare_w4a16()

    def functional(
        self, *, session: PreparationSession
    ) -> PreparedEXL3SwiGLURoutedExperts:
        del session
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def pack_routes(self, ids: torch.Tensor, stream) -> None:
        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            pack_topk_routes_by_expert,
        )

        assert (
            self._sorted_idx is not None
            and self._expert_ids is not None
            and self._num_post is not None
            and self._expert_offsets is not None
            and self._expert_counts is not None
        )
        pack_topk_routes_by_expert(
            ids.reshape(self.tk, 1),
            self._moe_block_size,
            self.num_experts,
            packed_route_indices=self._sorted_idx,
            block_expert_ids=self._expert_ids,
            packed_route_count=self._num_post,
            expert_offsets=self._expert_offsets,
            expert_counts=self._expert_counts,
            stream=stream,
        )

    def launch_gate(self, p_pre, p_gate_out, stream) -> None:
        """Launch the prepared gate EXL3 trellis GEMM kernel using pre-packed routes."""
        if self._gate_1bit is not None:
            from .exl3_1bit_grouped_gemm import run_exl3_mul1_grouped_gemm

            assert (
                self._pre_in is not None
                and self._w1_out is not None
                and self._sorted_idx is not None
                and self._expert_ids is not None
                and self._num_post is not None
            )
            run_exl3_mul1_grouped_gemm(
                a=self._pre_in,
                b_trellis=self.weights.gate_trellis,
                c=self._w1_out,
                sorted_idx=self._sorted_idx,
                expert_ids=self._expert_ids,
                num_post=self._num_post,
                compiled=self._gate_1bit,
                stream=stream,
            )
            return
        assert self._gate_launch is not None and self._pool.c_tmp is not None
        self._gate_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._gate_b_flat,
            p_gate_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._gate_grid_x,
            stream,
        )

    def launch_up(self, p_pre, p_up_out, stream) -> None:
        """Launch the prepared up EXL3 trellis GEMM kernel using pre-packed routes."""
        if self._up_1bit is not None:
            from .exl3_1bit_grouped_gemm import run_exl3_mul1_grouped_gemm

            assert (
                self._pre_in is not None
                and self._w1_up_out is not None
                and self._sorted_idx is not None
                and self._expert_ids is not None
                and self._num_post is not None
            )
            run_exl3_mul1_grouped_gemm(
                a=self._pre_in,
                b_trellis=self.weights.up_trellis,
                c=self._w1_up_out,
                sorted_idx=self._sorted_idx,
                expert_ids=self._expert_ids,
                num_post=self._num_post,
                compiled=self._up_1bit,
                stream=stream,
            )
            return
        assert self._up_launch is not None and self._pool.c_tmp is not None
        self._up_launch.kernel.compiled(
            p_pre,
            p_pre,
            self._up_b_flat,
            p_up_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._up_grid_x,
            stream,
        )

    def launch_down(self, p_w2_in, p_w2_out, stream) -> None:
        """Launch the prepared down EXL3 trellis GEMM kernel using pre-packed routes."""
        if self._down_1bit is not None:
            from .exl3_1bit_grouped_gemm import run_exl3_mul1_grouped_gemm

            assert (
                self._w2_in is not None
                and self._w2_out is not None
                and self._sorted_idx is not None
                and self._expert_ids is not None
                and self._num_post is not None
            )
            run_exl3_mul1_grouped_gemm(
                a=self._w2_in,
                b_trellis=self.weights.down_trellis,
                c=self._w2_out,
                sorted_idx=self._sorted_idx,
                expert_ids=self._expert_ids,
                num_post=self._num_post,
                compiled=self._down_1bit,
                stream=stream,
            )
            return
        assert self._down_launch is not None and self._pool.c_tmp is not None
        self._down_launch.kernel.compiled(
            p_w2_in,
            p_w2_in,
            self._down_b_flat,
            p_w2_out,
            self._dummy_i32,
            self._dummy_global,
            self._sorted_idx,
            self._expert_ids,
            self._num_post,
            self._ones_w,
            self._pool.c_tmp,
            self._locks,
            self._dummy_i32,
            self.tk,
            self._down_grid_x,
            stream,
        )

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_active_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del num_valid_tokens
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}, "
                f"got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}, "
                f"got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}, "
                f"got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3SwiGLURoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}, "
                f"got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if self._views_stale():
            self._finalize()

        if self._use_small_m:
            from .exl3_small_m_moe import run_moe_small_m_swiglu

            assert (
                self._w2_in is not None
                and self._small_m_partials is not None
                and self._small_m_counters is not None
                and self._w13_counters is not None
                and self._small_m_w13 is not None
                and self._small_m_w2 is not None
            )
            if self.tokens <= self._small_m_chunk_tokens:
                return run_moe_small_m_swiglu(
                    hidden=x,
                    w_gate_suh=self.weights.gate_suh,
                    w_gate_trellis=self.weights.gate_trellis,
                    w_gate_svh=self.weights.gate_svh,
                    w_up_suh=self.weights.up_suh,
                    w_up_trellis=self.weights.up_trellis,
                    w_up_svh=self.weights.up_svh,
                    w_down_suh=self.weights.down_suh,
                    w_down_trellis=self.weights.down_trellis,
                    w_down_svh=self.weights.down_svh,
                    topk_ids=ids,
                    topk_weights=wts,
                    w2_in=self._w2_in,
                    partials=self._small_m_partials,
                    counters=self._small_m_counters,
                    output=dst,
                    w13_compiled=self._small_m_w13,
                    w2_compiled=self._small_m_w2,
                    w13_partials=self._small_m_partials,
                    w13_counters=self._w13_counters,
                    token_active_counts=token_active_counts,
                )
            for start in range(0, self.tokens, self._small_m_chunk_tokens):
                end = min(start + self._small_m_chunk_tokens, self.tokens)
                chunk_flat = (end - start) * self.top_k
                run_moe_small_m_swiglu(
                    hidden=x[start:end],
                    w_gate_suh=self.weights.gate_suh,
                    w_gate_trellis=self.weights.gate_trellis,
                    w_gate_svh=self.weights.gate_svh,
                    w_up_suh=self.weights.up_suh,
                    w_up_trellis=self.weights.up_trellis,
                    w_up_svh=self.weights.up_svh,
                    w_down_suh=self.weights.down_suh,
                    w_down_trellis=self.weights.down_trellis,
                    w_down_svh=self.weights.down_svh,
                    topk_ids=ids[start:end],
                    topk_weights=wts[start:end],
                    w2_in=self._w2_in[:chunk_flat],
                    partials=self._small_m_partials,
                    counters=self._small_m_counters,
                    output=dst[start:end],
                    w13_compiled=self._small_m_w13,
                    w2_compiled=self._small_m_w2,
                    w13_partials=self._small_m_partials,
                    w13_counters=self._w13_counters,
                    token_active_counts=(
                        None
                        if token_active_counts is None
                        else token_active_counts[start:end]
                    ),
                )
            return dst

        import cutlass
        import cutlass.cute as cute
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr
        from .hadamard import (
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
            had_r_128_expert_swiglu_bridge,
        )

        assert (
            self._pre_in is not None
            and self._w1_out is not None
            and self._w1_up_out is not None
            and self._w2_in is not None
            and self._w2_out is not None
        )
        stream = current_cuda_stream()
        self.pack_routes(ids, stream)

        p_pre = make_ptr(
            cutlass.Float16,
            self._pre_in.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_gate_out = make_ptr(
            cutlass.Float16,
            self._w1_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_up_out = make_ptr(
            cutlass.Float16,
            self._w1_up_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_w2_in = make_ptr(
            cutlass.Float16,
            self._w2_in.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_w2_out = make_ptr(
            cutlass.Float16,
            self._w2_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )

        had_r_128_expert_pre(
            x, self._pre_in, self.weights.gate_suh, ids, zero_invalid=False
        )
        self.launch_gate(p_pre, p_gate_out, stream)
        had_r_128_expert_pre(
            x, self._pre_in, self.weights.up_suh, ids, zero_invalid=False
        )
        self.launch_up(p_pre, p_up_out, stream)
        had_r_128_expert_swiglu_bridge(
            self._w1_out,
            self._w1_up_out,
            self._w2_in,
            self.weights.gate_svh,
            self.weights.up_svh,
            self.weights.down_suh,
            ids,
            zero_invalid=False,
        )
        self.launch_down(p_w2_in, p_w2_out, stream)
        had_r_128_expert_post_reduce(
            self._w2_out, dst, self.weights.down_svh, ids, wts
        )
        return dst


class PreparedEXL3MixedRateSwiGLURoutedExperts:
    """CUDA-graph-safe per-expert mixed-bitrate EXL3 SwiGLU routed MoE dispatcher.

    For small-M multi-bucket decode (``1 <= T <= 16`` on SM80/SM86/SM89), executes
    one batched Triton route-remapping + active-count kernel, dispatches each bucket
    through ``PreparedEXL3SwiGLURoutedExperts(use_active_counts=True)`` into disjoint
    session-pool planes, and reduces active buckets in deterministic FP32 order in
    one Triton kernel. For large-M prefill with contiguous packed scales and W4A16-
    supported bitrates, hoists Hadamard transforms outside the bucket loop.
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3MixedRateSwiGLURoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        reserve_sms: int = 0,
    ) -> None:
        if not weights.buckets:
            raise ValueError(
                f"{name}: EXL3MixedRateSwiGLURoutedExpertsWeight requires >= 1 bucket"
            )
        if (
            hidden.ndim != 2
            or output.shape != hidden.shape
            or hidden.shape[1] != weights.hidden_size
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateSwiGLURoutedExperts requires matching 2D [T, {weights.hidden_size}] "
                f"hidden and output tensors, got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if (
            topk_ids.ndim != 2
            or topk_ids.shape[0] != hidden.shape[0]
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateSwiGLURoutedExperts requires [T, K] topk_ids and topk_weights "
                f"matching T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
            )
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
        ):
            raise ValueError(
                f"{name}: PreparedEXL3MixedRateSwiGLURoutedExperts inputs and output must share one device"
            )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.top_k = int(topk_ids.shape[1])
        self.tk = self.tokens * self.top_k
        self.num_experts = int(weights.num_experts)
        self.hidden_dtype = hidden.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.output_dtype = output.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        for tname, tensor in (
            ("expert_to_bucket", weights.expert_to_bucket),
            ("expert_to_slot", weights.expert_to_slot),
        ):
            if (
                tensor.ndim != 1
                or tuple(tensor.shape) != (self.num_experts,)
                or tensor.dtype != torch.int32
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name}: {tname} must be contiguous int32 [{self.num_experts}] on {self.device}"
                )

        for b_idx, bw in enumerate(weights.buckets):
            if (
                bw.hidden_size != self.hidden_size
                or bw.intermediate_size != self.intermediate_size
                or str(bw.codebook).strip().lower()
                != str(weights.codebook).strip().lower()
            ):
                raise ValueError(
                    f"{name}: bucket {b_idx} metadata differs from mixed-rate SwiGLU container"
                )

        has_packed_scales = (
            weights.expert_to_packed is not None
            and weights.packed_gate_suh is not None
            and weights.packed_gate_svh is not None
            and weights.packed_up_suh is not None
            and weights.packed_up_svh is not None
            and weights.packed_down_suh is not None
            and weights.packed_down_svh is not None
        )
        if has_packed_scales:
            e2p = weights.expert_to_packed
            assert e2p is not None
            if (
                e2p.ndim != 1
                or tuple(e2p.shape) != (self.num_experts,)
                or e2p.dtype != torch.int32
                or not e2p.is_contiguous()
                or e2p.device != self.device
            ):
                raise ValueError(
                    f"{name}: expert_to_packed must be contiguous int32 [{self.num_experts}] on {self.device}"
                )
            for sname, stensor, exp_shape in (
                ("packed_gate_suh", weights.packed_gate_suh, (self.num_experts, self.hidden_size)),
                ("packed_gate_svh", weights.packed_gate_svh, (self.num_experts, self.intermediate_size)),
                ("packed_up_suh", weights.packed_up_suh, (self.num_experts, self.hidden_size)),
                ("packed_up_svh", weights.packed_up_svh, (self.num_experts, self.intermediate_size)),
                ("packed_down_suh", weights.packed_down_suh, (self.num_experts, self.intermediate_size)),
                ("packed_down_svh", weights.packed_down_svh, (self.num_experts, self.hidden_size)),
            ):
                assert stensor is not None
                if (
                    stensor.ndim != 2
                    or tuple(stensor.shape) != exp_shape
                    or stensor.dtype != torch.float16
                    or not stensor.is_contiguous()
                    or stensor.device != self.device
                ):
                    raise ValueError(
                        f"{name}: {sname} must be contiguous float16 {exp_shape} on {self.device}"
                    )

        props = torch.cuda.get_device_properties(self.device)
        from .exl3_small_m_gemv import _SMALL_M_SUPPORTED_CCS, _SM8X_MAX_SHARED_BYTES
        from .exl3_small_m_moe import (
            choose_moe_small_m_swiglu_schedule,
            moe_small_m_swiglu_w13_shared_memory_bytes,
            moe_small_m_w2_shared_memory_bytes,
        )

        cc = (int(props.major), int(props.minor))
        eff_sms = max(1, int(props.multi_processor_count) - int(reserve_sms))
        all_small_m = (
            cc in _SMALL_M_SUPPORTED_CCS
            and 1 <= self.tokens <= _MAX_SMALL_M_MOE_TOKENS
            and self.hidden_size % 128 == 0
            and self.intermediate_size % 128 == 0
            and str(weights.codebook).strip().lower() == "mul1"
            and hidden.dtype in (torch.bfloat16, torch.float16)
            and output.dtype in (torch.bfloat16, torch.float16)
        )
        if all_small_m:
            w13_wk, w13_sk, w2_wk, _ = choose_moe_small_m_swiglu_schedule(
                tokens=self.tokens,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                sms=eff_sms,
            )
            all_small_m = all(
                moe_small_m_swiglu_w13_shared_memory_bytes(
                    size_k=self.hidden_size,
                    gate_bits=bw.gate_bits,
                    up_bits=bw.up_bits,
                    warps_k=w13_wk,
                    split_k=w13_sk,
                )
                <= _SM8X_MAX_SHARED_BYTES
                and moe_small_m_w2_shared_memory_bytes(
                    bits=bw.down_bits, warps_k=w2_wk
                )
                <= _SM8X_MAX_SHARED_BYTES
                for bw in weights.buckets
            )

        from .exl3_1bit_grouped_gemm import _MUL1_GROUPED_BITS

        def _bucket_supports_mul1_grouped(bits: int | float) -> bool:
            if (
                self.hidden_size % 128 != 0
                or self.intermediate_size % 128 != 0
                or str(weights.codebook).strip().lower() != "mul1"
            ):
                return False
            try:
                canon = _normalize_exl3_bits(bits, allowed=EXL3_EXPERT_BITS)
            except ValueError:
                return False
            if type(canon) is int and canon == 1:
                return cc in _SMALL_M_SUPPORTED_CCS
            return cc in ((8, 6), (8, 9)) and any(
                type(v) is type(canon) and v == canon for v in _MUL1_GROUPED_BITS
            )

        from .exl3_dynamic_lru_moe import (
            EXL3DynamicLRUSwiGLURoutedExpertsWeight,
            PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        )

        num_dynamic_lru = sum(
            isinstance(bw, EXL3DynamicLRUSwiGLURoutedExpertsWeight)
            for bw in weights.buckets
        )

        all_w4a16_supported = all(
            all(
                _stock_b12x_supports_trellis_bits(b) or _bucket_supports_mul1_grouped(b)
                for b in (bw.gate_bits, bw.up_bits, bw.down_bits)
            )
            for bw in weights.buckets
        )
        self._hoist_hadamard = (
            (not all_small_m)
            and (num_dynamic_lru <= 2)
            and has_packed_scales
            and all_w4a16_supported
        )
        self._use_batched_small_m = all_small_m and len(weights.buckets) > 1
        self._needs_fp32_bucket_accum = (
            (not self._hoist_hadamard)
            and (not self._use_batched_small_m)
            and len(weights.buckets) > 1
        )
        self._num_buckets = len(weights.buckets)
        self._bucket_sizes: torch.Tensor | None = None
        if self._use_batched_small_m:
            with retained_storage_context():
                self._bucket_sizes = torch.tensor(
                    [int(bw.num_experts) for bw in weights.buckets],
                    dtype=torch.int32,
                    device=self.device,
                )

        state = _session_state(session)
        self._pool = state.moe_pool(self.device, workspace)
        self._pool.reserve_mixed_rate(
            tk=self.tk,
            out_elems=(
                0 if self._hoist_hadamard else self.tokens * self.hidden_size
            ),
            out_dtype=None if self._hoist_hadamard else self.output_dtype,
            accum_f32_elems=(
                self.tokens * self.hidden_size if self._needs_fp32_bucket_accum else 0
            ),
            batched_buckets=self._num_buckets if self._use_batched_small_m else 0,
            batched_tokens=self.tokens if self._use_batched_small_m else 0,
            batched_out_elems=(
                self._num_buckets * self.tokens * self.hidden_size
                if self._use_batched_small_m
                else 0
            ),
        )
        self._bucket_ids: torch.Tensor | None = None
        self._bucket_weights: torch.Tensor | None = None
        self._packed_ids: torch.Tensor | None = None
        self._bucket_out: torch.Tensor | None = None
        self._bucket_accum_f32: torch.Tensor | None = None
        self._batched_bucket_ids: torch.Tensor | None = None
        self._batched_bucket_weights: torch.Tensor | None = None
        self._batched_bucket_counts: torch.Tensor | None = None
        self._batched_bucket_out: torch.Tensor | None = None

        self._pool.ensure_remap_allocated()
        self._bind_pool_views()

        if self._use_batched_small_m:
            assert (
                self._batched_bucket_ids is not None
                and self._batched_bucket_weights is not None
                and self._batched_bucket_counts is not None
                and self._batched_bucket_out is not None
                and self._bucket_sizes is not None
            )
            self._bucket_ops = tuple(
                (
                    PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                        hidden,
                        bw,
                        self._batched_bucket_ids[b_idx],
                        self._batched_bucket_weights[b_idx],
                        self._batched_bucket_out[b_idx],
                        session=session,
                        name=f"{name}.bucket_{b_idx}",
                        workspace=workspace,
                        reserve_sms=reserve_sms,
                        use_active_counts=True,
                    )
                    if isinstance(bw, EXL3DynamicLRUSwiGLURoutedExpertsWeight)
                    else PreparedEXL3SwiGLURoutedExperts(
                        hidden,
                        bw,
                        self._batched_bucket_ids[b_idx],
                        self._batched_bucket_weights[b_idx],
                        self._batched_bucket_out[b_idx],
                        session=session,
                        name=f"{name}.bucket_{b_idx}",
                        workspace=workspace,
                        reserve_sms=reserve_sms,
                        use_active_counts=True,
                    )
                )
                for b_idx, bw in enumerate(weights.buckets)
            )
            block_k = max(16, int(triton.next_power_of_2(self.top_k)))
            with retained_storage_context():
                self._default_valid_tokens = torch.tensor(
                    [self.tokens], dtype=torch.int32, device=self.device
                )
            self._batched_remap_grid = (self._num_buckets, self.tokens, 1)
            self._batched_remap_opts = dict(
                num_experts=self.num_experts,
                num_tokens=self.tokens,
                top_k=self.top_k,
                BLOCK_K=block_k,
                num_warps=1,
            )
            self._batched_remap_compiled = prepare_triton(
                _remap_mixed_rate_routes_batched_kernel,
                (
                    topk_ids,
                    topk_weights,
                    weights.expert_to_bucket,
                    weights.expert_to_slot,
                    self._bucket_sizes,
                    self._batched_bucket_ids,
                    self._batched_bucket_weights,
                    self._batched_bucket_counts,
                    self._default_valid_tokens,
                ),
                self._batched_remap_grid,
                **self._batched_remap_opts,
            ).compiled
            block_h = 256
            self._batched_reduce_grid = (
                self.tokens,
                triton.cdiv(self.hidden_size, block_h),
                1,
            )
            self._batched_reduce_opts = dict(
                num_buckets=self._num_buckets,
                num_tokens=self.tokens,
                hidden_size=self.hidden_size,
                BLOCK_H=block_h,
                num_warps=4,
            )
            reduce_target = (
                output
                if (output.is_contiguous() and int(output.data_ptr()) % 16 == 0)
                else self._bucket_out
            )
            assert reduce_target is not None
            self._batched_reduce_compiled = prepare_triton(
                _reduce_mixed_rate_buckets_fp32_kernel,
                (
                    self._batched_bucket_out,
                    self._batched_bucket_counts,
                    reduce_target,
                ),
                self._batched_reduce_grid,
                **self._batched_reduce_opts,
            ).compiled
            self._remap_grid = None
            self._remap_opts = ()
            self._remap_compiled = ()
            self._pack_id_opts = None
            self._pack_id_compiled = None
            register_finalizer(session, self._finalize)
            return

        assert self._bucket_ids is not None and self._bucket_weights is not None
        self._batched_remap_grid = None
        self._batched_remap_opts = None
        self._batched_remap_compiled = None
        self._batched_reduce_grid = None
        self._batched_reduce_opts = None
        self._batched_reduce_compiled = None
        bucket_ops: list[Any] = []
        next_route_idx = 0
        next_lru_slot = 0
        for b_idx, bw in enumerate(weights.buckets):
            bucket_out_arg = (
                output
                if (self._hoist_hadamard or not self._needs_fp32_bucket_accum)
                else self._bucket_out
            )
            if isinstance(bw, EXL3DynamicLRUSwiGLURoutedExpertsWeight):
                route_base = next_route_idx if self._hoist_hadamard else None
                default_slot = next_lru_slot & 1
                next_lru_slot += 1
                if self._hoist_hadamard:
                    next_route_idx += 2
                bucket_ops.append(
                    PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                        hidden,
                        bw,
                        self._bucket_ids,
                        self._bucket_weights,
                        bucket_out_arg,
                        session=session,
                        name=f"{name}.bucket_{b_idx}",
                        workspace=workspace,
                        reserve_sms=reserve_sms,
                        route_bucket_base=route_base,
                        default_stage_slot=default_slot,
                    )
                )
            else:
                route_idx = next_route_idx if self._hoist_hadamard else None
                if self._hoist_hadamard:
                    next_route_idx += 1
                bucket_ops.append(
                    PreparedEXL3SwiGLURoutedExperts(
                        hidden,
                        bw,
                        self._bucket_ids,
                        self._bucket_weights,
                        bucket_out_arg,
                        session=session,
                        name=f"{name}.bucket_{b_idx}",
                        workspace=workspace,
                        reserve_sms=reserve_sms,
                        route_bucket_idx=route_idx,
                    )
                )
        self._bucket_ops = tuple(bucket_ops)
        with retained_storage_context():
            self._default_valid_tokens = torch.tensor(
                [self.tokens], dtype=torch.int32, device=self.device
            )
        block = 256
        self._remap_grid = (triton.cdiv(self.tk, block), 1, 1)
        self._remap_opts = tuple(
            dict(
                bucket_id=b_idx,
                num_experts=self.num_experts,
                top_k=self.top_k,
                n_elems=self.tk,
                BLOCK=block,
                num_warps=4,
            )
            for b_idx in range(len(weights.buckets))
        )
        self._remap_compiled = tuple(
            prepare_triton(
                _remap_mixed_rate_routes_kernel,
                (
                    topk_ids,
                    topk_weights,
                    weights.expert_to_bucket,
                    weights.expert_to_slot,
                    self._bucket_ids,
                    self._bucket_weights,
                    self._default_valid_tokens,
                ),
                self._remap_grid,
                **opts,
            ).compiled
            for opts in self._remap_opts
        )
        self._pack_id_opts: dict[str, int] | None = None
        self._pack_id_compiled = None
        if self._hoist_hadamard:
            assert self._packed_ids is not None and weights.expert_to_packed is not None
            self._pack_id_opts = dict(
                num_experts=self.num_experts,
                top_k=self.top_k,
                n_elems=self.tk,
                BLOCK=block,
                num_warps=4,
            )
            self._pack_id_compiled = prepare_triton(
                _map_to_packed_ids_kernel,
                (
                    topk_ids,
                    weights.expert_to_packed,
                    self._packed_ids,
                    self._default_valid_tokens,
                ),
                self._remap_grid,
                **self._pack_id_opts,
            ).compiled
        register_finalizer(session, self._finalize)

    def dynamic_lru_prefill_ops(self) -> tuple[Any, ...]:
        """Return all staged-prefill ``PreparedEXL3DynamicLRUSwiGLURoutedExperts`` buckets in execution order."""
        return tuple(
            op for op in self._bucket_ops if getattr(op, "is_staged_prefill", False)
        )

    @property
    def supports_async_decode_overlap(self) -> bool:
        return self._use_batched_small_m and any(
            getattr(op, "supports_async_decode_overlap", False)
            for op in self._bucket_ops
        )

    def begin_async_decode_overlap(
        self,
        ids: torch.Tensor,
        wts: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        """Remap routes and launch all Dynamic-LRU PCIe fills asynchronously on copy_stream."""
        assert (
            self._use_batched_small_m
            and self._batched_bucket_ids is not None
            and self._batched_bucket_weights is not None
            and self._batched_bucket_counts is not None
            and self._bucket_sizes is not None
            and self._batched_remap_grid is not None
            and self._batched_remap_opts is not None
        )
        if self._views_stale():
            self._finalize()
        ids_c = ids if ids.is_contiguous() else ids.contiguous()
        wts_c = wts if wts.is_contiguous() else wts.contiguous()
        n_valid_ptr = (
            num_valid_tokens
            if num_valid_tokens is not None
            else self._default_valid_tokens
        )
        launch_triton(
            _remap_mixed_rate_routes_batched_kernel,
            self._batched_remap_compiled,
            (
                ids_c,
                wts_c,
                self.weights.expert_to_bucket,
                self.weights.expert_to_slot,
                self._bucket_sizes,
                self._batched_bucket_ids,
                self._batched_bucket_weights,
                self._batched_bucket_counts,
                n_valid_ptr,
            ),
            self._batched_remap_grid,
            **self._batched_remap_opts,
        )
        for b_idx, op in enumerate(self._bucket_ops):
            if getattr(op, "supports_async_decode_overlap", False):
                op.launch_decode_route_and_async_fill(
                    self._batched_bucket_ids[b_idx],
                    num_valid_tokens=num_valid_tokens,
                )

    def run_static_decode_buckets(
        self,
        x: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        """Run all VRAM-resident non-LRU buckets on main_stream while copy_stream fills."""
        assert (
            self._use_batched_small_m
            and self._batched_bucket_ids is not None
            and self._batched_bucket_weights is not None
            and self._batched_bucket_counts is not None
            and self._batched_bucket_out is not None
        )
        for b_idx, op in enumerate(self._bucket_ops):
            if not getattr(op, "supports_async_decode_overlap", False):
                op(
                    x,
                    self._batched_bucket_ids[b_idx],
                    self._batched_bucket_weights[b_idx],
                    output=self._batched_bucket_out[b_idx],
                    num_valid_tokens=num_valid_tokens,
                    token_active_counts=self._batched_bucket_counts[b_idx],
                )

    def finish_async_decode_overlap(
        self,
        x: torch.Tensor,
        wts: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Wait for async PCIe fills, execute LRU VRAM buckets, and reduce all buckets."""
        del wts
        assert (
            self._use_batched_small_m
            and self._batched_bucket_weights is not None
            and self._batched_bucket_counts is not None
            and self._batched_bucket_out is not None
            and self._bucket_out is not None
            and self._batched_reduce_grid is not None
            and self._batched_reduce_opts is not None
        )
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        for b_idx, op in enumerate(self._bucket_ops):
            if getattr(op, "supports_async_decode_overlap", False):
                op.launch_decode_vram_compute(
                    x,
                    self._batched_bucket_weights[b_idx],
                    self._batched_bucket_out[b_idx],
                    token_active_counts=self._batched_bucket_counts[b_idx],
                )

        direct_dst = dst.is_contiguous() and int(dst.data_ptr()) % 16 == 0
        reduce_dst = dst if direct_dst else self._bucket_out
        launch_triton(
            _reduce_mixed_rate_buckets_fp32_kernel,
            self._batched_reduce_compiled,
            (
                self._batched_bucket_out,
                self._batched_bucket_counts,
                reduce_dst,
            ),
            self._batched_reduce_grid,
            **self._batched_reduce_opts,
        )
        if not direct_dst:
            dst.copy_(reduce_dst)
        return dst

    def _bind_pool_views(self) -> None:
        if self._use_batched_small_m:
            assert (
                self._pool.batched_bucket_ids is not None
                and self._pool.batched_bucket_weights is not None
                and self._pool.batched_bucket_counts is not None
            )
            b_tk = self._num_buckets * self.tk
            self._batched_bucket_ids = self._pool.batched_bucket_ids[:b_tk].view(
                self._num_buckets, self.tokens, self.top_k
            )
            self._batched_bucket_weights = self._pool.batched_bucket_weights[:b_tk].view(
                self._num_buckets, self.tokens, self.top_k
            )
            b_tok = self._num_buckets * self.tokens
            self._batched_bucket_counts = self._pool.batched_bucket_counts[:b_tok].view(
                self._num_buckets, self.tokens
            )
            backing_batched = self._pool.batched_bucket_out_by_dtype[self.output_dtype]
            b_out = self._num_buckets * self.tokens * self.hidden_size
            self._batched_bucket_out = backing_batched[:b_out].view(
                self._num_buckets, self.tokens, self.hidden_size
            )
            backing_out = self._pool.bucket_out_by_dtype[self.output_dtype]
            self._bucket_out = backing_out[: self.tokens * self.hidden_size].view(
                self.tokens, self.hidden_size
            )
            return
        assert (
            self._pool.bucket_ids is not None
            and self._pool.bucket_weights is not None
        )
        self._bucket_ids = self._pool.bucket_ids[: self.tk].view(
            self.tokens, self.top_k
        )
        self._bucket_weights = self._pool.bucket_weights[: self.tk].view(
            self.tokens, self.top_k
        )
        if self._pool.packed_ids is not None:
            self._packed_ids = self._pool.packed_ids[: self.tk].view(
                self.tokens, self.top_k
            )
        if not self._hoist_hadamard:
            backing_out = self._pool.bucket_out_by_dtype[self.output_dtype]
            self._bucket_out = backing_out[: self.tokens * self.hidden_size].view(
                self.tokens, self.hidden_size
            )
            if self._needs_fp32_bucket_accum:
                assert self._pool.bucket_accum_f32 is not None
                self._bucket_accum_f32 = self._pool.bucket_accum_f32[
                    : self.tokens * self.hidden_size
                ].view(self.tokens, self.hidden_size)

    def _views_stale(self) -> bool:
        if self._use_batched_small_m:
            backing_batched = self._pool.batched_bucket_out_by_dtype.get(
                self.output_dtype
            )
            backing_out = self._pool.bucket_out_by_dtype.get(self.output_dtype)
            if (
                self._batched_bucket_ids is None
                or self._pool.batched_bucket_ids is None
                or self._batched_bucket_ids.untyped_storage().data_ptr()
                != self._pool.batched_bucket_ids.untyped_storage().data_ptr()
                or self._batched_bucket_weights is None
                or self._pool.batched_bucket_weights is None
                or self._batched_bucket_weights.untyped_storage().data_ptr()
                != self._pool.batched_bucket_weights.untyped_storage().data_ptr()
                or self._batched_bucket_counts is None
                or self._pool.batched_bucket_counts is None
                or self._batched_bucket_counts.untyped_storage().data_ptr()
                != self._pool.batched_bucket_counts.untyped_storage().data_ptr()
                or self._batched_bucket_out is None
                or backing_batched is None
                or self._batched_bucket_out.untyped_storage().data_ptr()
                != backing_batched.untyped_storage().data_ptr()
                or self._bucket_out is None
                or backing_out is None
                or self._bucket_out.untyped_storage().data_ptr()
                != backing_out.untyped_storage().data_ptr()
            ):
                return True
            return any(op._views_stale() for op in self._bucket_ops)
        if (
            self._bucket_ids is None
            or self._pool.bucket_ids is None
            or self._bucket_ids.untyped_storage().data_ptr()
            != self._pool.bucket_ids.untyped_storage().data_ptr()
            or self._bucket_weights is None
            or self._pool.bucket_weights is None
            or self._bucket_weights.untyped_storage().data_ptr()
            != self._pool.bucket_weights.untyped_storage().data_ptr()
        ):
            return True
        if self._hoist_hadamard:
            if (
                self._packed_ids is None
                or self._pool.packed_ids is None
                or self._packed_ids.untyped_storage().data_ptr()
                != self._pool.packed_ids.untyped_storage().data_ptr()
            ):
                return True
        else:
            backing_out = self._pool.bucket_out_by_dtype.get(self.output_dtype)
            if (
                self._bucket_out is None
                or backing_out is None
                or self._bucket_out.untyped_storage().data_ptr()
                != backing_out.untyped_storage().data_ptr()
            ):
                return True
            if self._needs_fp32_bucket_accum:
                if (
                    self._bucket_accum_f32 is None
                    or self._pool.bucket_accum_f32 is None
                    or self._bucket_accum_f32.untyped_storage().data_ptr()
                    != self._pool.bucket_accum_f32.untyped_storage().data_ptr()
                ):
                    return True
        return any(op._views_stale() for op in self._bucket_ops)

    def _finalize(self) -> None:
        self._pool.ensure_allocated()
        self._bind_pool_views()
        for op in self._bucket_ops:
            if op._views_stale():
                op._finalize()

    def functional(
        self, *, session: PreparationSession
    ) -> PreparedEXL3MixedRateSwiGLURoutedExperts:
        for op in self._bucket_ops:
            op.functional(session=session)
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateSwiGLURoutedExperts expects {self.hidden_dtype} "
                f"{(self.tokens, self.hidden_size)} hidden on {self.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
            or not ids.is_contiguous()
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateSwiGLURoutedExperts expects contiguous {self.topk_ids_dtype} "
                f"{(self.tokens, self.top_k)} topk_ids on {self.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
            or not wts.is_contiguous()
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateSwiGLURoutedExperts expects contiguous {self.topk_weights_dtype} "
                f"{(self.tokens, self.top_k)} topk_weights on {self.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: PreparedEXL3MixedRateSwiGLURoutedExperts expects {self.output_dtype} "
                f"{(self.tokens, self.hidden_size)} output on {self.device}"
            )

        if self._views_stale():
            self._finalize()

        e2b = self.weights.expert_to_bucket
        e2s = self.weights.expert_to_slot

        if self._use_batched_small_m:
            assert (
                self._batched_bucket_ids is not None
                and self._batched_bucket_weights is not None
                and self._batched_bucket_counts is not None
                and self._batched_bucket_out is not None
                and self._bucket_sizes is not None
                and self._batched_remap_grid is not None
                and self._batched_remap_opts is not None
                and self._batched_reduce_grid is not None
                and self._batched_reduce_opts is not None
            )
            n_valid_ptr = (
                num_valid_tokens
                if num_valid_tokens is not None
                else self._default_valid_tokens
            )
            launch_triton(
                _remap_mixed_rate_routes_batched_kernel,
                self._batched_remap_compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_sizes,
                    self._batched_bucket_ids,
                    self._batched_bucket_weights,
                    self._batched_bucket_counts,
                    n_valid_ptr,
                ),
                self._batched_remap_grid,
                **self._batched_remap_opts,
            )
            for b_idx, op in enumerate(self._bucket_ops):
                op(
                    x,
                    self._batched_bucket_ids[b_idx],
                    self._batched_bucket_weights[b_idx],
                    output=self._batched_bucket_out[b_idx],
                    num_valid_tokens=num_valid_tokens,
                    token_active_counts=self._batched_bucket_counts[b_idx],
                )
            direct_dst = dst.is_contiguous() and int(dst.data_ptr()) % 16 == 0
            assert self._bucket_out is not None
            reduce_dst = dst if direct_dst else self._bucket_out
            launch_triton(
                _reduce_mixed_rate_buckets_fp32_kernel,
                self._batched_reduce_compiled,
                (
                    self._batched_bucket_out,
                    self._batched_bucket_counts,
                    reduce_dst,
                ),
                self._batched_reduce_grid,
                **self._batched_reduce_opts,
            )
            if not direct_dst:
                dst.copy_(reduce_dst)
            return dst

        assert self._bucket_ids is not None and self._bucket_weights is not None

        if self._hoist_hadamard:
            import cutlass
            import cutlass.cute as cute
            from b12x._lib.utils.device import current_cuda_stream
            from b12x._lib.utils.pointers import make_ptr
            from .hadamard import (
                had_r_128_expert_post_reduce,
                had_r_128_expert_pre,
                had_r_128_expert_swiglu_bridge,
            )

            assert self._packed_ids is not None and self._pack_id_opts is not None
            assert self.weights.expert_to_packed is not None
            assert (
                self.weights.packed_gate_suh is not None
                and self.weights.packed_gate_svh is not None
                and self.weights.packed_up_suh is not None
                and self.weights.packed_up_svh is not None
                and self.weights.packed_down_suh is not None
                and self.weights.packed_down_svh is not None
            )
            first_op = self._bucket_ops[0]
            if hasattr(first_op, "_vram_op") and first_op._vram_op is not None:
                op0 = first_op._vram_op
            elif hasattr(first_op, "_host_op") and first_op._host_op is not None:
                op0 = first_op._host_op
            else:
                op0 = first_op
            assert (
                op0._pre_in is not None
                and op0._w1_out is not None
                and op0._w1_up_out is not None
                and op0._w2_in is not None
                and op0._w2_out is not None
            )

            stream = current_cuda_stream()
            n_valid_ptr = (
                num_valid_tokens
                if num_valid_tokens is not None
                else self._default_valid_tokens
            )
            launch_triton(
                _map_to_packed_ids_kernel,
                self._pack_id_compiled,
                (ids, self.weights.expert_to_packed, self._packed_ids, n_valid_ptr),
                self._remap_grid,
                **self._pack_id_opts,
            )
            for op, compiled, opts in zip(
                self._bucket_ops, self._remap_compiled, self._remap_opts, strict=True
            ):
                launch_triton(
                    _remap_mixed_rate_routes_kernel,
                    compiled,
                    (
                        ids,
                        wts,
                        e2b,
                        e2s,
                        self._bucket_ids,
                        self._bucket_weights,
                        n_valid_ptr,
                    ),
                    self._remap_grid,
                    **opts,
                )
                if hasattr(op, "prepare_hoisted_prefill"):
                    op.prepare_hoisted_prefill(
                        self._bucket_ids,
                        self._bucket_weights,
                        num_valid_tokens=num_valid_tokens,
                        stream=stream,
                    )
                else:
                    op.pack_routes(self._bucket_ids, stream)

            p_pre = make_ptr(
                cutlass.Float16,
                op0._pre_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_gate_out = make_ptr(
                cutlass.Float16,
                op0._w1_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_up_out = make_ptr(
                cutlass.Float16,
                op0._w1_up_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w2_in = make_ptr(
                cutlass.Float16,
                op0._w2_in.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_w2_out = make_ptr(
                cutlass.Float16,
                op0._w2_out.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

            had_r_128_expert_pre(
                x,
                op0._pre_in,
                self.weights.packed_gate_suh,
                self._packed_ids,
                zero_invalid=False,
            )
            for op in self._bucket_ops:
                op.launch_gate(p_pre, p_gate_out, stream)

            had_r_128_expert_pre(
                x,
                op0._pre_in,
                self.weights.packed_up_suh,
                self._packed_ids,
                zero_invalid=False,
            )
            for op in self._bucket_ops:
                op.launch_up(p_pre, p_up_out, stream)

            had_r_128_expert_swiglu_bridge(
                op0._w1_out,
                op0._w1_up_out,
                op0._w2_in,
                self.weights.packed_gate_svh,
                self.weights.packed_up_svh,
                self.weights.packed_down_suh,
                self._packed_ids,
                zero_invalid=False,
            )
            for op in self._bucket_ops:
                op.launch_down(p_w2_in, p_w2_out, stream)

            had_r_128_expert_post_reduce(
                op0._w2_out, dst, self.weights.packed_down_svh, self._packed_ids, wts
            )
            return dst

        assert self._bucket_out is not None
        n_valid_ptr = (
            num_valid_tokens
            if num_valid_tokens is not None
            else self._default_valid_tokens
        )
        if not self._needs_fp32_bucket_accum:
            op, compiled, opts = (
                self._bucket_ops[0],
                self._remap_compiled[0],
                self._remap_opts[0],
            )
            launch_triton(
                _remap_mixed_rate_routes_kernel,
                compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_ids,
                    self._bucket_weights,
                    n_valid_ptr,
                ),
                self._remap_grid,
                **opts,
            )
            op(
                x,
                self._bucket_ids,
                self._bucket_weights,
                output=dst,
                num_valid_tokens=num_valid_tokens,
            )
            return dst

        assert self._bucket_accum_f32 is not None
        self._bucket_accum_f32.zero_()
        for op, compiled, opts in zip(
            self._bucket_ops, self._remap_compiled, self._remap_opts, strict=True
        ):
            launch_triton(
                _remap_mixed_rate_routes_kernel,
                compiled,
                (
                    ids,
                    wts,
                    e2b,
                    e2s,
                    self._bucket_ids,
                    self._bucket_weights,
                    n_valid_ptr,
                ),
                self._remap_grid,
                **opts,
            )
            op(
                x,
                self._bucket_ids,
                self._bucket_weights,
                output=self._bucket_out,
                num_valid_tokens=num_valid_tokens,
            )
            self._bucket_accum_f32.add_(self._bucket_out)
        dst.copy_(self._bucket_accum_f32)
        return dst


@torch.no_grad()
def dequantize_exl3_trellis_to_bf16(weight: EXL3TrellisWeight) -> torch.Tensor:
    """Materialize a dense EXL3 MUL1 linear weight as persistent contiguous BF16 ``[out, in]``.

    All temporary scratch (``locks``, ``c_tmp``, identity probe chunks, FP16
    conversion buffers) remains in ordinary/transient GPU memory so calling this
    during checkpoint loading never leaks buffers into retained storage.
    """
    from b12x.gemm import trellis_linear
    from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements
    from ignition.preparation.persistent import persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .hadamard import had_r_128

    device = weight.device
    k_dim = int(weight.in_features)
    n_dim = int(weight.out_features)
    chunk = min(256, k_dim)
    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)

    mul1 = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64, device=device).to(
        torch.int32
    )
    dummy_scale = torch.zeros((4,), dtype=torch.uint8, device=device)
    dummy_global = torch.ones((1,), dtype=torch.float32, device=device)
    locks = torch.zeros((_LOCK_ELEMENTS,), dtype=torch.int32, device=device)
    c_tmp_elems = int(
        packed_gemm_scratch_elements(
            size_n=n_dim,
            route_slots=max(64, chunk),
            moe_block_size=64,
            sms=sms,
            weight_layout="trellis_t256",
        )
    )
    c_tmp = torch.empty((c_tmp_elems,), dtype=torch.float32, device=device)
    pw = trellis_linear.prepare_weight(
        weight.trellis,
        weight.suh,
        weight.svh,
        mul1=mul1,
        codebook=weight.codebook,
        params_dtype=torch.float16,
        dummy_scale=dummy_scale,
    )
    pw = replace(pw, workspace=locks, global_scale=dummy_global)
    eye_chunk = torch.empty((chunk, k_dim), dtype=torch.bfloat16, device=device)
    y_chunk = torch.empty((chunk, n_dim), dtype=torch.bfloat16, device=device)
    input_f16 = torch.empty((chunk, k_dim), dtype=torch.float16, device=device)
    rotated_f16 = torch.empty((chunk, k_dim), dtype=torch.float16, device=device)
    gemm_output = torch.empty((chunk, n_dim), dtype=torch.float16, device=device)
    output_f16 = torch.empty((chunk, n_dim), dtype=torch.float16, device=device)
    query = trellis_linear.query_from_weight(
        pw,
        max_rows=chunk,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="provided",
        hadamard_128=had_r_128,
        gemm_output_provided=True,
        input_f16_provided=True,
        rotated_f16_provided=True,
        output_f16_provided=True,
    )
    plan = trellis_linear.plan(query, weight=pw, c_tmp=c_tmp, hadamard_128=had_r_128)
    out_t = torch.empty((k_dim, n_dim), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=False) as session:
        declare(
            session,
            (
                plan.request(
                    name="exl3_dequant",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            eye_chunk,
                            output=y_chunk,
                            gemm_output=gemm_output,
                            input_f16=input_f16,
                            rotated_f16=rotated_f16,
                            output_f16=output_f16,
                        )
                    ),
                ),
            ),
        )
        for start in range(0, k_dim, chunk):
            end = min(start + chunk, k_dim)
            n = end - start
            eye_chunk.zero_()
            idx = torch.arange(n, device=device)
            eye_chunk[idx, idx + start] = 1.0
            trellis_linear.run(
                eye_chunk,
                plan=plan,
                output=y_chunk,
                gemm_output=gemm_output,
                input_f16=input_f16,
                rotated_f16=rotated_f16,
                output_f16=output_f16,
            )
            out_t[start:end].copy_(y_chunk[:n])
    result = persistent_empty((n_dim, k_dim), dtype=torch.bfloat16, device=device)
    result.copy_(out_t.t())
    record_numeric_tensor(result)
    return result


__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "EXL3_MUL1_SENTINEL",
    "EXL3EmbeddingWeight",
    "EXL3MixedRateRoutedExpertsWeight",
    "EXL3MixedRateSwiGLURoutedExpertsWeight",
    "EXL3RoutedExpertsWeight",
    "EXL3SwiGLURoutedExpertsWeight",
    "EXL3TrellisWeight",
    "PairedTrellisProjection",
    "PreparedEXL3Embedding",
    "PreparedEXL3MixedRateRoutedExperts",
    "PreparedEXL3MixedRateSwiGLURoutedExperts",
    "PreparedEXL3RoutedExperts",
    "PreparedEXL3SwiGLURoutedExperts",
    "TrellisProjection",
    "_MAX_SMALL_M_MOE_TOKENS",
    "_exl3_bits_from_tile_i16",
    "_exl3_half_bits",
    "_normalize_exl3_bits",
    "dequantize_exl3_trellis_to_bf16",
    "exl3_bits_from_trellis",
    "exl3_disposable_tensors",
    "is_exl3_quantization",
    "release_exl3_session_state",
    "retained_storage_context",
    "validate_mul1_sentinel",
]
