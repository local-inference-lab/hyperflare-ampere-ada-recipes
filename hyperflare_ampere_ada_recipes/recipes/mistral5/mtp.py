# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 EXL3 1-layer MTP speculative drafter for Mistral 5 on Ampere and Ada."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession, compile_only_launches

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_ampere_ada_recipes.components.dsa_indexer_sm8x import (
    PreparedSparseIndexer,
    norm_and_write_dsa_index_keys_kernel,
    quantize_dsa_queries_and_weights_kernel,
)
from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3EmbeddingWeight,
    EXL3MixedRateRoutedExpertsWeight,
    EXL3RoutedExpertsWeight,
    EXL3TrellisWeight,
    PreparedEXL3MixedRateRoutedExperts,
    PreparedEXL3RoutedExperts,
    TrellisProjection,
)
from hyperflare_ampere_ada_recipes.components.fp8_sw import uses_software_fp8
from hyperflare_ampere_ada_recipes.components.selected_attention_sm8x import (
    compile_sparse_paged_gqa,
    launch_sparse_paged_gqa,
    split_row_limit,
)

from .attention import _IndexerCaps
from .config import DSAConfig, Mistral5Config, MTPConfig
from .decoder import PreparedEmbedding
from .mlp import PreparedUngatedMLP, UngatedMLPScratch, prepare_projection
from .weights import LatentMoEWeights, MTPWeights

MTP_PAGE_SIZE = 64
MTP_INDEX_HEAD_DIM = 128
MTP_INDEX_ROW_BYTES = MTP_INDEX_HEAD_DIM + 4
MTP_INDEX_PAGE_BYTES = MTP_PAGE_SIZE * MTP_INDEX_ROW_BYTES
MTP_DEFAULT_DEPTH = 3
MTP_DSA_AMAX_FLOOR = 1e-10


# ---------------------------------------------------------------------------
# Triton kernels for zero-allocation CUDA-graph-safe MTP execution
# ---------------------------------------------------------------------------


@triton.jit
def _megatron_norm_concat_kernel(
    embed_ptr,
    hidden_ptr,
    norm_e_ptr,
    norm_h_ptr,
    out_ptr,
    embed_stride,
    hidden_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Apply Megatron RMSNorm to embed and hidden and store concatenated ``[e, h]``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM

    e = tl.load(embed_ptr + row * embed_stride + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(hidden_ptr + row * hidden_stride + cols, mask=mask, other=0.0).to(tl.float32)

    if APPLY_NORM:
        we = tl.load(norm_e_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        wh = tl.load(norm_h_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        e_var = tl.sum(e * e, axis=0) / DIM
        h_var = tl.sum(h * h, axis=0) / DIM
        e_out = (e * tl.rsqrt(e_var + EPS) * we).to(tl.bfloat16)
        h_out = (h * tl.rsqrt(h_var + EPS) * wh).to(tl.bfloat16)
    else:
        e_out = e.to(tl.bfloat16)
        h_out = h.to(tl.bfloat16)

    tl.store(out_ptr + row * out_stride + cols, e_out, mask=mask)
    tl.store(out_ptr + row * out_stride + (cols + DIM), h_out, mask=mask)


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _residual_add_rms_norm_kernel(
    residual_ptr,
    delta_ptr,
    w_ptr,
    out_ptr,
    res_stride,
    delta_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + row * delta_stride + cols, mask=mask, other=0.0).to(tl.float32)
    updated_bf16 = (r + d).to(tl.bfloat16)
    tl.store(residual_ptr + row * res_stride + cols, updated_bf16, mask=mask)
    x = updated_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _residual_add_two_rms_norm_kernel(
    residual_ptr,
    routed_ptr,
    shared_ptr,
    w_ptr,
    out_ptr,
    res_stride,
    routed_stride,
    shared_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    r = tl.load(residual_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(routed_ptr + row * routed_stride + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(shared_ptr + row * shared_stride + cols, mask=mask, other=0.0).to(tl.float32)
    ffn_out = (a + b).to(tl.bfloat16).to(tl.float32)
    updated_bf16 = (r + ffn_out).to(tl.bfloat16)
    tl.store(residual_ptr + row * res_stride + cols, updated_bf16, mask=mask)
    x = updated_bf16.to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / DIM
    out = (x * tl.rsqrt(var + EPS) * w).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    x_stride,
    out_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / DIM
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / DIM
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (diff * tl.rsqrt(var + EPS) * w + b).to(tl.bfloat16)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit(do_not_specialize=["total_slots"])
def _write_bf16_kv_kernel(
    qkv_ptr,
    slot_mapping_ptr,
    key_cache_ptr,
    value_cache_ptr,
    qkv_stride,
    total_slots,
    Q_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    d = tl.arange(0, BLOCK_D)
    mask = d < HEAD_DIM
    dst_offset = (page * PAGE_SIZE + offset) * HEAD_DIM + d
    k = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + d, mask=mask, other=0.0)
    v = tl.load(qkv_ptr + row * qkv_stride + Q_SIZE + HEAD_DIM + d, mask=mask, other=0.0)
    tl.store(key_cache_ptr + dst_offset, k, mask=mask)
    tl.store(value_cache_ptr + dst_offset, v, mask=mask)


@triton.jit
def _extract_q_contiguous_kernel(
    qkv_ptr,
    q_out_ptr,
    qkv_stride,
    Q_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < Q_SIZE
    val = tl.load(qkv_ptr + row * qkv_stride + cols, mask=mask, other=0.0)
    tl.store(q_out_ptr + row * Q_SIZE + cols, val, mask=mask)


@triton.jit
def _sigmoid_bias_topk_kernel(
    logits_ptr,
    bias_ptr,
    positions_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    logits_stride,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_IN_LOGIT_SPACE: tl.constexpr,
    MASK_INACTIVE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if MASK_INACTIVE:
        pos = tl.load(positions_ptr + row)
        if pos < 0:
            k_idx = tl.arange(0, BLOCK_K)
            k_mask = k_idx < TOP_K
            tl.store(topk_ids_ptr + row * TOP_K + k_idx, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOP_K + k_idx, 0.0, mask=k_mask)
            return

    cols = tl.arange(0, BLOCK_E)
    mask = cols < NUM_EXPERTS
    logits = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        keys = (logits + bias) if BIAS_IN_LOGIT_SPACE else (scores + bias)
    else:
        keys = scores
    keys = tl.where(mask, keys, -float("inf"))

    weight_sum = tl.zeros((), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        best_idx = tl.argmax(keys, axis=0)
        best_score = tl.sum(tl.where(cols == best_idx, scores, 0.0), axis=0)
        tl.store(topk_ids_ptr + row * TOP_K + j, best_idx.to(tl.int32))
        tl.store(topk_weights_ptr + row * TOP_K + j, best_score)
        weight_sum += best_score
        keys = tl.where(cols == best_idx, -float("inf"), keys)

    inv_sum = tl.where(weight_sum > 0.0, ROUTED_SCALE / weight_sum, 0.0)
    for j in tl.static_range(TOP_K):
        w = tl.load(topk_weights_ptr + row * TOP_K + j)
        tl.store(topk_weights_ptr + row * TOP_K + j, w * inv_sum)


@triton.jit
def _prepare_decode_step_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    src_positions_ptr,
    src_active_ptr,
    src_page_table_ptr,
    work_tokens_ptr,
    work_hidden_ptr,
    work_positions_ptr,
    work_slots_ptr,
    work_cache_lens_ptr,
    work_page_table_ptr,
    src_hidden_stride,
    src_pt_stride,
    work_pt_stride,
    SRC_BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    SRC_PAGES: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_BATCH:
        return
    in_src = row < SRC_BATCH
    pos = tl.load(src_positions_ptr + row, mask=in_src, other=-1).to(tl.int64)
    is_active = tl.load(src_active_ptr + row, mask=in_src, other=0).to(tl.int1)
    active = in_src & is_active & (pos >= 0)

    tok = tl.load(src_tokens_ptr + row, mask=active, other=0).to(tl.int64)
    tl.store(work_tokens_ptr + row, tl.where(active, tok, 0))
    tl.store(work_positions_ptr + row, tl.where(active, pos, -1))

    for p0 in tl.range(0, MAX_PAGES, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        p_in_dst = p < MAX_PAGES
        p_in_src = active & (p < SRC_PAGES)
        page_val = tl.load(src_page_table_ptr + row * src_pt_stride + p, mask=p_in_src, other=-1)
        tl.store(
            work_page_table_ptr + row * work_pt_stride + p,
            tl.where(p_in_src, page_val, -1),
            mask=p_in_dst,
        )

    page_col = pos // PAGE_SIZE
    valid_page_col = active & (page_col >= 0) & (page_col < SRC_PAGES)
    phys_page = tl.load(
        src_page_table_ptr + row * src_pt_stride + page_col,
        mask=valid_page_col,
        other=-1,
    ).to(tl.int64)
    valid_slot = valid_page_col & (phys_page >= 0)
    slot = tl.where(valid_slot, phys_page * PAGE_SIZE + (pos % PAGE_SIZE), -1)
    tl.store(work_slots_ptr + row, slot)
    tl.store(work_cache_lens_ptr + row, tl.where(valid_slot, (pos + 1).to(tl.int32), 0))

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(src_hidden_ptr + row * src_hidden_stride + cols, mask=active & d_mask, other=0.0)
    tl.store(work_hidden_ptr + row * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


@triton.jit
def _init_rollout_state_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    src_positions_ptr,
    src_page_table_ptr,
    work_tokens_ptr,
    work_hidden_ptr,
    work_positions_ptr,
    work_slots_ptr,
    work_cache_lens_ptr,
    work_page_table_ptr,
    src_hidden_stride,
    src_pt_stride,
    work_pt_stride,
    SRC_BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    SRC_PAGES: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_BATCH:
        return
    in_src = row < SRC_BATCH
    pos = tl.load(src_positions_ptr + row, mask=in_src, other=-1).to(tl.int64)
    active = in_src & (pos >= 0)

    tok = tl.load(src_tokens_ptr + row, mask=active, other=0).to(tl.int64)
    tl.store(work_tokens_ptr + row, tl.where(active, tok, 0))
    tl.store(work_positions_ptr + row, tl.where(active, pos, -1))
    tl.store(work_cache_lens_ptr + row, tl.where(active, (pos + 1).to(tl.int32), 0))

    for p0 in tl.range(0, MAX_PAGES, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        p_in_dst = p < MAX_PAGES
        p_in_src = active & (p < SRC_PAGES)
        page_val = tl.load(src_page_table_ptr + row * src_pt_stride + p, mask=p_in_src, other=-1)
        tl.store(work_page_table_ptr + row * work_pt_stride + p, tl.where(p_in_src, page_val, -1), mask=p_in_dst)

    page_col = pos // PAGE_SIZE
    valid_page_col = active & (page_col >= 0) & (page_col < SRC_PAGES)
    phys_page = tl.load(src_page_table_ptr + row * src_pt_stride + page_col, mask=valid_page_col, other=-1).to(
        tl.int64
    )
    slot = tl.where(valid_page_col & (phys_page >= 0), phys_page * PAGE_SIZE + (pos % PAGE_SIZE), -1)
    tl.store(work_slots_ptr + row, slot)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(src_hidden_ptr + row * src_hidden_stride + cols, mask=active & d_mask, other=0.0)
    tl.store(work_hidden_ptr + row * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


@triton.jit
def _advance_rollout_step_kernel(
    step_tokens_ptr,
    step_hidden_ptr,
    work_tokens_ptr,
    work_hidden_ptr,
    work_positions_ptr,
    work_slots_ptr,
    work_cache_lens_ptr,
    work_page_table_ptr,
    out_tokens_ptr,
    out_hidden_ptr,
    out_tokens_row_stride,
    out_hidden_row_stride,
    out_hidden_step_stride,
    work_pt_stride,
    step_idx,
    SRC_BATCH: tl.constexpr,
    MAX_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ADVANCE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= MAX_BATCH:
        return
    pos = tl.load(work_positions_ptr + row).to(tl.int64)
    active = pos >= 0
    tok = tl.load(step_tokens_ptr + row).to(tl.int64)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(step_hidden_ptr + row * DIM + cols, mask=d_mask, other=0.0)

    if row < SRC_BATCH:
        tl.store(out_tokens_ptr + row * out_tokens_row_stride + step_idx, tl.where(active, tok, 0))
        tl.store(
            out_hidden_ptr + row * out_hidden_row_stride + step_idx * out_hidden_step_stride + cols,
            tl.where(active, h, 0.0).to(tl.bfloat16),
            mask=d_mask,
        )

    if ADVANCE:
        next_pos = tl.where(active, pos + 1, -1)
        tl.store(work_positions_ptr + row, next_pos)
        tl.store(work_cache_lens_ptr + row, tl.where(active, (next_pos + 1).to(tl.int32), 0))
        tl.store(work_tokens_ptr + row, tl.where(active, tok, 0))
        tl.store(work_hidden_ptr + row * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)

        page_col = next_pos // PAGE_SIZE
        valid_col = active & (page_col >= 0) & (page_col < MAX_PAGES)
        phys_page = tl.load(work_page_table_ptr + row * work_pt_stride + page_col, mask=valid_col, other=-1).to(
            tl.int64
        )
        slot = tl.where(valid_col & (phys_page >= 0), phys_page * PAGE_SIZE + (next_pos % PAGE_SIZE), -1)
        tl.store(work_slots_ptr + row, slot)


@triton.jit
def _pack_absorb_batch_kernel(
    src_tokens_ptr,
    src_hidden_ptr,
    start_positions_ptr,
    counts_ptr,
    page_tables_ptr,
    dst_tokens_ptr,
    dst_hidden_ptr,
    dst_slots_ptr,
    src_tok_row_stride,
    src_tok_col_stride,
    src_hid_row_stride,
    src_hid_col_stride,
    pt_row_stride,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    flat = tl.program_id(0).to(tl.int64)
    if flat >= MAX_TOKENS:
        return
    b = flat // WIDTH
    j = flat % WIDTH
    in_bounds = b < BATCH
    cnt = tl.load(counts_ptr + b, mask=in_bounds, other=0).to(tl.int64)
    start_pos = tl.load(start_positions_ptr + b, mask=in_bounds, other=-1).to(tl.int64)
    active = in_bounds & (j < cnt) & (start_pos >= 0)
    pos = start_pos + j

    tok = tl.load(src_tokens_ptr + b * src_tok_row_stride + j * src_tok_col_stride, mask=active, other=0).to(tl.int64)
    tl.store(dst_tokens_ptr + flat, tl.where(active, tok, 0))

    page_col = pos // PAGE_SIZE
    valid_col = active & (page_col >= 0) & (page_col < MAX_PAGES)
    phys_page = tl.load(page_tables_ptr + b * pt_row_stride + page_col, mask=valid_col, other=-1).to(tl.int64)
    slot = tl.where(valid_col & (phys_page >= 0), phys_page * PAGE_SIZE + (pos % PAGE_SIZE), -1)
    tl.store(dst_slots_ptr + flat, slot)

    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h = tl.load(
        src_hidden_ptr + b * src_hid_row_stride + j * src_hid_col_stride + cols,
        mask=active & d_mask,
        other=0.0,
    )
    tl.store(dst_hidden_ptr + flat * DIM + cols, tl.where(active, h, 0.0).to(tl.bfloat16), mask=d_mask)


# ---------------------------------------------------------------------------
# Cache pool and metadata containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MTPPool:
    """Paged BF16 KV cache and planar FP8 DSA index K cache for Mistral 5's MTP layer."""

    key_cache: torch.Tensor
    value_cache: torch.Tensor
    index_k_cache: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.key_cache.ndim != 4
            or self.value_cache.shape != self.key_cache.shape
            or self.key_cache.dtype != torch.bfloat16
            or self.value_cache.dtype != torch.bfloat16
            or not self.key_cache.is_contiguous()
            or not self.value_cache.is_contiguous()
        ):
            raise ValueError(
                "MTPPool requires contiguous BF16 key_cache and value_cache with shape "
                "[num_pages, page_size, kv_heads, head_dim]"
            )
        num_pages, page_size, kv_heads, _head_dim = self.key_cache.shape
        if kv_heads != 1:
            raise ValueError(f"Mistral 5 MTP Sparse MQA requires kv_heads=1, got {kv_heads}")
        if page_size != MTP_PAGE_SIZE:
            raise ValueError(f"MTPPool requires page_size={MTP_PAGE_SIZE}, got {page_size}")
        expected_idx_shape = (num_pages, page_size * MTP_INDEX_ROW_BYTES)
        if (
            tuple(self.index_k_cache.shape) != expected_idx_shape
            or self.index_k_cache.dtype != torch.uint8
            or not self.index_k_cache.is_contiguous()
        ):
            raise ValueError(
                f"MTPPool index_k_cache must be contiguous uint8 {expected_idx_shape}, "
                f"got {self.index_k_cache.dtype} {tuple(self.index_k_cache.shape)}"
            )
        if self.key_cache.device != self.value_cache.device or self.key_cache.device != self.index_k_cache.device:
            raise ValueError("MTPPool tensors must reside on the same device")

    @classmethod
    def bytes_per_page(
        cls,
        *,
        head_dim: int = 256,
        kv_heads: int = 1,
        page_size: int = MTP_PAGE_SIZE,
        index_head_dim: int = MTP_INDEX_HEAD_DIM,
    ) -> int:
        kv_bytes = 2 * page_size * kv_heads * head_dim * 2
        idx_bytes = page_size * (index_head_dim + 4)
        return kv_bytes + idx_bytes

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        device: torch.device | str,
        *,
        head_dim: int = 256,
        kv_heads: int = 1,
        page_size: int = MTP_PAGE_SIZE,
    ) -> MTPPool:
        if type(num_pages) is not int or num_pages <= 0:
            raise ValueError(f"MTPPool requires positive integer num_pages, got {num_pages!r}")
        dev = torch.device(device)
        key_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
        value_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=dev)
        index_k_cache = torch.zeros((num_pages, page_size * MTP_INDEX_ROW_BYTES), dtype=torch.uint8, device=dev)
        return cls(key_cache=key_cache, value_cache=value_cache, index_k_cache=index_k_cache)

    @classmethod
    def from_views(
        cls,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
    ) -> MTPPool:
        return cls(key_cache=key_cache, value_cache=value_cache, index_k_cache=index_k_cache)

    @property
    def num_pages(self) -> int:
        return int(self.key_cache.shape[0])

    @property
    def page_size(self) -> int:
        return int(self.key_cache.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.key_cache.shape[3])

    @property
    def device(self) -> torch.device:
        return self.key_cache.device

    @property
    def nbytes(self) -> int:
        return self.key_cache.nbytes + self.value_cache.nbytes + self.index_k_cache.nbytes

    def zero_(self) -> None:
        self.key_cache.zero_()
        self.value_cache.zero_()
        self.index_k_cache.zero_()


@dataclass(frozen=True)
class MTPMetadata:
    """Device-resident fixed-shape attention and indexer metadata for MTP calls."""

    positions: torch.Tensor
    slot_mapping: torch.Tensor
    page_table: torch.Tensor
    indexer_page_table: torch.Tensor
    cache_lengths: torch.Tensor
    request_ids: torch.Tensor

    @classmethod
    def allocate(
        cls,
        rows: int,
        max_pages: int,
        device: torch.device | str,
        *,
        batch: int | None = None,
    ) -> MTPMetadata:
        if rows <= 0 or max_pages <= 0:
            raise ValueError("MTPMetadata requires positive rows and max_pages")
        dev = torch.device(device)
        batch_rows = rows if batch is None else int(batch)
        page_table = torch.full((batch_rows, max_pages), -1, dtype=torch.int32, device=dev)
        indexer_page_table = (
            page_table
            if batch_rows == rows
            else (
                page_table[:1].expand(rows, max_pages)
                if batch_rows == 1
                else torch.full((rows, max_pages), -1, dtype=torch.int32, device=dev)
            )
        )
        request_ids = (
            torch.arange(rows, dtype=torch.int32, device=dev)
            if batch_rows == rows
            else torch.zeros((rows,), dtype=torch.int32, device=dev)
        )
        return cls(
            positions=torch.full((rows,), -1, dtype=torch.int64, device=dev),
            slot_mapping=torch.full((rows,), -1, dtype=torch.int64, device=dev),
            page_table=page_table,
            indexer_page_table=indexer_page_table,
            cache_lengths=torch.zeros((rows,), dtype=torch.int32, device=dev),
            request_ids=request_ids,
        )

    @property
    def shared_page_table(self) -> bool:
        return self.indexer_page_table.stride(0) == 0

    def rows(self, count: int) -> MTPMetadata:
        capacity = int(self.positions.shape[0])
        if type(count) is not int or not 0 < count <= capacity:
            raise ValueError(f"MTPMetadata slice count {count!r} must lie in [1, {capacity}]")
        if int(self.page_table.shape[0]) != capacity:
            raise ValueError("MTPMetadata.rows requires decode layout with batch == rows")
        pt = self.page_table[:count]
        return MTPMetadata(
            positions=self.positions[:count],
            slot_mapping=self.slot_mapping[:count],
            page_table=pt,
            indexer_page_table=pt if self.indexer_page_table is self.page_table else self.indexer_page_table[:count],
            cache_lengths=self.cache_lengths[:count],
            request_ids=self.request_ids[:count],
        )

    @classmethod
    def for_decode_batch(
        cls,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> MTPMetadata:
        if positions.ndim != 1 or page_tables.ndim != 2 or positions.shape[0] != page_tables.shape[0]:
            raise ValueError("positions [B] and page_tables [B, P] must share batch dimension")
        dev = positions.device
        batch, max_pages = (int(d) for d in page_tables.shape)
        pos = positions.to(dtype=torch.int64, device=dev).contiguous()
        if active_mask is not None:
            pos = torch.where(active_mask.to(device=dev, dtype=torch.bool), pos, torch.full_like(pos, -1))
        pt = page_tables.to(dtype=torch.int32, device=dev).contiguous()
        active = pos >= 0
        page_col = (pos // MTP_PAGE_SIZE).clamp(0, max_pages - 1)
        phys_page = pt.gather(1, page_col.unsqueeze(1)).squeeze(1).to(torch.int64)
        valid = active & (pos // MTP_PAGE_SIZE < max_pages) & (phys_page >= 0)
        slot_mapping = torch.where(
            valid, phys_page * MTP_PAGE_SIZE + (pos % MTP_PAGE_SIZE), torch.full_like(pos, -1)
        )
        cache_lengths = torch.where(
            valid, (pos + 1).to(torch.int32), torch.zeros(batch, dtype=torch.int32, device=dev)
        )
        request_ids = torch.arange(batch, dtype=torch.int32, device=dev)
        return cls(
            positions=pos,
            slot_mapping=slot_mapping,
            page_table=pt,
            indexer_page_table=pt,
            cache_lengths=cache_lengths,
            request_ids=request_ids,
        )


@dataclass(frozen=True)
class MTPRolloutOutputs:
    """Outputs of a multi-step MTP autoregressive rollout."""

    draft_tokens: torch.Tensor
    hidden_states: torch.Tensor
    logits: torch.Tensor | None = None


def _select_qsa_splits(rows: int, kv_heads: int, selection_width: int) -> int:
    if rows > split_row_limit(kv_heads):
        return 1
    max_tiles = math.ceil(selection_width / 16)
    if rows <= 2:
        target = 32
    elif rows <= 32:
        target = 16
    else:
        target = 8
    splits = 1
    while splits * 2 <= target and splits * 2 <= max_tiles:
        splits *= 2
    return splits


@dataclass(frozen=True)
class _MTPCacheWriteBuffers:
    """Contiguous scratch tensors backing one or more serialized MTP cache-write lanes."""

    token_ids: torch.Tensor
    input_hidden: torch.Tensor
    embedded: torch.Tensor
    fused_in: torch.Tensor
    residual: torch.Tensor
    normed: torch.Tensor
    qkv: torch.Tensor
    kw_idx: torch.Tensor
    slot_mapping: torch.Tensor

    def rows(self, count: int) -> _MTPCacheWriteBuffers:
        capacity = int(self.token_ids.shape[0])
        if type(count) is not int or not 0 < count <= capacity:
            raise ValueError(f"MTP cache-write slice count {count!r} must lie in [1, {capacity}]")
        return _MTPCacheWriteBuffers(
            token_ids=self.token_ids[:count],
            input_hidden=self.input_hidden[:count],
            embedded=self.embedded[:count],
            fused_in=self.fused_in[:count],
            residual=self.residual[:count],
            normed=self.normed[:count],
            qkv=self.qkv[:count],
            kw_idx=self.kw_idx[:count],
            slot_mapping=self.slot_mapping[:count],
        )


class _MTPCacheWriteLane:
    """Fixed-capacity TP=1 cache-write MTP lane for paged BF16 KV and FP8 DSA index absorption."""

    def __init__(
        self,
        *,
        rows: int,
        config: Mistral5Config,
        mtp_cfg: MTPConfig,
        dsa_cfg: DSAConfig,
        weights: MTPWeights,
        tok_embeddings: EXL3EmbeddingWeight | torch.Tensor,
        pool: MTPPool,
        session: PreparationSession,
        workspace: ScratchArena,
        activation_mode: str,
        name: str,
        slot_mapping: torch.Tensor | None = None,
        buffers: _MTPCacheWriteBuffers | None = None,
    ) -> None:
        self.rows = rows
        self.config = config
        self.mtp_cfg = mtp_cfg
        self.dsa_cfg = dsa_cfg
        self.weights = weights
        self.pool = pool

        device = pool.device
        dim = config.dim
        head_dim = config.head_dim
        local_q_heads = weights.attention.local_q_heads
        q_size = weights.attention.q_size
        kv_size = weights.attention.kv_size
        qkv_width = q_size + 2 * kv_size
        idx_heads = dsa_cfg.n_heads
        idx_dim = dsa_cfg.head_dim
        assert weights.attention.indexer is not None

        self.dim = dim
        self.head_dim = head_dim
        self.local_q_heads = local_q_heads
        self.q_size = q_size
        self.apply_megatron_norm = mtp_cfg.norm_strategy == "megatron"

        if buffers is None:
            buffers = _MTPCacheWriteBuffers(
                token_ids=torch.zeros((rows,), dtype=torch.int64, device=device),
                input_hidden=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                embedded=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                fused_in=torch.zeros((rows, 2 * dim), dtype=torch.bfloat16, device=device),
                residual=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                normed=torch.zeros((rows, dim), dtype=torch.bfloat16, device=device),
                qkv=torch.zeros((rows, qkv_width), dtype=torch.bfloat16, device=device),
                kw_idx=torch.zeros((rows, idx_dim + idx_heads), dtype=torch.bfloat16, device=device),
                slot_mapping=(
                    torch.full((rows,), -1, dtype=torch.int64, device=device)
                    if slot_mapping is None
                    else slot_mapping
                ),
            )
        elif int(buffers.token_ids.shape[0]) != rows:
            raise ValueError(
                f"MTP cache-write buffers have {int(buffers.token_ids.shape[0])} rows, expected {rows}"
            )

        self._cache_write_buffers = buffers
        self.token_ids = buffers.token_ids
        self.input_hidden = buffers.input_hidden
        self.embedded = buffers.embedded
        self.fused_in = buffers.fused_in
        self.residual = buffers.residual
        self.normed = buffers.normed
        self.qkv = buffers.qkv
        self.kw_idx = buffers.kw_idx
        self.slot_mapping = buffers.slot_mapping

        self.embedding = PreparedEmbedding(
            tok_embeddings, self.token_ids, self.embedded, session=session, name=f"{name}.embed"
        )
        self.mtp_linear = prepare_projection(
            self.fused_in,
            weights.linear,
            self.residual,
            session=session,
            name=f"{name}.mtp_linear",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.qkv_proj = prepare_projection(
            self.normed,
            weights.attention.qkv_proj,
            self.qkv,
            session=session,
            name=f"{name}.qkv",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.idx_wk_weights = prepare_projection(
            self.normed,
            weights.attention.indexer.wk_weights_proj,
            self.kw_idx,
            session=session,
            name=f"{name}.idx_wk_weights",
        )

        dim_block = triton.next_power_of_2(dim)
        head_block = triton.next_power_of_2(head_dim)
        self._dummy_norm_e = weights.norm_e if weights.norm_e is not None else weights.norm
        self._dummy_norm_h = weights.norm_h if weights.norm_h is not None else weights.norm

        self._megatron_opts = dict(
            DIM=dim,
            EPS=config.norm_eps,
            APPLY_NORM=self.apply_megatron_norm,
            BLOCK=dim_block,
            num_warps=8,
        )
        self._megatron_prog = prepare_triton(
            _megatron_norm_concat_kernel,
            (
                self.embedded,
                self.input_hidden,
                self._dummy_norm_e,
                self._dummy_norm_h,
                self.fused_in,
                self.embedded.stride(0),
                self.input_hidden.stride(0),
                self.fused_in.stride(0),
            ),
            (rows, 1, 1),
            **self._megatron_opts,
        ).compiled

        self._rms_dim_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        self._rms_dim_prog = prepare_triton(
            _rms_norm_kernel,
            (self.residual, weights.attention_norm, self.normed, self.residual.stride(0), self.normed.stride(0)),
            (rows, 1, 1),
            **self._rms_dim_opts,
        ).compiled

        total_slots = int(pool.num_pages * MTP_PAGE_SIZE)
        self._write_kv_opts = dict(
            Q_SIZE=q_size,
            HEAD_DIM=head_dim,
            PAGE_SIZE=MTP_PAGE_SIZE,
            BLOCK_D=head_block,
            num_warps=4,
        )
        self._write_kv_prog = prepare_triton(
            _write_bf16_kv_kernel,
            (
                self.qkv,
                self.slot_mapping,
                pool.key_cache,
                pool.value_cache,
                self.qkv.stride(0),
                total_slots,
            ),
            (rows, 1, 1),
            **self._write_kv_opts,
        ).compiled

        self._software_fp8 = uses_software_fp8(pool.device)
        self._dsa_k_opts = dict(
            k_row_stride=int(self.kw_idx.stride(0)),
            cache_page_stride=int(pool.index_k_cache.stride(0)),
            EPS=float(dsa_cfg.norm_eps),
            AMAX_FLOOR=MTP_DSA_AMAX_FLOOR,
            HEAD_DIM=idx_dim,
            PAGE_TOKENS=MTP_PAGE_SIZE,
            APPLY_NORM=True,
            SOFTWARE_FP8=self._software_fp8,
            num_warps=2,
        )
        self._dsa_k_prog = prepare_triton(
            norm_and_write_dsa_index_keys_kernel,
            (
                self.kw_idx,
                weights.attention.indexer.k_norm_weight,
                weights.attention.indexer.k_norm_bias,
                self.slot_mapping,
                pool.index_k_cache,
                total_slots,
            ),
            (rows, 1, 1),
            **self._dsa_k_opts,
        ).compiled

    def cache_write_buffers(self) -> _MTPCacheWriteBuffers:
        return self._cache_write_buffers

    def rebind_pool(self, pool: MTPPool) -> None:
        if not isinstance(pool, MTPPool):
            raise TypeError(f"rebind_pool requires MTPPool, got {type(pool).__name__}")
        if pool.device != self.pool.device:
            raise ValueError(f"rebind_pool device {pool.device} != lane device {self.pool.device}")
        self.pool = pool

    def disposable_tensors(self) -> list[torch.Tensor]:
        tensors = (
            self.token_ids,
            self.input_hidden,
            self.embedded,
            self.fused_in,
            self.residual,
            self.normed,
            self.qkv,
            self.kw_idx,
            self.slot_mapping,
        )
        seen: set[int] = set()
        result: list[torch.Tensor] = []
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.is_cuda and id(t) not in seen:
                seen.add(id(t))
                result.append(t)
        return result

    def run_cache_write(self) -> None:
        """Populate MTP BF16 KV and FP8 DSA index K caches for the bound lane inputs."""
        self.embedding(self.token_ids)
        launch_triton(
            _megatron_norm_concat_kernel,
            self._megatron_prog,
            (
                self.embedded,
                self.input_hidden,
                self._dummy_norm_e,
                self._dummy_norm_h,
                self.fused_in,
                self.embedded.stride(0),
                self.input_hidden.stride(0),
                self.fused_in.stride(0),
            ),
            (self.rows, 1, 1),
            **self._megatron_opts,
        )
        self.mtp_linear(self.fused_in)
        launch_triton(
            _rms_norm_kernel,
            self._rms_dim_prog,
            (
                self.residual,
                self.weights.attention_norm,
                self.normed,
                self.residual.stride(0),
                self.normed.stride(0),
            ),
            (self.rows, 1, 1),
            **self._rms_dim_opts,
        )
        self.qkv_proj(self.normed)
        total_slots = int(self.pool.num_pages * MTP_PAGE_SIZE)
        launch_triton(
            _write_bf16_kv_kernel,
            self._write_kv_prog,
            (
                self.qkv,
                self.slot_mapping,
                self.pool.key_cache,
                self.pool.value_cache,
                self.qkv.stride(0),
                total_slots,
            ),
            (self.rows, 1, 1),
            **self._write_kv_opts,
        )
        self.idx_wk_weights(self.normed)
        assert self.weights.attention.indexer is not None
        launch_triton(
            norm_and_write_dsa_index_keys_kernel,
            self._dsa_k_prog,
            (
                self.kw_idx,
                self.weights.attention.indexer.k_norm_weight,
                self.weights.attention.indexer.k_norm_bias,
                self.slot_mapping,
                self.pool.index_k_cache,
                total_slots,
            ),
            (self.rows, 1, 1),
            **self._dsa_k_opts,
        )


@dataclass(frozen=True)
class _MTPLaneBuffers:
    """Contiguous scratch tensors backing serialized MTP decode lanes across batch capacities."""

    metadata: MTPMetadata
    cache_write: _MTPCacheWriteBuffers
    shortcut_in: torch.Tensor
    q_contig: torch.Tensor
    attn_heads_out: torch.Tensor
    attn_out: torch.Tensor
    q_idx_in: torch.Tensor
    q_idx: torch.Tensor
    q_idx_fp8: torch.Tensor
    query_weights: torch.Tensor
    selected_positions: torch.Tensor
    partial_output_flat: torch.Tensor | None
    partial_lse_flat: torch.Tensor | None
    router_logits: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    latent_in: torch.Tensor
    routed_latent: torch.Tensor
    routed_normed: torch.Tensor
    routed_out: torch.Tensor
    shared_scratch: UngatedMLPScratch
    output_hidden: torch.Tensor
    logits: torch.Tensor | None
    draft_tokens_step: torch.Tensor | None

    def rows(self, count: int) -> _MTPLaneBuffers:
        capacity = int(self.output_hidden.shape[0])
        if type(count) is not int or not 0 < count <= capacity:
            raise ValueError(f"MTP lane buffer slice count {count!r} must lie in [1, {capacity}]")
        meta_slice = self.metadata.rows(count)
        cw_slice = self.cache_write.rows(count)
        cw_bound = _MTPCacheWriteBuffers(
            token_ids=cw_slice.token_ids,
            input_hidden=cw_slice.input_hidden,
            embedded=cw_slice.embedded,
            fused_in=cw_slice.fused_in,
            residual=cw_slice.residual,
            normed=cw_slice.normed,
            qkv=cw_slice.qkv,
            kw_idx=cw_slice.kw_idx,
            slot_mapping=meta_slice.slot_mapping,
        )
        shortcut = cw_bound.normed if self.shortcut_in is self.cache_write.normed else self.shortcut_in[:count]
        return _MTPLaneBuffers(
            metadata=meta_slice,
            cache_write=cw_bound,
            shortcut_in=shortcut,
            q_contig=self.q_contig[:count],
            attn_heads_out=self.attn_heads_out[:count],
            attn_out=self.attn_out[:count],
            q_idx_in=self.q_idx_in[:count],
            q_idx=self.q_idx[:count],
            q_idx_fp8=self.q_idx_fp8[:count],
            query_weights=self.query_weights[:count],
            selected_positions=self.selected_positions[:count],
            partial_output_flat=self.partial_output_flat,
            partial_lse_flat=self.partial_lse_flat,
            router_logits=self.router_logits[:count],
            topk_ids=self.topk_ids[:count],
            topk_weights=self.topk_weights[:count],
            latent_in=self.latent_in[:count],
            routed_latent=self.routed_latent[:count],
            routed_normed=self.routed_normed[:count],
            routed_out=self.routed_out[:count],
            shared_scratch=self.shared_scratch.rows(count),
            output_hidden=self.output_hidden[:count],
            logits=None if self.logits is None else self.logits[:count],
            draft_tokens_step=None if self.draft_tokens_step is None else self.draft_tokens_step[:count],
        )


class _MTPLane(_MTPCacheWriteLane):
    """Fixed-capacity TP=1 prepared EXL3 MTP execution lane (decode batch or prefill chunk)."""

    def __init__(
        self,
        *,
        rows: int,
        mode: str,
        max_pages: int,
        config: Mistral5Config,
        mtp_cfg: MTPConfig,
        dsa_cfg: DSAConfig,
        weights: MTPWeights,
        tok_embeddings: EXL3EmbeddingWeight | torch.Tensor,
        lm_head: EXL3TrellisWeight | torch.Tensor | None,
        pool: MTPPool,
        session: PreparationSession,
        workspace: ScratchArena,
        activation_mode: str,
        name: str,
        lane_buffers: _MTPLaneBuffers | None = None,
        min_partial_rows: int = 0,
    ) -> None:
        self.mode = mode
        self.max_pages = max_pages
        device = pool.device
        self.metadata = (
            MTPMetadata.allocate(rows, max_pages, device, batch=rows if mode == "decode" else 1)
            if lane_buffers is None
            else lane_buffers.metadata
        )
        super().__init__(
            rows=rows,
            config=config,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            weights=weights,
            tok_embeddings=tok_embeddings,
            pool=pool,
            session=session,
            workspace=workspace,
            activation_mode=activation_mode,
            name=name,
            slot_mapping=self.metadata.slot_mapping,
            buffers=None if lane_buffers is None else lane_buffers.cache_write,
        )

        dim = config.dim
        head_dim = config.head_dim
        local_q_heads = weights.attention.local_q_heads
        q_size = weights.attention.q_size
        moe_cfg = config.moe
        latent_dim = moe_cfg.expert_latent_dim
        assert isinstance(weights.ffn, LatentMoEWeights)
        assert weights.attention.indexer is not None
        shared_w1 = weights.ffn.shared_experts.w1
        shared_inter = (
            int(shared_w1.shape[0])
            if isinstance(shared_w1, torch.Tensor)
            else int(shared_w1.out_features)
        )
        idx_heads = dsa_cfg.n_heads
        idx_dim = dsa_cfg.head_dim
        topk = dsa_cfg.topk

        self.softmax_scale = head_dim**-0.5
        self.direct_kv_warps = 2
        self.splits = _select_qsa_splits(rows, kv_heads=1, selection_width=topk)

        if lane_buffers is None:
            self.shortcut_in = (
                torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
                if mtp_cfg.shortcut_moe
                else self.normed
            )
            self.q_contig = torch.zeros((rows, local_q_heads, head_dim), dtype=torch.bfloat16, device=device)
            self.attn_heads_out = torch.zeros((rows, local_q_heads, head_dim), dtype=torch.bfloat16, device=device)
            self.attn_out = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)

            self.q_idx_in = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            self.q_idx = torch.zeros((rows, idx_heads * idx_dim), dtype=torch.bfloat16, device=device)
            self.q_idx_fp8 = torch.zeros((rows, idx_heads, idx_dim), dtype=torch.float8_e4m3fn, device=device)
            self.query_weights = torch.zeros((rows, idx_heads), dtype=torch.float32, device=device)
            self.selected_positions = torch.full((rows, topk), -1, dtype=torch.int32, device=device)

            needed_partial_rows = max(rows * self.splits if self.splits > 1 else 0, int(min_partial_rows))
            partial_output_flat = (
                torch.zeros((needed_partial_rows, local_q_heads, head_dim), dtype=torch.float32, device=device)
                if needed_partial_rows > 0
                else None
            )
            partial_lse_flat = (
                torch.zeros((needed_partial_rows, local_q_heads), dtype=torch.float32, device=device)
                if needed_partial_rows > 0
                else None
            )

            self.router_logits = torch.zeros((rows, moe_cfg.num_experts), dtype=torch.bfloat16, device=device)
            self.topk_ids = torch.zeros((rows, moe_cfg.num_experts_per_tok), dtype=torch.int32, device=device)
            self.topk_weights = torch.full(
                (rows, moe_cfg.num_experts_per_tok),
                moe_cfg.routed_scale / moe_cfg.num_experts_per_tok,
                dtype=torch.float32,
                device=device,
            )
            self.latent_in = torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
            self.routed_latent = torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
            self.routed_normed = torch.zeros((rows, latent_dim), dtype=torch.bfloat16, device=device)
            self.routed_out = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)
            self.shared_scratch = UngatedMLPScratch.allocate(rows, dim, shared_inter, device)
            self.output_hidden = torch.zeros((rows, dim), dtype=torch.bfloat16, device=device)

            if lm_head is not None:
                vocab_rows = (
                    int(lm_head.out_features)
                    if isinstance(lm_head, EXL3TrellisWeight)
                    else int(lm_head.shape[0])
                )
                logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
                self.logits: torch.Tensor | None = torch.zeros((rows, vocab_rows), dtype=logits_dtype, device=device)
                self.draft_tokens_step: torch.Tensor | None = torch.zeros((rows,), dtype=torch.int64, device=device)
            else:
                self.logits = None
                self.draft_tokens_step = None
        else:
            self.shortcut_in = lane_buffers.shortcut_in
            self.q_contig = lane_buffers.q_contig
            self.attn_heads_out = lane_buffers.attn_heads_out
            self.attn_out = lane_buffers.attn_out
            self.q_idx_in = lane_buffers.q_idx_in
            self.q_idx = lane_buffers.q_idx
            self.q_idx_fp8 = lane_buffers.q_idx_fp8
            self.query_weights = lane_buffers.query_weights
            self.selected_positions = lane_buffers.selected_positions
            partial_output_flat = lane_buffers.partial_output_flat
            partial_lse_flat = lane_buffers.partial_lse_flat
            self.router_logits = lane_buffers.router_logits
            self.topk_ids = lane_buffers.topk_ids
            self.topk_weights = lane_buffers.topk_weights
            self.latent_in = lane_buffers.latent_in
            self.routed_latent = lane_buffers.routed_latent
            self.routed_normed = lane_buffers.routed_normed
            self.routed_out = lane_buffers.routed_out
            self.shared_scratch = lane_buffers.shared_scratch
            self.output_hidden = lane_buffers.output_hidden
            self.logits = lane_buffers.logits if lm_head is not None else None
            self.draft_tokens_step = lane_buffers.draft_tokens_step if lm_head is not None else None

        self._partial_output_flat = partial_output_flat
        self._partial_lse_flat = partial_lse_flat
        if self.splits > 1:
            assert partial_output_flat is not None and partial_lse_flat is not None
            split_rows = rows * self.splits
            if partial_output_flat.shape[0] < split_rows or partial_lse_flat.shape[0] < split_rows:
                raise ValueError(
                    f"{name}: shared partial split buffer has {partial_output_flat.shape[0]} rows, "
                    f"need {split_rows}"
                )
            self.partial_output: torch.Tensor | None = partial_output_flat[:split_rows].view(
                rows, self.splits, local_q_heads, head_dim
            )
            self.partial_lse: torch.Tensor | None = partial_lse_flat[:split_rows].view(
                rows, self.splits, local_q_heads
            )
        else:
            self.partial_output = None
            self.partial_lse = None

        self._lane_buffers = _MTPLaneBuffers(
            metadata=self.metadata,
            cache_write=self.cache_write_buffers(),
            shortcut_in=self.shortcut_in,
            q_contig=self.q_contig,
            attn_heads_out=self.attn_heads_out,
            attn_out=self.attn_out,
            q_idx_in=self.q_idx_in,
            q_idx=self.q_idx,
            q_idx_fp8=self.q_idx_fp8,
            query_weights=self.query_weights,
            selected_positions=self.selected_positions,
            partial_output_flat=partial_output_flat,
            partial_lse_flat=partial_lse_flat,
            router_logits=self.router_logits,
            topk_ids=self.topk_ids,
            topk_weights=self.topk_weights,
            latent_in=self.latent_in,
            routed_latent=self.routed_latent,
            routed_normed=self.routed_normed,
            routed_out=self.routed_out,
            shared_scratch=self.shared_scratch,
            output_hidden=self.output_hidden,
            logits=self.logits,
            draft_tokens_step=self.draft_tokens_step,
        )

        self.wo_proj = prepare_projection(
            self.attn_heads_out.view(rows, q_size),
            weights.attention.wo,
            self.attn_out,
            session=session,
            name=f"{name}.wo",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.idx_wq_b = prepare_projection(
            self.q_idx_in,
            weights.attention.indexer.wq_b,
            self.q_idx,
            session=session,
            name=f"{name}.idx_wq_b",
            workspace=workspace,
        )
        self.router_proj = prepare_projection(
            self.shortcut_in,
            weights.ffn.gate,
            self.router_logits,
            session=session,
            name=f"{name}.router_gate",
        )
        self.down_proj = prepare_projection(
            self.shortcut_in,
            weights.ffn.routed_expert_down_proj,
            self.latent_in,
            session=session,
            name=f"{name}.routed_down",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        if isinstance(weights.ffn.experts, EXL3MixedRateRoutedExpertsWeight):
            self.routed_experts: PreparedEXL3RoutedExperts | PreparedEXL3MixedRateRoutedExperts = (
                PreparedEXL3MixedRateRoutedExperts(
                    self.latent_in,
                    weights.ffn.experts,
                    self.topk_ids,
                    self.topk_weights,
                    self.routed_latent,
                    session=session,
                    name=f"{name}.routed_experts",
                    workspace=workspace,
                )
            )
        elif isinstance(weights.ffn.experts, EXL3RoutedExpertsWeight):
            self.routed_experts = PreparedEXL3RoutedExperts(
                self.latent_in,
                weights.ffn.experts,
                self.topk_ids,
                self.topk_weights,
                self.routed_latent,
                session=session,
                name=f"{name}.routed_experts",
                workspace=workspace,
            )
        else:
            raise TypeError(
                f"{name}: MTP routed experts must be EXL3RoutedExpertsWeight or "
                f"EXL3MixedRateRoutedExpertsWeight, got {type(weights.ffn.experts).__name__}"
            )
        self.up_proj = prepare_projection(
            self.routed_normed,
            weights.ffn.routed_expert_up_proj,
            self.routed_out,
            session=session,
            name=f"{name}.routed_up",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self.shared_mlp = PreparedUngatedMLP(
            self.normed,
            weights.ffn.shared_experts.w1,
            weights.ffn.shared_experts.w2,
            self.shared_scratch.projected,
            self.shared_scratch.intermediate,
            self.shared_scratch.output,
            session=session,
            name=f"{name}.shared_mlp",
            workspace=workspace,
            clamp_scale=config.squared_relu_tanh_clamp_scale,
            activation_mode=activation_mode,
        )

        if lm_head is not None:
            assert self.logits is not None
            if isinstance(lm_head, EXL3TrellisWeight):
                self.lm_head_proj: TrellisProjection | object | None = TrellisProjection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                    workspace=workspace,
                )
            else:
                self.lm_head_proj = prepare_projection(
                    self.output_hidden,
                    lm_head,
                    self.logits,
                    session=session,
                    name=f"{name}.lm_head",
                    workspace=workspace,
                )
        else:
            self.lm_head_proj = None

        dsa_caps = _IndexerCaps(page_size=MTP_PAGE_SIZE, output_index_space="logical", supertile_k=0)
        self.dsa = PreparedSparseIndexer(
            self.q_idx_fp8,
            self.query_weights,
            pool.index_k_cache,
            self.metadata.indexer_page_table,
            self.metadata.cache_lengths,
            None,
            self.selected_positions,
            caps=dsa_caps,
            session=session,
            name=f"{name}.dsa",
            workspace=workspace,
        )
        with compile_only_launches():
            self._qsa_programs = compile_sparse_paged_gqa(
                query=self.q_contig,
                key_cache=pool.key_cache,
                value_cache=pool.value_cache,
                request_ids=self.metadata.request_ids,
                selected_positions=self.selected_positions,
                direct_kv_warps=self.direct_kv_warps,
            )

        dim_block = triton.next_power_of_2(dim)
        latent_block = triton.next_power_of_2(latent_dim)
        expert_block = triton.next_power_of_2(moe_cfg.num_experts)
        topk_block = triton.next_power_of_2(moe_cfg.num_experts_per_tok)
        self._dummy_bias = (
            weights.ffn.router_biases
            if weights.ffn.router_biases is not None
            else torch.zeros((moe_cfg.num_experts,), dtype=torch.float32, device=device)
        )

        self._rms_latent_opts = dict(DIM=latent_dim, EPS=config.norm_eps, BLOCK=latent_block, num_warps=4)
        self._rms_latent_prog = prepare_triton(
            _rms_norm_kernel,
            (
                self.routed_latent,
                weights.ffn.routed_expert_norm,
                self.routed_normed,
                self.routed_latent.stride(0),
                self.routed_normed.stride(0),
            ),
            (rows, 1, 1),
            **self._rms_latent_opts,
        ).compiled

        self._res_add_rms_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        self._res_add_rms_prog = prepare_triton(
            _residual_add_rms_norm_kernel,
            (
                self.residual,
                self.attn_out,
                weights.ffn_norm,
                self.normed,
                self.residual.stride(0),
                self.attn_out.stride(0),
                self.normed.stride(0),
            ),
            (rows, 1, 1),
            **self._res_add_rms_opts,
        ).compiled

        self._res_add2_rms_opts = dict(DIM=dim, EPS=config.norm_eps, BLOCK=dim_block, num_warps=8)
        self._res_add2_rms_prog = prepare_triton(
            _residual_add_two_rms_norm_kernel,
            (
                self.residual,
                self.routed_out,
                self.shared_scratch.output,
                weights.norm,
                self.output_hidden,
                self.residual.stride(0),
                self.routed_out.stride(0),
                self.shared_scratch.output.stride(0),
                self.output_hidden.stride(0),
            ),
            (rows, 1, 1),
            **self._res_add2_rms_opts,
        ).compiled

        self._ln_q_opts = dict(DIM=dim, EPS=dsa_cfg.norm_eps, BLOCK=dim_block, num_warps=8)
        self._ln_q_prog = prepare_triton(
            _layer_norm_kernel,
            (
                self.normed,
                weights.attention.indexer.q_input_norm_weight,
                weights.attention.indexer.q_input_norm_bias,
                self.q_idx_in,
                self.normed.stride(0),
                self.q_idx_in.stride(0),
            ),
            (rows, 1, 1),
            **self._ln_q_opts,
        ).compiled

        q_copy_block = 256
        self._extract_q_grid = (rows, triton.cdiv(q_size, q_copy_block), 1)
        self._extract_q_opts = dict(Q_SIZE=q_size, BLOCK=q_copy_block, num_warps=4)
        self._extract_q_prog = prepare_triton(
            _extract_q_contiguous_kernel,
            (self.qkv, self.q_contig.view(rows, q_size), self.qkv.stride(0)),
            self._extract_q_grid,
            **self._extract_q_opts,
        ).compiled

        self._dsa_q_grid = (rows, idx_heads, 1)
        self._dsa_q_opts = dict(
            q_row_stride=int(self.q_idx.stride(0)),
            raw_w_row_stride=int(self.kw_idx.stride(0)),
            WEIGHTS_SCALE=float(dsa_cfg.weights_scale),
            AMAX_FLOOR=MTP_DSA_AMAX_FLOOR,
            HEADS=idx_heads,
            HEAD_DIM=idx_dim,
            SOFTWARE_FP8=self._software_fp8,
            num_warps=2,
        )
        self._dsa_q_prog = prepare_triton(
            quantize_dsa_queries_and_weights_kernel,
            (
                self.q_idx,
                self.kw_idx[:, idx_dim:],
                self.q_idx_fp8.view(torch.uint8),
                self.query_weights,
            ),
            self._dsa_q_grid,
            **self._dsa_q_opts,
        ).compiled

        self._router_opts = dict(
            NUM_EXPERTS=moe_cfg.num_experts,
            TOP_K=moe_cfg.num_experts_per_tok,
            ROUTED_SCALE=moe_cfg.routed_scale,
            HAS_BIAS=weights.ffn.router_biases is not None,
            BIAS_IN_LOGIT_SPACE=(moe_cfg.router_bias_space == "logit"),
            MASK_INACTIVE=True,
            BLOCK_E=expert_block,
            BLOCK_K=topk_block,
            num_warps=4,
        )
        self._router_prog = prepare_triton(
            _sigmoid_bias_topk_kernel,
            (
                self.router_logits,
                self._dummy_bias,
                self.metadata.positions,
                self.topk_ids,
                self.topk_weights,
                self.router_logits.stride(0),
            ),
            (rows, 1, 1),
            **self._router_opts,
        ).compiled

    def lane_buffers(self) -> _MTPLaneBuffers:
        return self._lane_buffers

    def rebind_pool(self, pool: MTPPool) -> None:
        super().rebind_pool(pool)
        self.dsa.rebind_cache(pool.index_k_cache)

    def disposable_tensors(self) -> list[torch.Tensor]:
        tensors = super().disposable_tensors()
        seen = {id(t) for t in tensors}
        extra = (
            self.shortcut_in,
            self.q_contig,
            self.attn_heads_out,
            self.attn_out,
            self.q_idx_in,
            self.q_idx,
            self.q_idx_fp8,
            self.query_weights,
            self.selected_positions,
            self._partial_output_flat,
            self._partial_lse_flat,
            self.partial_output,
            self.partial_lse,
            self.router_logits,
            self.topk_ids,
            self.topk_weights,
            self.latent_in,
            self.routed_latent,
            self.routed_normed,
            self.routed_out,
            self.shared_scratch.projected,
            self.shared_scratch.intermediate,
            self.shared_scratch.output,
            self.output_hidden,
            self.logits,
            self.draft_tokens_step,
            self.metadata.positions,
            self.metadata.page_table,
            self.metadata.indexer_page_table,
            self.metadata.cache_lengths,
        )
        for item in extra:
            if isinstance(item, torch.Tensor) and item.is_cuda and id(item) not in seen:
                seen.add(id(item))
                tensors.append(item)
        return tensors

    def run_full(self, *, compute_logits: bool = True) -> None:
        """Run the complete 1-layer EXL3 MTP forward pass into fixed lane output buffers."""
        assert isinstance(self.weights.ffn, LatentMoEWeights)
        assert self.weights.attention.indexer is not None

        self.run_cache_write()
        if self.mtp_cfg.shortcut_moe:
            assert self.weights.ffn.shortcut_norm is not None
            launch_triton(
                _rms_norm_kernel,
                self._rms_dim_prog,
                (
                    self.residual,
                    self.weights.ffn.shortcut_norm,
                    self.shortcut_in,
                    self.residual.stride(0),
                    self.shortcut_in.stride(0),
                ),
                (self.rows, 1, 1),
                **self._rms_dim_opts,
            )

        launch_triton(
            _layer_norm_kernel,
            self._ln_q_prog,
            (
                self.normed,
                self.weights.attention.indexer.q_input_norm_weight,
                self.weights.attention.indexer.q_input_norm_bias,
                self.q_idx_in,
                self.normed.stride(0),
                self.q_idx_in.stride(0),
            ),
            (self.rows, 1, 1),
            **self._ln_q_opts,
        )
        self.idx_wq_b(self.q_idx_in)
        launch_triton(
            quantize_dsa_queries_and_weights_kernel,
            self._dsa_q_prog,
            (
                self.q_idx,
                self.kw_idx[:, self.dsa_cfg.head_dim :],
                self.q_idx_fp8.view(torch.uint8),
                self.query_weights,
            ),
            self._dsa_q_grid,
            **self._dsa_q_opts,
        )
        self.dsa()

        launch_triton(
            _extract_q_contiguous_kernel,
            self._extract_q_prog,
            (self.qkv, self.q_contig.view(self.rows, self.q_size), self.qkv.stride(0)),
            self._extract_q_grid,
            **self._extract_q_opts,
        )
        launch_sparse_paged_gqa(
            query=self.q_contig,
            key_cache=self.pool.key_cache,
            value_cache=self.pool.value_cache,
            block_table=self.metadata.page_table,
            request_ids=self.metadata.request_ids,
            selected_positions=self.selected_positions,
            query_positions=self.metadata.positions,
            output=self.attn_heads_out,
            partial_output=self.partial_output,
            partial_lse=self.partial_lse,
            softmax_scale=self.softmax_scale,
            block_n=16,
            splits=self.splits,
            direct_kv_warps=self.direct_kv_warps,
            _prepared=self._qsa_programs,
        )
        self.wo_proj(self.attn_heads_out.view(self.rows, self.q_size))

        launch_triton(
            _residual_add_rms_norm_kernel,
            self._res_add_rms_prog,
            (
                self.residual,
                self.attn_out,
                self.weights.ffn_norm,
                self.normed,
                self.residual.stride(0),
                self.attn_out.stride(0),
                self.normed.stride(0),
            ),
            (self.rows, 1, 1),
            **self._res_add_rms_opts,
        )

        self.router_proj(self.shortcut_in)
        launch_triton(
            _sigmoid_bias_topk_kernel,
            self._router_prog,
            (
                self.router_logits,
                self._dummy_bias,
                self.metadata.positions,
                self.topk_ids,
                self.topk_weights,
                self.router_logits.stride(0),
            ),
            (self.rows, 1, 1),
            **self._router_opts,
        )
        self.down_proj(self.shortcut_in)
        self.routed_experts(self.latent_in, self.topk_ids, self.topk_weights)
        launch_triton(
            _rms_norm_kernel,
            self._rms_latent_prog,
            (
                self.routed_latent,
                self.weights.ffn.routed_expert_norm,
                self.routed_normed,
                self.routed_latent.stride(0),
                self.routed_normed.stride(0),
            ),
            (self.rows, 1, 1),
            **self._rms_latent_opts,
        )
        self.up_proj(self.routed_normed)
        self.shared_mlp(self.normed)

        launch_triton(
            _residual_add_two_rms_norm_kernel,
            self._res_add2_rms_prog,
            (
                self.residual,
                self.routed_out,
                self.shared_scratch.output,
                self.weights.norm,
                self.output_hidden,
                self.residual.stride(0),
                self.routed_out.stride(0),
                self.shared_scratch.output.stride(0),
                self.output_hidden.stride(0),
            ),
            (self.rows, 1, 1),
            **self._res_add2_rms_opts,
        )

        if compute_logits and self.lm_head_proj is not None:
            self.lm_head_proj(self.output_hidden)


class PreparedMistral5MTP:
    """Prepared TP=1 EXL3 1-layer depth-3 MTP drafter for Mistral 5 on SM80/SM86/SM89."""

    def __init__(
        self,
        config: Mistral5Config,
        weights: MTPWeights,
        tok_embeddings: EXL3EmbeddingWeight | torch.Tensor,
        lm_head: EXL3TrellisWeight | torch.Tensor | None,
        pool: MTPPool,
        *,
        max_batch_size: int = 8,
        max_prefill_tokens: int = 256,
        decode_batch_capacities: Sequence[int] | None = None,
        absorb_capacities: Sequence[int] | None = None,
        absorb_shapes: Sequence[tuple[int, int]] | None = None,
        prefill_cache_only: bool = False,
        max_pages_per_seq: int = 64,
        default_depth: int = MTP_DEFAULT_DEPTH,
        session: PreparationSession | None = None,
        workspace: ScratchArena | None = None,
        sample_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        activation_mode: str = "auto",
        prefill_compute_logits: bool = True,
        name: str = "mistral5.mtp",
    ) -> None:
        if config.mtp is None:
            raise ValueError("Mistral5Config does not declare an MTP drafter")
        mtp_cfg = config.mtp
        if mtp_cfg.n_layers != 1:
            raise ValueError(f"PreparedMistral5MTP requires n_layers=1, got {mtp_cfg.n_layers}")
        if not mtp_cfg.is_moe or not isinstance(weights.ffn, LatentMoEWeights):
            raise ValueError("PreparedMistral5MTP requires LatentMoEWeights (is_moe=True)")
        if mtp_cfg.shortcut_moe and weights.ffn.shortcut_norm is None:
            raise ValueError("PreparedMistral5MTP with shortcut_moe=True requires shortcut_norm weights")
        dsa_cfg = mtp_cfg.dsa if mtp_cfg.dsa is not None else config.dsa
        if dsa_cfg.fp8_kv_cache:
            raise ValueError("PreparedMistral5MTP requires fp8_kv_cache=False (BF16 KV cache)")
        if weights.attention.indexer is None:
            raise ValueError("PreparedMistral5MTP requires DSA indexer weights")
        if max_batch_size <= 0 or max_prefill_tokens <= 0 or max_pages_per_seq <= 0 or default_depth <= 0:
            raise ValueError("MTP capacities and depth must be positive integers")

        if decode_batch_capacities is None:
            decode_caps = (int(max_batch_size),)
        else:
            raw_decode = tuple(decode_batch_capacities)
            if not raw_decode or any(type(c) is not int or not 0 < c <= max_batch_size for c in raw_decode):
                raise ValueError(f"decode_batch_capacities must be nonempty integers in [1, {max_batch_size}]")
            decode_caps = tuple(sorted(set(raw_decode)))

        absorb_cap_set: set[int] = set()
        if absorb_capacities is not None:
            raw_absorb = tuple(absorb_capacities)
            if not raw_absorb or any(type(c) is not int or not 0 < c <= max_prefill_tokens for c in raw_absorb):
                raise ValueError(f"absorb_capacities must be nonempty integers in [1, {max_prefill_tokens}]")
            absorb_cap_set.update(c for c in raw_absorb if c < max_prefill_tokens)
        absorb_caps = tuple(sorted(absorb_cap_set))

        self.config = config
        self.mtp_cfg = mtp_cfg
        self.dsa_cfg = dsa_cfg
        self.weights = weights
        self.tok_embeddings = tok_embeddings
        self.lm_head = lm_head
        self.pool = pool
        self.max_batch_size = int(max_batch_size)
        self.max_prefill_tokens = int(max_prefill_tokens)
        self.max_pages_per_seq = int(max_pages_per_seq)
        self.default_depth = int(default_depth)
        self.prefill_cache_only = bool(prefill_cache_only)
        self.sample_fn = sample_fn
        self.device = pool.device

        self._owned_session: PreparationSession | None = None
        if session is None:
            self._owned_session = PreparationSession(device=self.device, autotune=False)
            active_session = self._owned_session
        else:
            active_session = session

        self.workspace = ScratchArena(self.device) if workspace is None else workspace

        self._decode_capacities: tuple[int, ...] = decode_caps
        self._decode_lanes: dict[int, _MTPLane] = {}
        max_decode_partial_rows = max(
            (cap * _select_qsa_splits(cap, kv_heads=1, selection_width=dsa_cfg.topk) for cap in decode_caps),
            default=0,
        )
        shared_decode_buffers: _MTPLaneBuffers | None = None
        for cap in reversed(decode_caps):
            lane_name = f"{name}.decode" if decode_batch_capacities is None else f"{name}.decode{cap}"
            lane = _MTPLane(
                rows=cap,
                mode="decode",
                max_pages=self.max_pages_per_seq,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                lm_head=lm_head,
                pool=pool,
                session=active_session,
                workspace=self.workspace,
                activation_mode=activation_mode,
                name=lane_name,
                lane_buffers=None if shared_decode_buffers is None else shared_decode_buffers.rows(cap),
                min_partial_rows=max_decode_partial_rows if shared_decode_buffers is None else 0,
            )
            if shared_decode_buffers is None:
                shared_decode_buffers = lane.lane_buffers()
            self._decode_lanes[cap] = lane
        self._decode = self._decode_lanes[decode_caps[-1]]

        self._prefill: _MTPCacheWriteLane | _MTPLane
        if self.prefill_cache_only:
            self._prefill = _MTPCacheWriteLane(
                rows=self.max_prefill_tokens,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool,
                session=active_session,
                workspace=self.workspace,
                activation_mode=activation_mode,
                name=f"{name}.prefill",
            )
        else:
            self._prefill = _MTPLane(
                rows=self.max_prefill_tokens,
                mode="prefill",
                max_pages=self.max_pages_per_seq,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                lm_head=lm_head if prefill_compute_logits else None,
                pool=pool,
                session=active_session,
                workspace=self.workspace,
                activation_mode=activation_mode,
                name=f"{name}.prefill",
            )

        shared_absorb_buffers = self._prefill.cache_write_buffers()
        self._absorb_lanes: dict[int, _MTPCacheWriteLane] = {}
        for cap in reversed(absorb_caps):
            lane_name = f"{name}.absorb" if absorb_capacities is None else f"{name}.absorb{cap}"
            self._absorb_lanes[cap] = _MTPCacheWriteLane(
                rows=cap,
                config=config,
                mtp_cfg=mtp_cfg,
                dsa_cfg=dsa_cfg,
                weights=weights,
                tok_embeddings=tok_embeddings,
                pool=pool,
                session=active_session,
                workspace=self.workspace,
                activation_mode=activation_mode,
                name=lane_name,
                buffers=shared_absorb_buffers.rows(cap),
            )
        self._absorb_capacities: tuple[int, ...] = (*absorb_caps, self.max_prefill_tokens)

        self._rollout_draft_tokens = torch.zeros(
            (self.max_batch_size, self.default_depth), dtype=torch.int64, device=self.device
        )
        self._rollout_hidden = torch.zeros(
            (self.max_batch_size, self.default_depth, config.dim), dtype=torch.bfloat16, device=self.device
        )
        self._init_rollout_cache: dict[tuple[int, int, int], object] = {}
        self._advance_rollout_cache: dict[tuple[int, int, bool], object] = {}
        self._prepare_decode_step_cache: dict[tuple[int, int, int], object] = {}
        self._pack_absorb_cache: dict[tuple[int, int, int, int], object] = {}

        for cap, lane in self._decode_lanes.items():
            self._get_init_rollout_prog(lane, cap, self.max_pages_per_seq)
            self._get_advance_rollout_prog(lane, cap, True)
            self._get_advance_rollout_prog(lane, cap, False)
            self._compile_prepare_decode_step_prog(lane, cap, self.max_pages_per_seq)
        if 1 not in self._decode_lanes:
            lane_1 = self.decode_lane(1)
            self._get_init_rollout_prog(lane_1, 1, self.max_pages_per_seq)
            self._get_advance_rollout_prog(lane_1, 1, True)
            self._get_advance_rollout_prog(lane_1, 1, False)
            self._compile_prepare_decode_step_prog(lane_1, 1, self.max_pages_per_seq)

        compile_absorb_shapes: set[tuple[int, int]] = {(1, cap) for cap in self._absorb_capacities}
        if absorb_shapes is not None:
            for b_val, w_val in absorb_shapes:
                b_int, w_int = int(b_val), int(w_val)
                if b_int <= 0 or w_int <= 0 or b_int * w_int > self.max_prefill_tokens:
                    raise ValueError(
                        f"absorb_shapes entry {(b_int, w_int)} must have positive dims with "
                        f"batch * width <= {self.max_prefill_tokens}"
                    )
                compile_absorb_shapes.add((b_int, w_int))
        else:
            for b_int in (*self._decode_capacities, 1):
                for w_int in range(1, self.default_depth + 2):
                    if b_int * w_int <= self.max_prefill_tokens:
                        compile_absorb_shapes.add((b_int, w_int))
        for b_int, w_int in sorted(compile_absorb_shapes):
            lane = self.absorb_lane(b_int * w_int)
            self._compile_pack_absorb_prog(lane, b_int, w_int, self.max_pages_per_seq)

    @property
    def decode_capacities(self) -> tuple[int, ...]:
        return self._decode_capacities

    @property
    def absorb_capacities(self) -> tuple[int, ...]:
        return self._absorb_capacities

    def decode_lane(self, batch: int) -> _MTPLane:
        if type(batch) is not int or batch <= 0:
            raise ValueError(f"MTP decode batch must be a positive integer, got {batch!r}")
        for cap in self._decode_capacities:
            if batch <= cap:
                return self._decode_lanes[cap]
        raise ValueError(f"MTP decode batch {batch} exceeds max prepared capacity {self._decode_capacities[-1]}")

    def absorb_lane(self, tokens: int) -> _MTPCacheWriteLane:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"MTP absorb token count must be a positive integer, got {tokens!r}")
        for cap in self._absorb_capacities:
            if tokens <= cap:
                return self._prefill if cap == self.max_prefill_tokens else self._absorb_lanes[cap]
        raise ValueError(f"MTP absorb tokens {tokens} exceed max_prefill_tokens {self.max_prefill_tokens}")

    def close(self) -> None:
        if self._owned_session is not None:
            self._owned_session.close()
            self._owned_session = None

    def __enter__(self) -> PreparedMistral5MTP:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def rebind_pool(self, pool: MTPPool) -> None:
        if not isinstance(pool, MTPPool):
            raise TypeError(f"rebind_pool requires MTPPool, got {type(pool).__name__}")
        self.pool = pool
        for lane in self._decode_lanes.values():
            lane.rebind_pool(pool)
        self._prefill.rebind_pool(pool)
        for lane in self._absorb_lanes.values():
            lane.rebind_pool(pool)

    def disposable_tensors(self) -> list[torch.Tensor]:
        tensors: list[torch.Tensor] = []
        seen: set[int] = set()
        for lane in (*self._decode_lanes.values(), self._prefill, *self._absorb_lanes.values()):
            for item in lane.disposable_tensors():
                if id(item) not in seen:
                    seen.add(id(item))
                    tensors.append(item)
        for item in (self._rollout_draft_tokens, self._rollout_hidden):
            if item.is_cuda and id(item) not in seen:
                seen.add(id(item))
                tensors.append(item)
        return tensors

    def _compile_prepare_decode_step_prog(self, lane: _MTPLane, src_batch: int, src_pages: int):
        key = (lane.rows, src_batch, src_pages)
        entry = self._prepare_decode_step_cache.get(key)
        if entry is None:
            block_d = triton.next_power_of_2(self.config.dim)
            block_p = min(256, triton.next_power_of_2(self.max_pages_per_seq))
            opts = dict(
                SRC_BATCH=src_batch,
                MAX_BATCH=lane.rows,
                DIM=self.config.dim,
                SRC_PAGES=src_pages,
                MAX_PAGES=self.max_pages_per_seq,
                PAGE_SIZE=MTP_PAGE_SIZE,
                BLOCK_D=block_d,
                BLOCK_P=block_p,
                num_warps=4,
            )
            dummy_active = lane.metadata.positions[:src_batch] >= 0
            prog = prepare_triton(
                _prepare_decode_step_kernel,
                (
                    lane.token_ids[:src_batch],
                    lane.input_hidden[:src_batch],
                    lane.metadata.positions[:src_batch],
                    dummy_active,
                    lane.metadata.page_table[:src_batch, :src_pages],
                    lane.token_ids,
                    lane.input_hidden,
                    lane.metadata.positions,
                    lane.metadata.slot_mapping,
                    lane.metadata.cache_lengths,
                    lane.metadata.page_table,
                    lane.input_hidden.stride(0),
                    lane.metadata.page_table.stride(0),
                    lane.metadata.page_table.stride(0),
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._prepare_decode_step_cache[key] = entry
        return entry

    def _compile_pack_absorb_prog(
        self,
        lane: _MTPCacheWriteLane,
        batch: int,
        width: int,
        src_pages: int,
    ):
        key = (lane.rows, batch, width, src_pages)
        entry = self._pack_absorb_cache.get(key)
        if entry is None:
            opts = dict(
                BATCH=batch,
                WIDTH=width,
                MAX_TOKENS=lane.rows,
                DIM=self.config.dim,
                MAX_PAGES=src_pages,
                PAGE_SIZE=MTP_PAGE_SIZE,
                BLOCK_D=triton.next_power_of_2(self.config.dim),
                num_warps=4,
            )
            src_tokens = lane.token_ids[: batch * width].view(batch, width)
            src_hidden = lane.input_hidden[: batch * width].view(batch, width, self.config.dim)
            if batch <= self._decode.rows and src_pages <= self.max_pages_per_seq:
                start_positions = self._decode.metadata.positions[:batch]
                counts = self._decode.metadata.cache_lengths[:batch]
                page_tables = self._decode.metadata.page_table[:batch, :src_pages]
            else:
                start_positions = torch.zeros((batch,), dtype=torch.int64, device=self.device)
                counts = torch.zeros((batch,), dtype=torch.int32, device=self.device)
                page_tables = torch.full((batch, src_pages), -1, dtype=torch.int32, device=self.device)
            prog = prepare_triton(
                _pack_absorb_batch_kernel,
                (
                    src_tokens,
                    src_hidden,
                    start_positions,
                    counts,
                    page_tables,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.slot_mapping,
                    src_tokens.stride(0),
                    src_tokens.stride(1),
                    src_hidden.stride(0),
                    src_hidden.stride(1),
                    page_tables.stride(0),
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._pack_absorb_cache[key] = entry
        return entry

    @torch.no_grad()
    def prepare_decode_step_into_lane(
        self,
        lane: _MTPLane,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        """Populate a bound decode lane's inputs and metadata in place with zero allocations."""
        batch = int(tokens.shape[0])
        src_pages = int(page_tables.shape[1])
        key = (lane.rows, batch, src_pages)
        entry = self._prepare_decode_step_cache.get(key)
        if entry is None:
            raise RuntimeError(
                f"PreparedMistral5MTP.prepare_decode_step_into_lane shape {key} was not precompiled in __init__"
            )
        prog, opts = entry
        launch_triton(
            _prepare_decode_step_kernel,
            prog,
            (
                tokens,
                hidden,
                positions,
                active_mask,
                page_tables,
                lane.token_ids,
                lane.input_hidden,
                lane.metadata.positions,
                lane.metadata.slot_mapping,
                lane.metadata.cache_lengths,
                lane.metadata.page_table,
                hidden.stride(0),
                page_tables.stride(0),
                lane.metadata.page_table.stride(0),
            ),
            (lane.rows, 1, 1),
            **opts,
        )

    def _get_init_rollout_prog(self, lane: _MTPLane, src_batch: int, src_pages: int):
        key = (lane.rows, src_batch, src_pages)
        entry = self._init_rollout_cache.get(key)
        if entry is None:
            block_d = triton.next_power_of_2(self.config.dim)
            block_p = min(256, triton.next_power_of_2(self.max_pages_per_seq))
            opts = dict(
                SRC_BATCH=src_batch,
                MAX_BATCH=lane.rows,
                DIM=self.config.dim,
                SRC_PAGES=src_pages,
                MAX_PAGES=self.max_pages_per_seq,
                PAGE_SIZE=MTP_PAGE_SIZE,
                BLOCK_D=block_d,
                BLOCK_P=block_p,
                num_warps=4,
            )
            prog = prepare_triton(
                _init_rollout_state_kernel,
                (
                    lane.token_ids[:src_batch],
                    lane.input_hidden[:src_batch],
                    lane.metadata.positions[:src_batch],
                    lane.metadata.page_table[:src_batch, :src_pages],
                    lane.token_ids,
                    lane.input_hidden,
                    lane.metadata.positions,
                    lane.metadata.slot_mapping,
                    lane.metadata.cache_lengths,
                    lane.metadata.page_table,
                    lane.input_hidden.stride(0),
                    lane.metadata.page_table.stride(0),
                    lane.metadata.page_table.stride(0),
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._init_rollout_cache[key] = entry
        return entry

    def _get_advance_rollout_prog(self, lane: _MTPLane, src_batch: int, advance: bool):
        key = (lane.rows, src_batch, advance)
        entry = self._advance_rollout_cache.get(key)
        if entry is None:
            block_d = triton.next_power_of_2(self.config.dim)
            opts = dict(
                SRC_BATCH=src_batch,
                MAX_BATCH=lane.rows,
                DIM=self.config.dim,
                MAX_PAGES=self.max_pages_per_seq,
                PAGE_SIZE=MTP_PAGE_SIZE,
                ADVANCE=advance,
                BLOCK_D=block_d,
                num_warps=4,
            )
            dummy_step_tok = lane.draft_tokens_step if lane.draft_tokens_step is not None else lane.token_ids
            prog = prepare_triton(
                _advance_rollout_step_kernel,
                (
                    dummy_step_tok,
                    lane.output_hidden,
                    lane.token_ids,
                    lane.input_hidden,
                    lane.metadata.positions,
                    lane.metadata.slot_mapping,
                    lane.metadata.cache_lengths,
                    lane.metadata.page_table,
                    self._rollout_draft_tokens,
                    self._rollout_hidden,
                    self._rollout_draft_tokens.stride(0),
                    self._rollout_hidden.stride(0),
                    self._rollout_hidden.stride(1),
                    lane.metadata.page_table.stride(0),
                    0,
                ),
                (lane.rows, 1, 1),
                **opts,
            ).compiled
            entry = (prog, opts)
            self._advance_rollout_cache[key] = entry
        return entry

    def _sample_decode_tokens(self, lane: _MTPLane, out_tokens: torch.Tensor) -> torch.Tensor:
        assert lane.logits is not None
        if self.sample_fn is not None:
            self.sample_fn(lane.logits, out_tokens)
        else:
            torch.argmax(lane.logits, dim=-1, out=out_tokens)
        return lane.logits

    @torch.no_grad()
    def prefill(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        page_table: torch.Tensor,
        start_position: int = 0,
        cache_only: bool = False,
        compute_logits: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Run bulk prefill or cache-only absorption for a single sequence in fixed chunks."""
        if not cache_only and not isinstance(self._prefill, _MTPLane):
            raise RuntimeError(
                "PreparedMistral5MTP.prefill(cache_only=False) requires prefill_cache_only=False"
            )
        if token_ids.ndim != 1:
            raise ValueError(f"prefill expects 1D token_ids [T], got {tuple(token_ids.shape)}")
        seq_len = int(token_ids.shape[0])
        if tuple(hidden_states.shape) != (seq_len, self.config.dim):
            raise ValueError(
                f"hidden_states must have shape {(seq_len, self.config.dim)}, got {tuple(hidden_states.shape)}"
            )
        if seq_len == 0:
            return (None, None)
        if start_position < 0:
            raise ValueError(f"start_position must be non-negative, got {start_position}")

        pt_1d = page_table.reshape(-1).to(device=self.device, dtype=torch.int32).contiguous()
        pages_avail = int(pt_1d.shape[0])
        if pages_avail > self.max_pages_per_seq:
            raise ValueError(
                f"page_table width {pages_avail} exceeds max_pages_per_seq {self.max_pages_per_seq}"
            )
        if start_position + seq_len > pages_avail * MTP_PAGE_SIZE:
            raise ValueError(
                f"Sequence extent {start_position + seq_len} exceeds page_table capacity "
                f"{pages_avail * MTP_PAGE_SIZE}"
            )

        chunk_cap = self.max_prefill_tokens
        tok_dev = token_ids.to(device=self.device, dtype=torch.int64).contiguous()
        hid_dev = hidden_states.to(device=self.device, dtype=torch.bfloat16).contiguous()

        if cache_only:
            for offset in range(0, seq_len, chunk_cap):
                count = min(chunk_cap, seq_len - offset)
                pos_start = start_position + offset
                pos_vec = torch.arange(pos_start, pos_start + count, dtype=torch.int64, device=self.device)
                page_cols = pos_vec // MTP_PAGE_SIZE
                phys_pages = pt_1d[page_cols].to(torch.int64)
                slots = phys_pages * MTP_PAGE_SIZE + (pos_vec % MTP_PAGE_SIZE)

                write_lane = self.absorb_lane(count)
                write_lane.token_ids[:count].copy_(tok_dev[offset : offset + count])
                write_lane.input_hidden[:count].copy_(hid_dev[offset : offset + count])
                write_lane.slot_mapping[:count].copy_(slots)
                if count < write_lane.rows:
                    write_lane.token_ids[count:].zero_()
                    write_lane.input_hidden[count:].zero_()
                    write_lane.slot_mapping[count:].fill_(-1)
                write_lane.run_cache_write()
            return (None, None)

        lane = self._prefill
        assert isinstance(lane, _MTPLane)
        lane.metadata.page_table.fill_(-1)
        lane.metadata.page_table[0, :pages_avail].copy_(pt_1d)
        if not lane.metadata.shared_page_table:
            lane.metadata.indexer_page_table.fill_(-1)
            lane.metadata.indexer_page_table[:, :pages_avail].copy_(pt_1d.unsqueeze(0))
        lane.metadata.request_ids.zero_()

        out_hidden = torch.empty((seq_len, self.config.dim), dtype=torch.bfloat16, device=self.device)
        out_logits = (
            None
            if (not compute_logits or lane.logits is None)
            else torch.empty((seq_len, lane.logits.shape[1]), dtype=lane.logits.dtype, device=self.device)
        )

        for offset in range(0, seq_len, chunk_cap):
            count = min(chunk_cap, seq_len - offset)
            pos_start = start_position + offset
            pos_vec = torch.arange(pos_start, pos_start + count, dtype=torch.int64, device=self.device)
            page_cols = pos_vec // MTP_PAGE_SIZE
            phys_pages = pt_1d[page_cols].to(torch.int64)
            slots = phys_pages * MTP_PAGE_SIZE + (pos_vec % MTP_PAGE_SIZE)
            cache_lens = (pos_vec + 1).to(torch.int32)

            lane.token_ids[:count].copy_(tok_dev[offset : offset + count])
            lane.input_hidden[:count].copy_(hid_dev[offset : offset + count])
            lane.metadata.positions[:count].copy_(pos_vec)
            lane.metadata.slot_mapping[:count].copy_(slots)
            lane.metadata.cache_lengths[:count].copy_(cache_lens)
            if count < chunk_cap:
                lane.token_ids[count:].zero_()
                lane.input_hidden[count:].zero_()
                lane.metadata.positions[count:].fill_(-1)
                lane.metadata.slot_mapping[count:].fill_(-1)
                lane.metadata.cache_lengths[count:].zero_()

            lane.run_full(compute_logits=compute_logits)
            out_hidden[offset : offset + count].copy_(lane.output_hidden[:count])
            if out_logits is not None and lane.logits is not None:
                out_logits[offset : offset + count].copy_(lane.logits[:count])

        return out_hidden, out_logits

    @torch.no_grad()
    def absorb(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        page_table: torch.Tensor,
        start_position: int = 0,
    ) -> None:
        """Absorb ``(token_ids, target_hidden)`` pairs into MTP BF16 KV and DSA index caches."""
        self.prefill(
            token_ids,
            hidden_states,
            page_table=page_table,
            start_position=start_position,
            cache_only=True,
            compute_logits=False,
        )

    @torch.no_grad()
    def absorb_batch(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        start_positions: torch.Tensor,
        counts: torch.Tensor,
        page_tables: torch.Tensor,
    ) -> None:
        """Absorb variable-count accepted ``(token_ids, target_hidden)`` pairs across a batch."""
        if token_ids.ndim != 2 or hidden_states.ndim != 3:
            raise ValueError("absorb_batch expects token_ids [B, W] and hidden_states [B, W, dim]")
        batch, width = (int(d) for d in token_ids.shape)
        if tuple(hidden_states.shape) != (batch, width, self.config.dim):
            raise ValueError("absorb_batch hidden_states shape mismatch")
        if batch <= 0 or width <= 0:
            raise ValueError("absorb_batch requires positive batch and width")
        total_tokens = batch * width
        if total_tokens > self.max_prefill_tokens:
            raise ValueError(
                f"absorb_batch tokens {total_tokens} exceed max_prefill_tokens {self.max_prefill_tokens}"
            )
        src_pages = int(page_tables.shape[1])
        if int(page_tables.shape[0]) != batch or src_pages > self.max_pages_per_seq:
            raise ValueError("absorb_batch page_tables shape mismatch")

        lane = self.absorb_lane(total_tokens)
        lane_rows = lane.rows
        key = (lane_rows, batch, width, src_pages)
        entry = self._pack_absorb_cache.get(key)
        if entry is None:
            raise RuntimeError(
                f"PreparedMistral5MTP.absorb_batch shape {key} was not precompiled in __init__; "
                "pass the required (batch, width) in absorb_shapes during initialization"
            )
        prog, opts = entry
        launch_triton(
            _pack_absorb_batch_kernel,
            prog,
            (
                token_ids,
                hidden_states,
                start_positions,
                counts,
                page_tables,
                lane.token_ids,
                lane.input_hidden,
                lane.slot_mapping,
                token_ids.stride(0),
                token_ids.stride(1),
                hidden_states.stride(0),
                hidden_states.stride(1),
                page_tables.stride(0),
            ),
            (lane_rows, 1, 1),
            **opts,
        )
        lane.run_cache_write()

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        metadata: MTPMetadata,
        *,
        compute_logits: bool = True,
        out_hidden: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
        out_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute one single-token MTP decode step for ``B <= max_batch_size`` requests."""
        if token_ids.ndim != 1 or hidden_states.ndim != 2:
            raise ValueError("step expects token_ids [B] and hidden_states [B, dim]")
        batch = int(token_ids.shape[0])
        if not 0 < batch <= self._decode_capacities[-1]:
            raise ValueError(f"step batch {batch} must lie in [1, {self._decode_capacities[-1]}]")
        if tuple(hidden_states.shape) != (batch, self.config.dim):
            raise ValueError("step hidden_states shape mismatch")
        src_pages = int(metadata.page_table.shape[1])
        if int(metadata.page_table.shape[0]) != batch or src_pages > self.max_pages_per_seq:
            raise ValueError("step metadata page_table shape mismatch")

        d = self.decode_lane(batch)
        d.token_ids[:batch].copy_(token_ids)
        d.input_hidden[:batch].copy_(hidden_states)
        d.metadata.positions[:batch].copy_(metadata.positions)
        d.metadata.slot_mapping[:batch].copy_(metadata.slot_mapping)
        d.metadata.cache_lengths[:batch].copy_(metadata.cache_lengths)
        d.metadata.page_table[:batch, :src_pages].copy_(metadata.page_table)
        if src_pages < self.max_pages_per_seq:
            d.metadata.page_table[:batch, src_pages:].fill_(-1)
        if batch < d.rows:
            d.token_ids[batch:].zero_()
            d.input_hidden[batch:].zero_()
            d.metadata.positions[batch:].fill_(-1)
            d.metadata.slot_mapping[batch:].fill_(-1)
            d.metadata.cache_lengths[batch:].zero_()
            d.metadata.page_table[batch:].fill_(-1)

        d.run_full(compute_logits=compute_logits)

        if out_hidden is not None:
            out_hidden.copy_(d.output_hidden[:batch])
            hidden_res = out_hidden
        else:
            hidden_res = d.output_hidden[:batch]

        if not compute_logits or d.logits is None:
            return hidden_res, None, None

        assert d.draft_tokens_step is not None
        logits_full = self._sample_decode_tokens(d, d.draft_tokens_step)
        if out_logits is not None:
            out_logits.copy_(logits_full[:batch])
            logits_res = out_logits
        else:
            logits_res = logits_full[:batch]

        if out_tokens is not None:
            out_tokens.copy_(d.draft_tokens_step[:batch])
            tokens_res = out_tokens
        else:
            tokens_res = d.draft_tokens_step[:batch]

        return hidden_res, logits_res, tokens_res

    @torch.no_grad()
    def rollout(
        self,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        page_table: torch.Tensor,
        depth: int | None = None,
        out_draft_tokens: torch.Tensor | None = None,
        out_hidden: torch.Tensor | None = None,
        out_logits: torch.Tensor | None = None,
    ) -> MTPRolloutOutputs:
        """Run ``depth`` (default 3) chained autoregressive MTP steps completely on GPU."""
        steps = self.default_depth if depth is None else int(depth)
        if steps <= 0:
            raise ValueError(f"rollout depth must be positive, got {steps}")
        if self._decode.logits is None or self._decode.draft_tokens_step is None:
            raise ValueError("rollout requires lm_head weights to propose draft tokens")
        if token_ids.ndim != 1 or hidden_states.ndim != 2 or positions.ndim != 1 or page_table.ndim != 2:
            raise ValueError(
                "rollout expects token_ids [B], hidden_states [B, dim], positions [B], page_table [B, P]"
            )
        batch = int(token_ids.shape[0])
        src_pages = int(page_table.shape[1])
        if not 0 < batch <= self._decode_capacities[-1]:
            raise ValueError(f"rollout batch {batch} exceeds max prepared capacity {self._decode_capacities[-1]}")
        if (
            tuple(hidden_states.shape) != (batch, self.config.dim)
            or tuple(positions.shape) != (batch,)
            or int(page_table.shape[0]) != batch
            or src_pages > self.max_pages_per_seq
        ):
            raise ValueError("rollout input tensor shapes do not match")

        if out_draft_tokens is None:
            if steps > self.default_depth:
                raise ValueError(
                    f"rollout depth {steps} exceeds preallocated default_depth {self.default_depth}; "
                    "pass caller-owned out_draft_tokens and out_hidden"
                )
            draft_dst = self._rollout_draft_tokens[:batch, :steps]
        else:
            if tuple(out_draft_tokens.shape) != (batch, steps) or out_draft_tokens.dtype != torch.int64:
                raise ValueError(f"out_draft_tokens must be int64 {(batch, steps)}")
            draft_dst = out_draft_tokens

        if out_hidden is None:
            if steps > self.default_depth:
                raise ValueError(
                    f"rollout depth {steps} exceeds preallocated default_depth {self.default_depth}; "
                    "pass caller-owned out_draft_tokens and out_hidden"
                )
            hidden_dst = self._rollout_hidden[:batch, :steps]
        else:
            if tuple(out_hidden.shape) != (batch, steps, self.config.dim) or out_hidden.dtype != torch.bfloat16:
                raise ValueError(f"out_hidden must be BF16 {(batch, steps, self.config.dim)}")
            hidden_dst = out_hidden

        d = self.decode_lane(batch)
        init_prog, init_opts = self._get_init_rollout_prog(d, batch, src_pages)
        launch_triton(
            _init_rollout_state_kernel,
            init_prog,
            (
                token_ids,
                hidden_states,
                positions,
                page_table,
                d.token_ids,
                d.input_hidden,
                d.metadata.positions,
                d.metadata.slot_mapping,
                d.metadata.cache_lengths,
                d.metadata.page_table,
                hidden_states.stride(0),
                page_table.stride(0),
                d.metadata.page_table.stride(0),
            ),
            (d.rows, 1, 1),
            **init_opts,
        )

        adv_true_prog, adv_true_opts = self._get_advance_rollout_prog(d, batch, True)
        adv_false_prog, adv_false_opts = self._get_advance_rollout_prog(d, batch, False)

        for step_idx in range(steps):
            d.run_full(compute_logits=True)
            assert d.draft_tokens_step is not None
            logits_full = self._sample_decode_tokens(d, d.draft_tokens_step)
            if out_logits is not None:
                out_logits[:, step_idx, :].copy_(logits_full[:batch])

            advance = step_idx + 1 < steps
            prog, opts = (adv_true_prog, adv_true_opts) if advance else (adv_false_prog, adv_false_opts)
            launch_triton(
                _advance_rollout_step_kernel,
                prog,
                (
                    d.draft_tokens_step,
                    d.output_hidden,
                    d.token_ids,
                    d.input_hidden,
                    d.metadata.positions,
                    d.metadata.slot_mapping,
                    d.metadata.cache_lengths,
                    d.metadata.page_table,
                    draft_dst,
                    hidden_dst,
                    draft_dst.stride(0),
                    hidden_dst.stride(0),
                    hidden_dst.stride(1),
                    d.metadata.page_table.stride(0),
                    step_idx,
                ),
                (d.rows, 1, 1),
                **opts,
            )

        return MTPRolloutOutputs(
            draft_tokens=draft_dst,
            hidden_states=hidden_dst,
            logits=out_logits,
        )


__all__ = [
    "MTP_DEFAULT_DEPTH",
    "MTP_DSA_AMAX_FLOOR",
    "MTP_INDEX_HEAD_DIM",
    "MTP_INDEX_PAGE_BYTES",
    "MTP_INDEX_ROW_BYTES",
    "MTP_PAGE_SIZE",
    "MTPMetadata",
    "MTPPool",
    "MTPRolloutOutputs",
    "PreparedMistral5MTP",
]
