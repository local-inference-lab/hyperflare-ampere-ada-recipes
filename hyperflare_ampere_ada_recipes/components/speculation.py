# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU (TP1) captured speculative chain verification and request-state commit.

Model verification produces one row for the pending input and each draft token.
Commit emits a clipped prefix and consumes the equally long prefix of those
inputs. Model checkpoints and MTP history are selected by the caller using the
returned counts; these operations never reconstruct model state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import VECTOR_TOKENS_FIELD, validate_completion_buffers
from ignition.components.flashinfer_sampling import (
    filter_probabilities_out,
    probability_filter_workspace_size,
    verify_chain,
)
from ignition.components.grammar_delivery import PreparedGrammarWait, record_grammar_commit
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
    DeviceRequestState,
)
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

INVALID_SPECULATION = 6
TARGET_RNG_DOMAIN = 0x4D54505F56455249
DRAFT_RNG_DOMAIN = 0x4D54505F44524146
# Vocabulary-wide checks reduce each row in slices first so compiled forwards
# spread them across programs instead of one serial program per row.
VOCABULARY_SLICES = 128
_SCORE_BLOCK = 4096
_NORM_BLOCK = 4096
_MASK_BLOCK = 4096
_LOGPROB_GATHER_BLOCK = 1024


def resolve_grammar_delivery(requests, grammar_delivery=None, *, enabled: bool = True):
    """Resolve tri-state grammar delivery binding (``False`` opts out, ``None`` inherits ``requests``)."""
    if not enabled or grammar_delivery is False:
        return None
    if grammar_delivery is None:
        return getattr(requests, "grammar_delivery", None)
    return grammar_delivery


# ---------------------------------------------------------------------------
# Parallel min-p normalization (inlined for standalone single-GPU execution)
# ---------------------------------------------------------------------------


@triton.jit
def _norm_maxima(
    Probabilities,
    Params,
    Maxima,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    PARAM_STRIDE: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    minimum = tl.load(Params + (row // WIDTH) * PARAM_STRIDE + 2)
    maximum = tl.full((), 0.0, tl.float32)
    if minimum != 0.0:
        value = tl.load(Probabilities + row * V + token, token < V, other=-float("inf"))
        maximum = tl.max(value, 0)
    tl.store(Maxima + row * BLOCKS + block, maximum)


@triton.jit
def _norm_filter(
    Probabilities,
    Params,
    Maxima,
    Masses,
    Output,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    PARAM_STRIDE: tl.constexpr,
    BLOCKS: tl.constexpr,
    REDUCE: tl.constexpr,
    BLOCK: tl.constexpr,
    IN_PLACE: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    part = tl.arange(0, REDUCE)
    minimum = tl.load(Params + (row // WIDTH) * PARAM_STRIDE + 2)
    token = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Probabilities + row * V + token, token < V, other=0.0)
    if minimum == 0.0:
        filtered = tl.where(value > 0, value, 0.0)
        mass = tl.sum(filtered, 0)
        if IN_PLACE:
            tl.store(Output + row * V + token, filtered, (token < V) & ~(value > 0))
        else:
            tl.store(Output + row * V + token, filtered, token < V)
    else:
        largest = tl.max(
            tl.load(Maxima + row * BLOCKS + part, part < BLOCKS, other=-float("inf")), 0
        )
        filtered = tl.where((value > 0) & (value >= largest * minimum), value, 0.0)
        tl.store(Output + row * V + token, filtered, token < V)
        mass = tl.sum(filtered, 0)
    tl.store(Masses + row * BLOCKS + block, mass)


@triton.jit
def _norm_totals(Masses, Totals, Valid, BLOCKS: tl.constexpr, REDUCE: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, REDUCE)
    mass = tl.sum(tl.load(Masses + row * BLOCKS + part, part < BLOCKS, other=0.0), 0)
    valid = (tl.load(Valid + row) != 0) & (mass > 0) & (mass == mass) & (mass < float("inf"))
    tl.store(Valid + row, valid)
    tl.store(Totals + row, tl.maximum(mass, 1.1754943508222875e-38))


@triton.jit
def _norm_apply(Output, Valid, Totals, V: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    valid = tl.load(Valid + row) != 0
    value = tl.load(Output + row * V + token, token < V, other=0.0)
    value = tl.math.div_rn(value, tl.load(Totals + row))
    value = tl.where(valid, value, (token == 0).to(tl.float32))
    tl.store(Output + row * V + token, value, token < V)


class PreparedProbabilityNormalization:
    """Apply min-p filtering and probability renormalization across vocabulary blocks."""

    def __init__(self, output: torch.Tensor, valid: torch.Tensor) -> None:
        batch, self.width, self.vocabulary = output.shape
        self.rows = batch * self.width
        self.blocks = triton.cdiv(self.vocabulary, _NORM_BLOCK)
        self.output, self.valid = output, valid
        self.maxima = torch.empty((self.rows, self.blocks), device=output.device, dtype=torch.float32)
        self.masses = torch.empty_like(self.maxima)
        self.totals = torch.empty((self.rows,), device=output.device, dtype=torch.float32)

    def functional(self) -> PreparedProbabilityNormalization:
        self.output = self.valid = None
        self.maxima = self.masses = self.totals = None
        return self

    def __call__(self, probabilities: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return self.run(probabilities, params, self.output, self.valid)

    def run(
        self,
        probabilities: torch.Tensor,
        params: torch.Tensor,
        output: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        batch_cur, width_cur, _ = probabilities.shape
        rows_cur = batch_cur * width_cur
        maxima, masses, totals = self.maxima, self.masses, self.totals
        if maxima is None or rows_cur != self.rows:
            maxima = torch.empty((rows_cur, self.blocks), dtype=torch.float32, device=probabilities.device)
            masses = torch.empty_like(maxima)
            totals = torch.empty((rows_cur,), dtype=torch.float32, device=probabilities.device)
        grid = (rows_cur, self.blocks)
        reduce = triton.next_power_of_2(self.blocks)
        torch.library.wrap_triton(_norm_maxima)[grid](
            probabilities, params, maxima, self.vocabulary, width_cur,
            params.stride(0), self.blocks, _NORM_BLOCK,
        )
        torch.library.wrap_triton(_norm_filter)[grid](
            probabilities, params, maxima, masses, output,
            self.vocabulary, width_cur, params.stride(0), self.blocks, reduce, _NORM_BLOCK,
            probabilities is output,
            enable_fp_fusion=False,
        )
        torch.library.wrap_triton(_norm_totals)[(rows_cur,)](
            masses, totals, valid, self.blocks, reduce,
        )
        torch.library.wrap_triton(_norm_apply)[grid](
            output, valid, totals, self.vocabulary, _NORM_BLOCK,
        )
        return output


# ---------------------------------------------------------------------------
# Masked probability copying (inlined for standalone single-GPU execution)
# ---------------------------------------------------------------------------


@triton.jit
def _mask_probabilities(
    Source,
    Destination,
    Valid,
    Limits,
    Dummy,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0)
    block = tl.program_id(1)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    if valid:
        value = tl.load(Source + offset, inside, other=0.0)
        tl.store(Destination + offset, value, inside)
    else:
        dummy = tl.load(Dummy + token, inside, other=0.0)
        tl.store(Destination + offset, dummy, inside)


@triton.jit
def _mask_invalid_probabilities(
    Probabilities,
    Valid,
    Limits,
    Dummy,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    if valid:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    dummy = tl.load(Dummy + token, inside, other=0.0)
    tl.store(Probabilities + offset, dummy, inside)


@triton.jit
def _mask_probabilities_inplace(
    Buffer,
    Valid,
    Limits,
    COLUMNS: tl.constexpr,
    VOCAB: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_col = tl.program_id(0)
    row = row_col // COLUMNS
    column = row_col % COLUMNS
    valid = tl.load(Valid + row).to(tl.int1)
    if LIMITED:
        limit = tl.load(Limits + row)
        valid = valid & (column < limit - LIMIT_OFFSET)
    if valid:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < VOCAB
    offset = row_col.to(tl.int64) * VOCAB + token
    tl.store(Buffer + offset, (token == 0).to(tl.float32), inside)


class PreparedProbabilityMask:
    """Copy admitted probability columns and replace invalid columns with a dummy distribution."""

    def __init__(self, source, destination, valid, limits, dummy, *, limit_offset, outputs):
        self.source, self.destination = source, destination
        self.valid, self.limits, self.dummy = valid, limits, dummy
        self.limit_offset = limit_offset
        self.kernel = None
        begin, end = source.data_ptr(), source.data_ptr() + source.numel() * source.element_size()
        overlaps = any(
            source.numel()
            and output.numel()
            and source.device == output.device
            and begin < output.data_ptr() + output.numel() * output.element_size()
            and output.data_ptr() < end
            for output in outputs
        )
        self.snapshot = torch.empty_like(source) if overlaps else None
        self.prepared = False

    def prepare(self) -> None:
        batch, columns, vocab = self.source.shape
        self.prepared = True
        if not columns:
            return
        self.kernel = prepare_triton(
            _mask_probabilities,
            (
                self.source if self.snapshot is None else self.snapshot,
                self.destination,
                self.valid,
                self.valid if self.limits is None else self.limits,
                self.dummy,
            ),
            (batch * columns, triton.cdiv(vocab, _MASK_BLOCK), 1),
            COLUMNS=columns,
            VOCAB=vocab,
            LIMITED=self.limits is not None,
            LIMIT_OFFSET=self.limit_offset,
            BLOCK=_MASK_BLOCK,
            num_warps=8,
        )

    def stage(self) -> None:
        if self.snapshot is not None:
            self.snapshot.copy_(self.source)

    def __call__(self) -> None:
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if self.kernel is not None:
            self.kernel()

    def run_disjoint(self, source, destination, valid, limits, dummy) -> None:
        if not self.prepared:
            raise RuntimeError("probability masking requires prepare() before capture")
        if self.kernel is not None:
            args = (source, destination, valid, valid if limits is None else limits, dummy)
            launch_triton(
                self.kernel.kernel, self.kernel.compiled, args, self.kernel.grid, **self.kernel.options
            )


# ---------------------------------------------------------------------------
# Speculative scoring, verification, and commit Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _target_scores_kernel(
    Logits,
    Histogram,
    Candidates,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    TokenLimits,
    SampleIndices,
    RowOffsets,
    RowMaskIndex,
    CompactMasks,
    Scores,
    BlockMax,
    hist_stride,
    mask_row_stride,
    mask_col_stride,
    candidate_stride,
    packed_rows,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    HAS_SAMPLE_INDICES: tl.constexpr,
    HAS_ASYNC_GRAMMAR: tl.constexpr,
    HAS_ROW_OFFSETS: tl.constexpr,
    MAX_PACKED_ROWS: tl.constexpr,
    ASYNC_MASK_WORDS: tl.constexpr,
    MAX_MASK_ROWS: tl.constexpr,
    COL_OFFSET: tl.constexpr,
    TOTAL_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    if HAS_TOKEN_LIMITS:
        if col + COL_OFFSET >= tl.load(TokenLimits + row):
            tl.store(BlockMax + pid0 * BLOCKS + block, float("nan"))
            return
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    if HAS_SAMPLE_INDICES:
        raw_row = tl.load(SampleIndices + pid0).to(tl.int64)
        if (raw_row < 0) | (raw_row >= packed_rows):
            tl.store(BlockMax + pid0 * BLOCKS + block, float("nan"))
            return
        logit_row = raw_row
    else:
        logit_row = pid0.to(tl.int64)
    score = tl.load(Logits + logit_row * V + token, mask=inside, other=0.0).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                cand = tl.load(Candidates + row * candidate_stride + idx)
                count += ((token == cand) & (cand >= 0) & (cand < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.0))
    if HAS_ASYNC_GRAMMAR:
        global_col = col + COL_OFFSET
        row_base = (
            tl.load(RowOffsets + row).to(tl.int64)
            if HAS_ROW_OFFSETS
            else row.to(tl.int64) * (TOTAL_WIDTH if TOTAL_WIDTH > 0 else WIDTH)
        )
        packed_row = row_base + global_col
        in_packed = (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
        mask_idx = tl.load(RowMaskIndex + packed_row, mask=in_packed, other=-1)
        if mask_idx >= 0:
            in_mask = inside & (mask_idx < MAX_MASK_ROWS)
            word = tl.load(
                CompactMasks + mask_idx.to(tl.int64) * ASYNC_MASK_WORDS + token // 32,
                mask=in_mask,
                other=0,
            ).to(tl.uint32)
            score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
        elif tl.load(GrammarEnabled + safe) != 0:
            if HAS_3D_GRAMMAR:
                word = tl.load(
                    GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                    mask=inside,
                    other=0,
                )
            else:
                word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
            score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    elif tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(
                GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + token // 32,
                mask=inside,
                other=0,
            )
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _target_scores_finish(
    BlockMax,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarEnabled,
    GrammarMaskCount,
    TokenLimits,
    Maximum,
    Valid,
    PackedTopK,
    PackedTopP,
    candidate_stride,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    GRAMMAR_ROWS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    COL_OFFSET: tl.constexpr = 0,
    TOTAL_WIDTH: tl.constexpr = 0,
):
    pid0 = tl.program_id(0)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    global_col = col + COL_OFFSET
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    if HAS_TOKEN_LIMITS:
        valid &= global_col < tl.load(TokenLimits + row)
    gram_en = tl.load(GrammarEnabled + safe) != 0
    eff_width = TOTAL_WIDTH if TOTAL_WIDTH > 0 else WIDTH
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        valid &= (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif eff_width > 1:
        valid &= (~gram_en) | (prefix == 0)
    tl.store(Maximum + pid0, maximum)
    tl.store(Valid + pid0, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + pid0, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + pid0, tl.load(Params + safe * 6 + 1))


@triton.jit
def _mask_invalid_scores(Scores, Valid, V: tl.constexpr, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    if tl.load(Valid + pid0) != 0:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.where(token == 0, 0.0, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, val, mask=inside)


@triton.jit(do_not_specialize=["packed_rows"])
def _requested_logit_row_gather(
    Logits,
    SampleIndices,
    Requested,
    Slots,
    Live,
    Gathered,
    packed_rows,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    slot = tl.load(Slots + row).to(tl.int64)
    live = tl.load(Live)
    safe_slot = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    requested = (slot >= 0) & (slot < CAPACITY) & (row < live) & (tl.load(Requested + safe_slot) != 0)
    if not requested:
        return
    source = tl.load(SampleIndices + pid0).to(tl.int64)
    source = tl.minimum(tl.maximum(source, 0), packed_rows - 1)
    ids = block * BLOCK + tl.arange(0, BLOCK)
    inside = ids < V
    values = tl.load(Logits + source * V + ids, mask=inside)
    tl.store(Gathered + pid0.to(tl.int64) * V + ids, values, mask=inside)


@triton.jit
def _validate_probabilities_blocks(
    Probs,
    Limits,
    BlockValid,
    BlockMass,
    COLUMNS: tl.constexpr,
    V: tl.constexpr,
    LIMITED: tl.constexpr,
    LIMIT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // COLUMNS
    col = pid0 % COLUMNS
    if LIMITED:
        limit = tl.load(Limits + row)
        if col >= limit - LIMIT_OFFSET:
            tl.store(BlockValid + pid0 * BLOCKS + block, 1)
            tl.store(
                BlockMass + pid0 * BLOCKS + block,
                tl.full((), 1.0, tl.float32) if block == 0 else tl.full((), 0.0, tl.float32),
            )
            return
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    val = tl.load(Probs + pid0.to(tl.int64) * V + token, mask=inside, other=0.0)
    finite_nonneg = (val == val) & (val < float("inf")) & (val >= 0.0)
    ok = tl.min(tl.where(inside, finite_nonneg.to(tl.int32), 1), 0)
    mass = tl.sum(tl.where(inside, val, 0.0), 0)
    tl.store(BlockValid + pid0 * BLOCKS + block, ok)
    tl.store(BlockMass + pid0 * BLOCKS + block, mass)


@triton.jit
def _validate_probabilities_finish(
    BlockValid,
    BlockMass,
    Valid,
    COLUMNS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK_COUNT)
    inside = part < BLOCKS
    row_ok = tl.load(Valid + row) != 0
    for col in tl.static_range(COLUMNS):
        base = (row * COLUMNS + col) * BLOCKS + part
        bvalid = tl.load(BlockValid + base, mask=inside, other=1)
        bmass = tl.load(BlockMass + base, mask=inside, other=0.0)
        entries_ok = tl.min(bvalid, 0) != 0
        mass = tl.sum(bmass, 0)
        mass_ok = (mass == mass) & (tl.abs(mass) < float("inf")) & (tl.abs(mass - 1.0) <= 1e-4)
        row_ok = row_ok & entries_ok & mass_ok
    tl.store(Valid + row, row_ok)


@triton.jit
def _fused_speculative_commit_kernel(
    RGeneration,
    RStatus,
    RError,
    RConsumed,
    RGenerated,
    RPending,
    RMaxNew,
    REosIds,
    REosCount,
    RRngCounter,
    RHistogram,
    History,
    RngGen,
    RngOff,
    TokenLimits,
    Records,
    Survival,
    Frame,
    Sequence,
    AccSurvival,
    Slots,
    Generations,
    LiveRows,
    Inputs,
    AccTokenIds,
    AccProposed,
    AccAccepted,
    AccOffered,
    AccValid,
    AccRngInc,
    OutEmittedIds,
    OutCommittedInputIds,
    OutEmittedCount,
    OutAcceptedCount,
    OutAcceptedDrafts,
    OutCommitColumn,
    OutConsumedBefore,
    OutGeneratedBefore,
    OutHistoryBefore,
    OutConsumedAfter,
    OutHistoryAfter,
    consumed_stride,
    counter_stride,
    hist_row_stride,
    BATCH: tl.constexpr,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKEN_CAPACITY: tl.constexpr,
    VERIFICATION_WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    EOS_WIDTH: tl.constexpr,
    DRAFT_CONTEXT_LAG: tl.constexpr,
    HAS_HISTORY: tl.constexpr,
    HAS_RNG: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    HAS_RECORDS: tl.constexpr,
    HAS_SURVIVAL: tl.constexpr,
    STAGE_POOL_STATE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
    FINISHED_STATE: tl.constexpr,
    ERROR_STATE: tl.constexpr,
    ERR_INVALID_DIST: tl.constexpr,
    ERR_DUP_SLOT: tl.constexpr,
    ERR_INVALID_SPEC: tl.constexpr,
):
    r = tl.arange(0, BLOCK_B).to(tl.int64)
    w = tl.arange(0, BLOCK_W).to(tl.int64)
    rm = r < BATCH
    wm = w < WIDTH
    rwm = rm[:, None] & wm[None, :]
    live_cnt = tl.load(LiveRows).to(tl.int64)
    slot = tl.load(Slots + r, mask=rm, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    gen_req = tl.load(Generations + r, mask=rm, other=0)
    r_gen = tl.load(RGeneration + safe, mask=rm, other=0)
    selected = (
        rm
        & (r < live_cnt)
        & (live_cnt >= 0)
        & (live_cnt <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (r_gen == gen_req)
    )
    # Snapshot pre-commit request state for every row before any slot is mutated.
    consumed_before = tl.load(RConsumed + safe * consumed_stride, mask=rm, other=0)
    generated_before = tl.load(RGenerated + safe, mask=rm, other=0)
    tl.store(OutConsumedBefore + r, consumed_before, mask=rm)
    tl.store(OutGeneratedBefore + r, generated_before, mask=rm)
    zero_b = tl.zeros((BLOCK_B,), dtype=tl.int64)
    neg1_b = tl.full((BLOCK_B,), -1, dtype=tl.int64)
    if HAS_HISTORY:
        h0_before = tl.load(History + safe * hist_row_stride, mask=rm, other=0)
        h1_before = tl.load(History + safe * hist_row_stride + 1, mask=rm, other=0)
        tl.store(OutHistoryBefore + r * 2, h0_before, mask=rm)
        tl.store(OutHistoryBefore + r * 2 + 1, h1_before, mask=rm)
    else:
        tl.store(OutHistoryBefore + r * 2, zero_b, mask=rm)
        tl.store(OutHistoryBefore + r * 2 + 1, zero_b, mask=rm)

    matches = selected[:, None] & selected[None, :] & (slot[:, None] == slot[None, :])
    count = tl.sum(matches.to(tl.int32), axis=1)
    src_row = tl.max(tl.where(matches, r[None, :], 0), axis=1)
    leader = selected & (src_row == r)

    proposed = tl.load(AccProposed + src_row, mask=rm, other=0).to(tl.int64)
    accepted = tl.load(AccAccepted + src_row, mask=rm, other=0).to(tl.int64)
    offered = tl.load(AccOffered + src_row, mask=rm, other=0).to(tl.int64)
    dist_valid = tl.load(AccValid + src_row, mask=rm, other=0) != 0
    increment = tl.load(AccRngInc + src_row, mask=rm, other=0)
    status_before = tl.load(RStatus + safe, mask=rm, other=0)
    error_before = tl.load(RError + safe, mask=rm, other=0)
    pending_before = tl.load(RPending + safe, mask=rm, other=0)
    max_new = tl.load(RMaxNew + safe, mask=rm, other=0)
    counter_before = tl.load(RRngCounter + safe * counter_stride, mask=rm, other=0).to(tl.int64)
    if HAS_RNG:
        rng_off_before = tl.load(RngOff + safe, mask=rm, other=0)
        rng_gen_before = tl.load(RngGen + safe, mask=rm, other=0)

    ids = tl.load(AccTokenIds + src_row[:, None] * WIDTH + w[None, :], mask=rwm, other=0)
    inps = tl.load(Inputs + src_row[:, None] * WIDTH + w[None, :], mask=rwm, other=0)
    inp0 = tl.sum(tl.where(w[None, :] == 0, inps, 0), axis=1)

    remaining = tl.maximum(max_new - generated_before, 0)
    enabled = (count == 1) & (status_before == RUNNING_STATE) & (remaining > 0)
    in_prop = w[None, :] < proposed[:, None]
    tok_valid = ((ids >= 0) & (ids < VOCAB_SIZE)) | (~in_prop) | (~wm[None, :])
    inp_valid = ((inps >= 0) & (inps < VOCAB_SIZE)) | (~in_prop) | (~wm[None, :])
    tok_ok = tl.min(tok_valid.to(tl.int32), axis=1) != 0
    inp_ok = tl.min(inp_valid.to(tl.int32), axis=1) != 0
    inc_ok = (increment >= 0) if HAS_RNG else (increment == 0)
    framing_valid = (
        (offered >= 0)
        & (offered <= WIDTH - 1)
        & (pending_before >= 0)
        & (pending_before < VOCAB_SIZE)
        & (inp0 == pending_before)
        & tok_ok
        & inp_ok
        & inc_ok
    )
    if WIDTH > 1:
        next_in_bounds = w[None, :] < WIDTH - 1
        inps_next = tl.load(
            Inputs + src_row[:, None] * WIDTH + (w[None, :] + 1),
            mask=rm[:, None] & next_in_bounds,
            other=0,
        )
        chain_match = (ids == inps_next) | (~(w[None, :] < accepted[:, None])) | (~next_in_bounds)
        framing_valid = framing_valid & (tl.min(chain_match.to(tl.int32), axis=1) != 0)
    if HAS_TOKEN_LIMITS:
        limits = tl.load(TokenLimits + src_row, mask=rm, other=0).to(tl.int64)
        framing_valid = framing_valid & (limits >= 1) & (limits <= WIDTH)

    # Sentinel WIDTH + 1 distinguishes an EOS match at the final column from no EOS match.
    eos_match = tl.zeros((BLOCK_B, BLOCK_W), dtype=tl.int1)
    if EOS_WIDTH > 0:
        eos_cnt = tl.load(REosCount + safe, mask=rm, other=0)
        max_eos = tl.maximum(tl.minimum(tl.max(eos_cnt, axis=0), EOS_WIDTH), 0)
        for e in range(max_eos):
            ev = e < eos_cnt
            etok = tl.load(REosIds + safe * EOS_WIDTH + e, mask=rm & ev, other=0)
            eos_match = eos_match | (ev[:, None] & (ids == etok[:, None]))
    eos_pos = tl.min(tl.where(eos_match & in_prop & wm[None, :], w[None, :] + 1, WIDTH + 1), axis=1)

    shape_valid = (
        framing_valid
        & (proposed >= 1)
        & (proposed <= WIDTH)
        & (accepted == proposed - 1)
        & (offered >= accepted)
    )
    valid = dist_valid & shape_valid
    live = enabled & valid
    emitted = tl.minimum(tl.minimum(proposed, remaining), eos_pos)
    if HAS_TOKEN_LIMITS:
        emitted = tl.minimum(emitted, limits)
    emitted = tl.where(live, emitted, 0)
    emitted_drafts = tl.minimum(tl.maximum(accepted, 0), emitted)
    pend_idx = tl.minimum(tl.maximum(emitted - 1, 0), WIDTH - 1)
    pending = tl.sum(tl.where(w[None, :] == pend_idx[:, None], ids, 0), axis=1)
    consumed = consumed_before + emitted
    generated = generated_before + emitted
    terminal = (generated >= max_new) | (eos_pos <= emitted)
    failed = enabled & (~valid)
    duplicate = count > 1
    finished = (count == 1) & (status_before == RUNNING_STATE) & (terminal | (remaining == 0))
    status = tl.where(duplicate | failed, ERROR_STATE, tl.where(finished, FINISHED_STATE, status_before))
    zero_proposal = (proposed == 0) & (accepted == 0)
    spec_valid = tl.where(dist_valid, shape_valid, framing_valid & (shape_valid | zero_proposal))
    failed_error = tl.where(spec_valid, ERR_INVALID_DIST, ERR_INVALID_SPEC)
    error = tl.where(duplicate, ERR_DUP_SLOT, tl.where(failed, failed_error, error_before))
    pending_out = tl.where(emitted > 0, pending, pending_before)
    counter_new = counter_before + emitted
    if HAS_HISTORY:
        inp_m1 = tl.sum(tl.where(w[None, :] == pend_idx[:, None], inps, 0), axis=1)
        m2_idx = tl.minimum(tl.maximum(emitted - 2, 0), WIDTH - 1)
        inp_m2 = tl.sum(tl.where(w[None, :] == m2_idx[:, None], inps, 0), axis=1)
        h0_emitted = tl.where(emitted == 1, h1_before, inp_m2)
        h0_new = tl.where(emitted == 0, h0_before, h0_emitted)
        h1_new = tl.where(emitted == 0, h1_before, inp_m1)
    if HAS_RNG:
        rng_base = tl.where(rng_gen_before == r_gen, rng_off_before, 0)
        advance = (emitted > 0) & (increment > 0)
        rng_off_new = tl.where(advance, rng_base + increment, rng_off_before)
        rng_gen_new = tl.where(advance, r_gen, rng_gen_before)

    # Emit disjoint per-row outputs before the barrier so inputs and selection masks end their lifetimes early.
    in_emit = w[None, :] < emitted[:, None]
    take = selected[:, None] & in_emit
    emitted_i32 = tl.where(selected, emitted, 0).to(tl.int32)
    tl.store(OutEmittedIds + r[:, None] * WIDTH + w[None, :], tl.where(take, ids, -1), mask=rwm)
    tl.store(OutCommittedInputIds + r[:, None] * WIDTH + w[None, :], tl.where(take, inps, -1), mask=rwm)
    tl.store(OutEmittedCount + r, emitted_i32, mask=rm)
    tl.store(OutAcceptedCount + r, emitted_i32, mask=rm)
    tl.store(OutAcceptedDrafts + r, tl.where(selected, emitted_drafts, 0).to(tl.int32), mask=rm)
    tl.store(OutCommitColumn + r, tl.where(selected, emitted - 1, -1).to(tl.int32), mask=rm)

    # All warps must finish reading pre-commit request state before any leader updates a slot.
    tl.debug_barrier()

    if STAGE_POOL_STATE:
        tl.store(OutConsumedAfter + safe, consumed, mask=leader)
    else:
        tl.store(RConsumed + safe * consumed_stride, consumed, mask=leader)
    tl.store(RGenerated + safe, generated, mask=leader)
    tl.store(RPending + safe, pending_out, mask=leader)
    tl.store(RRngCounter + safe * counter_stride, counter_new.to(RRngCounter.dtype.element_ty), mask=leader)
    tl.store(RStatus + safe, status.to(tl.int32), mask=leader)
    tl.store(RError + safe, error.to(tl.int32), mask=leader)
    if HAS_HISTORY:
        if STAGE_POOL_STATE:
            tl.store(OutHistoryAfter + safe * 2, h0_new, mask=leader)
            tl.store(OutHistoryAfter + safe * 2 + 1, h1_new, mask=leader)
        else:
            tl.store(History + safe * hist_row_stride, h0_new, mask=leader)
            tl.store(History + safe * hist_row_stride + 1, h1_new, mask=leader)
    if HAS_RNG:
        tl.store(RngOff + safe, rng_off_new, mask=leader)
        tl.store(RngGen + safe, rng_gen_new, mask=leader)
    tok_clamped = tl.minimum(tl.maximum(ids, 0), VOCAB_SIZE - 1)
    tl.atomic_add(
        RHistogram + safe[:, None] * VOCAB_SIZE + tok_clamped,
        1,
        mask=leader[:, None] & in_emit & wm[None, :],
    )

    REC_FIELDS: tl.constexpr = 16 + TOKEN_CAPACITY
    SURV_COLS: tl.constexpr = TOKEN_CAPACITY - 1
    if HAS_RECORDS or HAS_SURVIVAL:
        frame = tl.load(Frame).to(tl.int64)
        rec_base = frame * CAPACITY * REC_FIELDS
        surv_base = frame * CAPACITY * SURV_COLS
    if HAS_RECORDS:
        rec_ptr = Records + rec_base + safe * REC_FIELDS
        ctx_lag = tl.maximum(consumed - DRAFT_CONTEXT_LAG, 0) if DRAFT_CONTEXT_LAG >= 0 else neg1_b
        tl.store(rec_ptr + 0, r_gen, mask=leader)
        tl.store(rec_ptr + 1, zero_b + tl.load(Sequence), mask=leader)
        tl.store(rec_ptr + 2, consumed, mask=leader)
        tl.store(rec_ptr + 3, generated, mask=leader)
        tl.store(rec_ptr + 4, tl.where(emitted > 0, pending, -1), mask=leader)
        tl.store(rec_ptr + 5, status.to(tl.int64), mask=leader)
        tl.store(rec_ptr + 6, error.to(tl.int64), mask=leader)
        tl.store(rec_ptr + 7, zero_b, mask=leader)
        tl.store(rec_ptr + 8, emitted, mask=leader)
        tl.store(rec_ptr + 9, tl.where(live, offered, 0), mask=leader)
        tl.store(rec_ptr + 10, emitted_drafts, mask=leader)
        tl.store(rec_ptr + 11, zero_b, mask=leader)
        tl.store(rec_ptr + 12, neg1_b, mask=leader)
        tl.store(rec_ptr + 13, ctx_lag, mask=leader)
        tl.store(rec_ptr + 14, zero_b, mask=leader)
        tl.store(rec_ptr + 15, zero_b + VERIFICATION_WIDTH, mask=leader)
        tl.store(
            Records + rec_base + safe[:, None] * REC_FIELDS + (16 + w[None, :]),
            tl.where(in_emit, ids, -1),
            mask=leader[:, None] & wm[None, :],
        )
        if TOKEN_CAPACITY > WIDTH:
            for c in range(WIDTH, TOKEN_CAPACITY):
                tl.store(rec_ptr + (16 + c), neg1_b, mask=leader)
    if HAS_SURVIVAL:
        logical = tl.minimum(offered, tl.maximum(remaining - 1, 0))
        if HAS_TOKEN_LIMITS:
            logical = tl.minimum(logical, tl.maximum(limits - 1, 0))
        extent = tl.minimum(logical, tl.where(emitted > emitted_drafts, logical, emitted_drafts))
        neg1_f = tl.full((), -1.0, dtype=tl.float32)
        if WIDTH > 1:
            swm = w[None, :] < WIDTH - 1
            obs = live[:, None] & (w[None, :] < extent[:, None]) & swm
            svals = tl.load(
                AccSurvival + src_row[:, None] * (WIDTH - 1) + w[None, :],
                mask=leader[:, None] & obs,
                other=-1.0,
            )
            tl.store(
                Survival + surv_base + safe[:, None] * SURV_COLS + w[None, :],
                tl.where(obs, svals, neg1_f),
                mask=leader[:, None] & swm,
            )
        if SURV_COLS > WIDTH - 1:
            neg1_fb = tl.full((BLOCK_B,), -1.0, dtype=tl.float32)
            for c in range(WIDTH - 1, SURV_COLS):
                tl.store(Survival + surv_base + safe * SURV_COLS + c, neg1_fb, mask=leader)
    if HAS_RECORDS or HAS_SURVIVAL or STAGE_POOL_STATE:
        s = tl.arange(0, BLOCK_C).to(tl.int64)
        slot_owned = tl.max((leader[None, :] & (safe[None, :] == s[:, None])).to(tl.int32), axis=1) != 0
        unowned = (s < CAPACITY) & (~slot_owned)
        if tl.max(unowned.to(tl.int32), axis=0) != 0:
            if STAGE_POOL_STATE:
                old_consumed = tl.load(RConsumed + s * consumed_stride, mask=unowned, other=0)
                tl.store(OutConsumedAfter + s, old_consumed, mask=unowned)
                if HAS_HISTORY:
                    old_h0 = tl.load(History + s * hist_row_stride, mask=unowned, other=0)
                    old_h1 = tl.load(History + s * hist_row_stride + 1, mask=unowned, other=0)
                    tl.store(OutHistoryAfter + s * 2, old_h0, mask=unowned)
                    tl.store(OutHistoryAfter + s * 2 + 1, old_h1, mask=unowned)
            if HAS_RECORDS:
                zero_c = tl.zeros((BLOCK_C,), dtype=tl.int64)
                neg1_c = tl.full((BLOCK_C,), -1, dtype=tl.int64)
                idle_ptr = Records + rec_base + s * REC_FIELDS
                for c in range(REC_FIELDS):
                    is_neg1 = (c == 4) | (c == 12) | (c >= 16)
                    if DRAFT_CONTEXT_LAG < 0:
                        is_neg1 = is_neg1 | (c == 13)
                    tl.store(idle_ptr + c, tl.where(is_neg1, neg1_c, zero_c), mask=unowned)
            if HAS_SURVIVAL:
                neg1_fc = tl.full((BLOCK_C,), -1.0, dtype=tl.float32)
                for c in range(SURV_COLS):
                    tl.store(Survival + surv_base + s * SURV_COLS + c, neg1_fc, mask=unowned)


def _sliced(values: torch.Tensor) -> torch.Tensor:
    slices = VOCABULARY_SLICES if values.shape[-1] % VOCABULARY_SLICES == 0 else 1
    return values.unflatten(-1, (slices, values.shape[-1] // slices))


def _compact_gather_operands_supported(logits, sample_indices, slots, requested) -> bool:
    """Return whether all operands satisfy unit-stride requirements of ``_requested_logit_row_gather``."""
    return (
        logits.is_contiguous()
        and sample_indices.is_contiguous()
        and slots.is_contiguous()
        and requested.is_contiguous()
    )


def _tensor(value, shape, dtype, device, name):
    if value.shape != torch.Size(shape) or value.dtype != dtype or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} requires contiguous {dtype} {tuple(shape)} on {device}")


def _geometry(batch, width):
    if type(batch) is not int or batch not in BATCH_CAPACITIES or type(width) is not int or not 1 <= width < 1 << 31:
        raise ValueError(
            "speculation requires a supported batch capacity in BATCH_CAPACITIES and positive Int32 verification width"
        )


def _metadata(state, slots, generations, live_rows, batch, device):
    if state.generation.device != device:
        raise ValueError("request state and speculative operands must share a device")
    _tensor(slots, (batch,), torch.int32, device, "slots")
    _tensor(generations, (batch,), torch.int64, device, "generations")
    _tensor(live_rows, (1,), torch.int32, device, "live_rows")


def _live(state, slots, generations, live_rows, rows):
    safe = slots.long().clamp(0, state.capacity - 1)
    selected = (rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= slots.numel())
    selected &= (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations)
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    return safe, selected & ~duplicates & (state.status[safe] == RUNNING)


def _idle_completion_record(fields, *, device, draft_context_lag):
    record = torch.zeros(fields, dtype=torch.int64, device=device)
    record[4:5].fill_(-1)
    record[12:13].fill_(-1)
    record[VECTOR_TOKENS_FIELD:].fill_(-1)
    if draft_context_lag is None:
        record[13:14].fill_(-1)
    return record


@dataclass
class SpeculativeAcceptance:
    """Per-row speculative verification results consumed by state commit."""

    token_ids: torch.Tensor
    proposed_count: torch.Tensor
    accepted_drafts: torch.Tensor
    offered_drafts: torch.Tensor
    valid: torch.Tensor
    rng_increment: torch.Tensor
    survival: torch.Tensor

    @classmethod
    def storage_layout(cls, batch, width):
        _geometry(batch, width)
        return dict(
            token_ids=((batch, width), torch.int64),
            proposed_count=((batch,), torch.int32),
            accepted_drafts=((batch,), torch.int32),
            offered_drafts=((batch,), torch.int32),
            valid=((batch,), torch.bool),
            rng_increment=((batch,), torch.int64),
            survival=((batch, width - 1), torch.float32),
        )

    @classmethod
    def allocate(cls, batch, width, device):
        return cls(
            **{
                name: torch.full(
                    shape, -1 if name in ("token_ids", "survival") else 0, dtype=dtype, device=device
                )
                for name, (shape, dtype) in cls.storage_layout(batch, width).items()
            }
        )

    @classmethod
    def allocate_empty(cls, batch, width, device):
        return cls(
            **{
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in cls.storage_layout(batch, width).items()
            }
        )

    def validate(self, batch, width, device):
        for name, (shape, dtype) in self.storage_layout(batch, width).items():
            _tensor(getattr(self, name), shape, dtype, device, name)


@dataclass
class SpeculativeRngState:
    """Physical-slot target-verification stream, independent of proposal draws."""

    generation: torch.Tensor
    target_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, capacity=4):
        return cls(
            torch.zeros(capacity, dtype=torch.int64, device=device),
            torch.zeros(capacity, dtype=torch.int64, device=device),
        )


class PreparedSpeculativeDistributions:
    """Conditional request filtering using FlashInfer top-k/top-p and min-p normalization.

    Row ``j`` includes candidate IDs before ``j + prefix_offset`` in its penalty
    counts. The committed histogram already contains the incoming pending token.
    Optional physical-slot grammar masks describe each conditional prefix.
    """

    _needs_vocab_ids = True

    @staticmethod
    def scratch_layout(batch, width, vocab, *, chunk_width=None):
        cw = width if chunk_width is None else min(width, int(chunk_width))
        if cw < 1:
            raise ValueError("distribution chunk_width must be a positive integer")
        return dict(
            scores=((batch, cw, vocab), torch.float32),
            probabilities=((batch, width, vocab), torch.float32),
            maximum=((batch, width), torch.float32),
            valid=((batch, width), torch.bool),
            packed_top_k=((batch * cw,), torch.int32),
            packed_top_p=((batch * cw,), torch.float32),
            top_p_workspace=((probability_filter_workspace_size(batch * cw, vocab),), torch.uint8),
        )

    def __init__(
        self,
        logits,
        requests,
        slots,
        generations,
        live_rows,
        candidate_prefix_ids,
        *,
        prefix_offset=0,
        grammar_masks=None,
        grammar_mask_count=None,
        token_limits=None,
        row_offsets=None,
        workspace=None,
        chunk_width=None,
        sample_indices=None,
        batch=None,
        width=None,
        grammar_delivery=None,
    ):
        device = logits.device
        if sample_indices is not None:
            if logits.ndim != 2 or logits.shape[0] < 1:
                raise ValueError("compact conditional logits require non-empty 2D [tokens,vocabulary]")
            if type(batch) is not int or type(width) is not int:
                raise ValueError("compact conditional logits require integer batch and width")
            vocab = logits.shape[1]
            _geometry(batch, width)
            if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
                raise ValueError("conditional logits require contiguous FP32/BF16 [tokens,vocabulary]")
            _tensor(sample_indices, (batch * width,), torch.int64, device, "sample_indices")
        else:
            batch, width, vocab = logits.shape
            _geometry(batch, width)
            if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
                raise ValueError("conditional logits require contiguous FP32/BF16 [B,W,vocabulary]")
        self.batch, self.width = batch, width
        self.sample_indices = sample_indices
        self._has_sample_indices = sample_indices is not None
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B,K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        self.logits, self.state, self.slots, self.generations, self.live_rows = (
            logits, requests, slots, generations, live_rows
        )
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(
                grammar_masks,
                (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32),
                torch.int32,
                device,
                "grammar_masks",
            )
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        grammar_delivery = resolve_grammar_delivery(requests, grammar_delivery)
        if grammar_delivery is not None and grammar_delivery.mask_words < (vocab + 31) // 32:
            raise ValueError("grammar_delivery.mask_words must cover verification vocabulary")
        if row_offsets is not None:
            _tensor(row_offsets, (batch,), torch.int32, device, "row_offsets")
        self.grammar_delivery = grammar_delivery
        self.row_offsets = row_offsets if grammar_delivery is not None else None
        self._has_row_offsets = self.row_offsets is not None
        self._grammar_wait = PreparedGrammarWait(grammar_delivery) if grammar_delivery is not None else None
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(width, device=device)
        self.vocab_ids = requests.vocab_ids if (self._needs_vocab_ids and device.type != "cuda") else None
        for tensor in (self.rows, self.columns):
            record_numeric_tensor(tensor)
        if self.vocab_ids is not None:
            record_numeric_tensor(self.vocab_ids)
        self.chunk_width = width if chunk_width is None else min(width, int(chunk_width))
        if self.chunk_width < 1:
            raise ValueError("distribution chunk_width must be a positive integer")
        self.layout = (
            self.scratch_layout(batch, width, vocab)
            if chunk_width is None
            else self.scratch_layout(batch, width, vocab, chunk_width=self.chunk_width)
        )
        for name, tensor in bind_scratch(self.layout, device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.normalization = PreparedProbabilityNormalization(
            self.probabilities[:, : self.chunk_width], self.valid[:, : self.chunk_width]
        )
        self._prepared = False

    def prepare_scores(self):
        """Prepare scores directly into bound scratch; scores are defined only where valid is True."""
        if self.chunk_width < self.width:
            raise ValueError("prepare_scores() is not supported when chunk_width < width; use run()")
        if self._grammar_wait is not None and self.logits.device.type == "cuda":
            self._grammar_wait(self.logits)
        return self._prepare_scores(
            {name: getattr(self, name) for name in self.layout}, self.logits, row_offsets=self.row_offsets
        )

    def _validate_runtime_inputs(
        self,
        logits,
        *,
        candidates,
        slots,
        generations,
        live_rows,
        token_limits,
        sample_indices,
        row_offsets=None,
        cur_width=None,
        col_offset=0,
    ):
        state = self.state
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("distribution token limits must match the prepared contract")
        if (sample_indices is not None) != self._has_sample_indices:
            raise ValueError("distribution sample indices must match the prepared contract")
        if (row_offsets is not None) != self._has_row_offsets:
            raise ValueError("distribution row_offsets must match the prepared contract")
        expected_device = state.histogram.device
        batch = self.batch
        width = self.width if cur_width is None else cur_width
        vocab = state.vocab_size
        eff_prefix_offset = self.prefix_offset + col_offset
        _metadata(state, slots, generations, live_rows, batch, expected_device)
        if (
            candidates is None
            or candidates.ndim != 2
            or candidates.shape[0] != batch
            or candidates.shape[1] < width - 1 + eff_prefix_offset
            or candidates.dtype != torch.int64
            or candidates.device != expected_device
            or (candidates.shape[1] > 1 and candidates.stride(1) != 1)
        ):
            raise ValueError(
                "candidate_prefix_ids requires unit-column-stride int64 [B,K] covering prefix on request device"
            )
        if sample_indices is not None:
            if (
                logits.ndim != 2
                or logits.shape[0] < 1
                or logits.shape[1] != vocab
                or logits.dtype not in (torch.float32, torch.bfloat16)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError(
                    "compact conditional logits require contiguous non-empty 2D [tokens,vocabulary] on request device"
                )
            _tensor(sample_indices, (batch * width,), torch.int64, expected_device, "sample_indices")
            packed_rows = logits.shape[0]
        else:
            if (
                logits.ndim != 3
                or logits.shape != (batch, width, vocab)
                or logits.dtype not in (torch.float32, torch.bfloat16)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError(
                    "conditional logits require contiguous 3D [batch,width,vocabulary] on request device"
                )
            packed_rows = batch * width
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, expected_device, "token_limits")
        if row_offsets is not None:
            _tensor(row_offsets, (batch,), torch.int32, expected_device, "row_offsets")
        return batch, width, vocab, packed_rows

    def _prepare_scores(
        self,
        scratch,
        logits,
        *,
        candidates=None,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
        sample_indices=None,
        col_offset=0,
        total_width=None,
        cur_width=None,
        _validated_packed_rows=None,
        row_offsets=None,
    ):
        state = self.state
        candidates = self.candidates if candidates is None else candidates
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        sample_indices = self.sample_indices if sample_indices is None else sample_indices
        row_offsets = self.row_offsets if row_offsets is None else row_offsets
        eff_prefix_offset = self.prefix_offset + col_offset
        if _validated_packed_rows is None:
            batch, width, vocab, packed_rows = self._validate_runtime_inputs(
                logits,
                candidates=candidates,
                slots=slots,
                generations=generations,
                live_rows=live_rows,
                token_limits=token_limits,
                sample_indices=sample_indices,
                row_offsets=row_offsets,
                cur_width=cur_width,
                col_offset=col_offset,
            )
        else:
            batch = self.batch
            width = self.width if cur_width is None else cur_width
            vocab = state.vocab_size
            packed_rows = _validated_packed_rows
        if logits.device.type == "cuda":
            eff_total_width = width if total_width is None else total_width
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            max_prefix = width - 1 + eff_prefix_offset
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            gd = self.grammar_delivery
            has_async = gd is not None
            has_offsets = has_async and row_offsets is not None
            row_offsets_arg = row_offsets if has_offsets else slots
            rmi_arg = gd.row_mask_index if has_async else slots
            compact_arg = gd.masks if has_async else state.grammar_mask
            max_packed_rows = gd.max_packed_rows if has_async else 1
            async_words = gd.masks.stride(0) if has_async else 1
            block_max = torch.empty((batch * width, blocks), dtype=torch.float32, device=logits.device)
            torch.library.wrap_triton(_target_scores_kernel)[(batch * width, blocks)](
                logits, state.histogram, candidates, slots, state.parameters,
                gmask, state.grammar_enabled,
                slots if token_limits is None else token_limits,
                slots if sample_indices is None else sample_indices,
                row_offsets_arg, rmi_arg, compact_arg,
                scratch["scores"], block_max,
                state.histogram.stride(0), g_row_stride, g_col_stride, candidates.stride(0), packed_rows,
                CAPACITY=state.capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=eff_prefix_offset, MAX_PREFIX=max_prefix,
                HAS_3D_GRAMMAR=has_3d, HAS_TOKEN_LIMITS=token_limits is not None,
                HAS_SAMPLE_INDICES=sample_indices is not None,
                HAS_ASYNC_GRAMMAR=has_async, HAS_ROW_OFFSETS=has_offsets,
                MAX_PACKED_ROWS=max_packed_rows, ASYNC_MASK_WORDS=async_words, MAX_MASK_ROWS=max_packed_rows,
                COL_OFFSET=col_offset, TOTAL_WIDTH=eff_total_width,
                BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
                enable_fp_fusion=False,
            )
            torch.library.wrap_triton(_target_scores_finish)[(batch * width,)](
                block_max, candidates, slots, generations, live_rows,
                state.generation, state.status, state.top_k, state.parameters,
                state.grammar_enabled, gcount,
                slots if token_limits is None else token_limits,
                scratch["maximum"], scratch["valid"],
                scratch["packed_top_k"], scratch["packed_top_p"],
                candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
                WIDTH=width, V=vocab, PREFIX_OFFSET=eff_prefix_offset,
                MAX_PREFIX=max_prefix, HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=g_rows,
                HAS_TOKEN_LIMITS=token_limits is not None,
                BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
                COL_OFFSET=col_offset, TOTAL_WIDTH=eff_total_width,
            )
            safe = slots.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        rows = self.rows if self.rows is not None else torch.arange(batch, device=logits.device)
        columns = torch.arange(col_offset, col_offset + width, device=logits.device)
        eff_total_width = width if total_width is None else total_width
        safe, live = _live(state, slots, generations, live_rows, rows)
        counts = state.histogram[safe, None, :]
        prefix = columns + self.prefix_offset
        prefix_valid = torch.ones_like(scratch["valid"])
        for index in range(width - 1 + eff_prefix_offset):
            ids = candidates[:, index]
            used = index < prefix
            valid = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid[:, None] | ~used[None, :]
            matches = self.vocab_ids[None, None, :] == ids[:, None, None]
            additions = matches & valid[:, None, None] & used[None, :, None]
            counts = counts + additions.to(torch.int32)
        params = state.parameters[safe]
        if sample_indices is not None:
            raw_rows = sample_indices.long().view(batch, width)
            row_ok = (raw_rows >= 0) & (raw_rows < packed_rows)
            safe_rows = raw_rows.clamp(0, packed_rows - 1)
            scores = torch.where(row_ok[:, :, None], logits[safe_rows].float(), torch.nan)
        else:
            scores = logits.float()
        penalty = params[:, None, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params[:, None, 4:5] - counts * params[:, None, 5:6]
        temperature = params[:, None, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.grammar_masks is None:
            words = state.grammar_mask[safe][:, None, self.vocab_ids // 32]
        else:
            words = self.grammar_masks[safe][:, prefix][:, :, self.vocab_ids // 32]
        allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe, None, None].bool()
        scratch["scores"].copy_(torch.where(allowed, scores, -torch.inf))
        scratch["maximum"].copy_(_sliced(scratch["scores"]).amax(-1).amax(-1))
        scratch["valid"].copy_(live[:, None] & prefix_valid & torch.isfinite(scratch["maximum"]))
        if token_limits is not None:
            scratch["valid"].logical_and_(columns[None, :] < token_limits[:, None])
        if self.grammar_masks is not None:
            count = self.grammar_mask_count[safe, None]
            scratch["valid"].logical_and_(
                ~state.grammar_enabled[safe, None].bool()
                | ((prefix[None, :] < count) & (count <= self.grammar_masks.shape[1]))
            )
        elif eff_total_width > 1:
            scratch["valid"].logical_and_(~state.grammar_enabled[safe, None].bool() | (prefix[None, :] == 0))
        scratch["packed_top_k"].copy_(
            torch.where(state.top_k[safe] > 0, state.top_k[safe], state.vocab_size)[:, None]
            .expand_as(scratch["valid"])
            .reshape(-1)
        )
        scratch["packed_top_p"].copy_(params[:, 1:2].expand_as(scratch["valid"]).reshape(-1))
        return safe, params

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("FlashInfer probability filtering requires CUDA")
        from flashinfer import sampling

        self._flashinfer = sampling
        self.library_scratch = (
            torch.zeros(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
            torch.empty(1024 * 1024, dtype=torch.uint8, device=self.logits.device),
        )
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.logits, row_offsets=self.row_offsets)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.normalization.output = None
        self.normalization.valid = None
        self.library_scratch = None
        self.logits = None

    def functional(self, *, session=None, dynamic_inputs=False):
        del session
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.normalization.functional()
        self.candidates = self.sample_indices = self.rows = self.columns = self.row_offsets = None
        return self

    def run(
        self,
        scratch,
        logits,
        *,
        candidates=None,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
        sample_indices=None,
        row_offsets=None,
    ):
        if not self._prepared:
            raise RuntimeError("probability filtering requires prepare() before capture")
        eff_candidates = self.candidates if candidates is None else candidates
        eff_slots = self.slots if slots is None else slots
        eff_generations = self.generations if generations is None else generations
        eff_live_rows = self.live_rows if live_rows is None else live_rows
        eff_limits = self.token_limits if token_limits is None else token_limits
        eff_indices = self.sample_indices if sample_indices is None else sample_indices
        eff_row_offsets = self.row_offsets if row_offsets is None else row_offsets
        batch, width, vocab, packed_rows = self._validate_runtime_inputs(
            logits,
            candidates=eff_candidates,
            slots=eff_slots,
            generations=eff_generations,
            live_rows=eff_live_rows,
            token_limits=eff_limits,
            sample_indices=eff_indices,
            row_offsets=eff_row_offsets,
        )
        if self._grammar_wait is not None:
            self._grammar_wait(logits)
        cw = scratch["scores"].shape[1]
        probabilities = scratch["probabilities"]
        valid_full = scratch["valid"]
        max_full = scratch["maximum"]
        library_scratch = self.library_scratch
        if library_scratch is None:
            library_scratch = (
                torch.zeros(1024 * 1024, dtype=torch.uint8, device=logits.device),
                torch.empty(1024 * 1024, dtype=torch.uint8, device=logits.device),
            )
        for c0 in range(0, width, cw):
            c1 = min(c0 + cw, width)
            cur_w = c1 - c0
            if cur_w == width:
                logits_c = logits
                idx_c = eff_indices
                scores_c = scratch["scores"]
                probs_c = probabilities
                valid_c = valid_full
                max_c = max_full
                top_k_c = scratch["packed_top_k"]
                top_p_c = scratch["packed_top_p"]
                copy_back = False
            elif batch == 1:
                logits_c = logits if eff_indices is not None else logits[:, c0:c1]
                idx_c = None if eff_indices is None else eff_indices[c0:c1]
                scores_c = scratch["scores"][:, :cur_w]
                probs_c = probabilities[:, c0:c1]
                valid_c = valid_full[:, c0:c1]
                max_c = max_full[:, c0:c1]
                top_k_c = scratch["packed_top_k"][:cur_w]
                top_p_c = scratch["packed_top_p"][:cur_w]
                copy_back = False
            else:
                logits_c = logits if eff_indices is not None else logits[:, c0:c1].contiguous()
                idx_c = (
                    None
                    if eff_indices is None
                    else eff_indices.view(batch, width)[:, c0:c1].reshape(-1).contiguous()
                )
                scores_c = scratch["scores"] if cur_w == cw else scratch["scores"][:, :cur_w].contiguous()
                probs_c = torch.empty((batch, cur_w, vocab), dtype=torch.float32, device=logits.device)
                valid_c = torch.empty((batch, cur_w), dtype=torch.bool, device=logits.device)
                max_c = torch.empty((batch, cur_w), dtype=torch.float32, device=logits.device)
                top_k_c = scratch["packed_top_k"][: batch * cur_w]
                top_p_c = scratch["packed_top_p"][: batch * cur_w]
                copy_back = True
            chunk_scratch = dict(
                scores=scores_c,
                maximum=max_c,
                valid=valid_c,
                packed_top_k=top_k_c,
                packed_top_p=top_p_c,
            )
            chunk_packed_rows = packed_rows if idx_c is not None else batch * cur_w
            _, params = self._prepare_scores(
                chunk_scratch,
                logits_c,
                candidates=eff_candidates,
                slots=eff_slots,
                generations=eff_generations,
                live_rows=eff_live_rows,
                token_limits=eff_limits,
                sample_indices=idx_c,
                col_offset=c0,
                total_width=width,
                cur_width=cur_w,
                _validated_packed_rows=chunk_packed_rows,
                row_offsets=eff_row_offsets,
            )
            if logits.device.type == "cuda":
                torch.library.wrap_triton(_mask_invalid_scores)[(batch * cur_w, triton.cdiv(vocab, _SCORE_BLOCK))](
                    scores_c, valid_c, V=vocab, BLOCK=_SCORE_BLOCK
                )
            else:
                dummy = torch.where(self.vocab_ids == 0, 0.0, -torch.inf)
                scores_c.copy_(torch.where(valid_c[:, :, None], scores_c, dummy))
            flat = scores_c.view(-1, vocab)
            filter_probabilities_out(
                flat, top_k_c, top_p_c, *library_scratch, probs_c.view_as(flat), scratch["top_p_workspace"]
            )
            self.normalization.run(probs_c, params, probs_c, valid_c)
            if copy_back:
                probabilities[:, c0:c1].copy_(probs_c)
                valid_full[:, c0:c1].copy_(valid_c)
                max_full[:, c0:c1].copy_(max_c)
        return probabilities


class PreparedStochasticVerification:
    """Single-GPU fixed-width FlashInfer chain verification with device-owned RNG offsets.

    ``K + 2`` bounds scalar Philox draws, including the independent-acceptance
    metric. Reservations are rounded to four draws. The bound interface retains
    its acceptance buffers; functional execution returns invocation-local
    results.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab, *, consume_inputs=False, inplace_mask=False):
        layout = dict(
            safe_ids=((batch, width - 1), torch.int32),
            seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64),
            independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32),
        )
        if not (consume_inputs or inplace_mask):
            layout = dict(
                safe_draft_probs=((batch, width - 1, vocab), torch.float32),
                safe_target_probs=((batch, width, vocab), torch.float32),
                **layout,
            )
        return layout

    def __init__(
        self,
        draft_probs,
        draft_token_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        *,
        rng,
        draft_valid=None,
        target_valid=None,
        output=None,
        token_limits=None,
        workspace=None,
        dummy=None,
        consume_inputs=False,
        inplace_mask=False,
    ):
        batch, width, vocab = target_probs.shape
        _geometry(batch, width)
        device = target_probs.device
        for value, shape, dtype, name in (
            (draft_probs, (batch, width - 1, vocab), torch.float32, "draft_probs"),
            (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
            (target_probs, (batch, width, vocab), torch.float32, "target_probs"),
        ):
            _tensor(value, shape, dtype, device, name)
        _metadata(requests, slots, generations, live_rows, batch, device)
        if vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.draft_probs, self.drafts, self.target_probs = draft_probs, draft_token_ids, target_probs
        self.state, self.slots, self.generations, self.live_rows, self.rng = (
            requests, slots, generations, live_rows, rng
        )
        self.draft_valid = (
            torch.ones((batch, width - 1), dtype=torch.bool, device=device)
            if draft_valid is None
            else draft_valid
        )
        self.target_valid = (
            torch.ones((batch, width), dtype=torch.bool, device=device)
            if target_valid is None
            else target_valid
        )
        _tensor(self.draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(self.target_valid, (batch, width), torch.bool, device, "target_valid")
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.inplace_mask = bool(consume_inputs or inplace_mask)
        self.dummy = (
            None
            if self.inplace_mask and dummy is None
            else ((torch.arange(vocab, device=device) == 0).float() if dummy is None else dummy)
        )
        if self.dummy is not None:
            _tensor(self.dummy, (vocab,), torch.float32, device, "dummy probability distribution")
        self.layout = (
            self.scratch_layout(batch, width, vocab)
            if not self.inplace_mask
            else self.scratch_layout(batch, width, vocab, inplace_mask=True)
        )
        for name, tensor in bind_scratch(self.layout, device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._prepared = False
        if self.inplace_mask:
            self.probability_masks = ()
        else:
            outputs = (self.safe_draft_probs, self.safe_target_probs)
            self.probability_masks = (
                PreparedProbabilityMask(
                    self.draft_probs,
                    self.safe_draft_probs,
                    self.output.valid,
                    token_limits,
                    self.dummy,
                    limit_offset=1,
                    outputs=outputs,
                ),
                PreparedProbabilityMask(
                    self.target_probs,
                    self.safe_target_probs,
                    self.output.valid,
                    token_limits,
                    self.dummy,
                    limit_offset=0,
                    outputs=outputs,
                ),
            )

    def prepare(self):
        if self.target_probs.device.type != "cuda":
            raise ValueError("FlashInfer chain verification requires CUDA")
        from flashinfer import sampling

        self._flashinfer = sampling
        for mask in self.probability_masks:
            mask.prepare()
        self._prepared = True
        self()

    def __call__(self):
        scratch = {name: getattr(self, name) for name in self.layout}
        return self.run(scratch, self.draft_probs, self.target_probs, self.target_valid)

    def release_scratch(self):
        for name in self.layout:
            setattr(self, name, None)
        self.draft_probs = None
        self.target_probs = None
        self.target_valid = None
        for mask in self.probability_masks:
            mask.source = None
            mask.destination = None
            mask.snapshot = None
            if mask.kernel is not None:
                mask.kernel.args = ()

    def functional(self, *, session=None, dynamic_inputs=False):
        del session
        self.release_scratch()
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = self.token_limits = None
        self.output = self.drafts = self.draft_valid = None
        self.rows = self.columns = self.dummy = None
        for mask in self.probability_masks:
            mask.valid = mask.dummy = None
            if dynamic_inputs:
                mask.limits = None
        self._functional = True
        return self

    def run(
        self,
        scratch,
        draft_probs,
        target_probs,
        target_valid,
        *,
        drafts=None,
        draft_valid=None,
        disjoint=False,
        consume_inputs=False,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
    ):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        functional = getattr(self, "_functional", False)
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        if (token_limits is not None) != self._has_token_limits:
            raise ValueError("verification token limits must match the prepared mask contract")
        out = (
            SpeculativeAcceptance.allocate(target_probs.shape[0], target_probs.shape[1], target_probs.device)
            if functional
            else self.output
        )
        drafts = self.drafts if drafts is None else drafts
        draft_valid = self.draft_valid if draft_valid is None else draft_valid
        rows = torch.arange(target_probs.shape[0], device=target_probs.device) if functional else self.rows
        columns = torch.arange(target_probs.shape[1], device=target_probs.device) if functional else self.columns
        dummy = (
            (torch.arange(target_probs.shape[-1], device=target_probs.device) == 0).float()
            if functional
            else self.dummy
        )
        draft_source, target_source = draft_probs, target_probs
        safe, live = _live(self.state, slots, generations, live_rows, rows)
        if token_limits is None:
            valid = live & draft_valid.all(-1) & target_valid.all(-1)
            valid &= ((drafts >= 0) & (drafts < self.state.vocab_size)).all(-1)
            ids = drafts
        else:
            target_used = columns[None, :] < token_limits[:, None]
            draft_used = columns[None, :-1] < token_limits[:, None] - 1
            valid = live & (draft_valid | ~draft_used).all(-1) & (target_valid | ~target_used).all(-1)
            valid &= (((drafts >= 0) & (drafts < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (token_limits >= 1) & (token_limits <= target_probs.shape[1])
            ids = torch.where(draft_used, drafts, 0)
        if draft_source.device.type == "cuda":
            batch, width, vocab = target_source.shape
            blocks = triton.cdiv(vocab, _SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            valid = valid.clone()
            limits_arg = valid if token_limits is None else token_limits
            limited = token_limits is not None
            for probabilities, cols, limit_offset in (
                (draft_source, width - 1, 1),
                (target_source, width, 0),
            ):
                if cols > 0:
                    block_valid = torch.empty((batch * cols, blocks), dtype=torch.int32, device=probabilities.device)
                    block_mass = torch.empty((batch * cols, blocks), dtype=torch.float32, device=probabilities.device)
                    torch.library.wrap_triton(_validate_probabilities_blocks)[(batch * cols, blocks)](
                        probabilities,
                        limits_arg,
                        block_valid,
                        block_mass,
                        COLUMNS=cols,
                        V=vocab,
                        LIMITED=limited,
                        LIMIT_OFFSET=limit_offset,
                        BLOCK=_SCORE_BLOCK,
                        BLOCKS=blocks,
                        enable_fp_fusion=False,
                    )
                    torch.library.wrap_triton(_validate_probabilities_finish)[(batch,)](
                        block_valid,
                        block_mass,
                        valid,
                        COLUMNS=cols,
                        BLOCKS=blocks,
                        BLOCK_COUNT=block_count,
                        enable_fp_fusion=False,
                    )
        else:
            if token_limits is not None:
                draft_probs = torch.where(draft_used[:, :, None], draft_probs, dummy)
                target_probs = torch.where(target_used[:, :, None], target_probs, dummy)
            for probabilities in (draft_probs, target_probs):
                slices = _sliced(probabilities)
                entries = (torch.isfinite(slices) & (slices >= 0)).all(-1).all(-1)
                mass = slices.sum(-1).sum(-1)
                valid &= (entries & torch.isfinite(mass) & ((mass - 1).abs() <= 1e-4)).all(-1)
        out.valid.copy_(valid)
        in_place = (
            self.inplace_mask or (consume_inputs and (disjoint or functional))
        ) and draft_source.device.type == "cuda"
        if in_place:
            batch, width, vocab = target_source.shape
            mask_blocks = triton.cdiv(vocab, _MASK_BLOCK)
            limits_arg = out.valid if token_limits is None else token_limits
            limited = token_limits is not None
            if dummy is None:
                if width > 1:
                    torch.library.wrap_triton(_mask_probabilities_inplace)[(batch * (width - 1), mask_blocks)](
                        draft_source,
                        out.valid,
                        limits_arg,
                        COLUMNS=width - 1,
                        VOCAB=vocab,
                        LIMITED=limited,
                        LIMIT_OFFSET=1,
                        BLOCK=_MASK_BLOCK,
                    )
                torch.library.wrap_triton(_mask_probabilities_inplace)[(batch * width, mask_blocks)](
                    target_source,
                    out.valid,
                    limits_arg,
                    COLUMNS=width,
                    VOCAB=vocab,
                    LIMITED=limited,
                    LIMIT_OFFSET=0,
                    BLOCK=_MASK_BLOCK,
                )
            else:
                if width > 1:
                    torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * (width - 1), mask_blocks)](
                        draft_source,
                        out.valid,
                        limits_arg,
                        dummy,
                        COLUMNS=width - 1,
                        VOCAB=vocab,
                        LIMITED=limited,
                        LIMIT_OFFSET=1,
                        BLOCK=_MASK_BLOCK,
                    )
                torch.library.wrap_triton(_mask_invalid_probabilities)[(batch * width, mask_blocks)](
                    target_source,
                    out.valid,
                    limits_arg,
                    dummy,
                    COLUMNS=width,
                    VOCAB=vocab,
                    LIMITED=limited,
                    LIMIT_OFFSET=0,
                    BLOCK=_MASK_BLOCK,
                )
            safe_draft_probs, safe_target_probs = draft_source, target_source
        elif disjoint or functional:
            self.probability_masks[0].run_disjoint(
                draft_source, scratch["safe_draft_probs"], out.valid, token_limits, dummy
            )
            self.probability_masks[1].run_disjoint(
                target_source, scratch["safe_target_probs"], out.valid, token_limits, dummy
            )
            safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
        else:
            if token_limits is not None:
                for mask in self.probability_masks:
                    mask.stage()
            for mask in self.probability_masks:
                if token_limits is None:
                    mask.stage()
                mask()
            safe_draft_probs, safe_target_probs = scratch["safe_draft_probs"], scratch["safe_target_probs"]
        scratch["safe_ids"].copy_(torch.where(valid[:, None], ids, 0))
        scratch["seed_bits"].copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        scratch["offset"].copy_(
            torch.where(self.rng.generation[safe] == generations, self.rng.target_offset[safe], 0)
        )
        scratch["independent_accepted"].zero_()
        scratch["emitted_drafts"].zero_()
        tokens, _, _ = verify_chain(
            safe_draft_probs,
            scratch["safe_ids"],
            safe_target_probs,
            scratch["independent_accepted"],
            scratch["emitted_drafts"],
            seed=scratch["seed_bits"],
            offset=scratch["offset"],
        )
        accepted = scratch["emitted_drafts"]
        if token_limits is None:
            out.offered_drafts.fill_(drafts.shape[1])
        else:
            # The fixed-width library may accept dummy columns beyond a short
            # tail. Only the real prefix belongs to the commit contract.
            out.offered_drafts.copy_((token_limits - 1).clamp(0, drafts.shape[1]))
            accepted = torch.minimum(accepted, out.offered_drafts)
        out.token_ids.copy_(tokens)
        out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
        out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
        out.rng_increment.copy_(torch.where(valid, self.draw_reservation, 0))
        out.token_ids.masked_fill_(~valid[:, None], -1)
        if drafts.shape[1]:
            indices = scratch["safe_ids"].long().unsqueeze(-1)
            draft = safe_draft_probs.gather(-1, indices).squeeze(-1)
            target = safe_target_probs[:, :-1].gather(-1, indices).squeeze(-1)
            ratio = torch.where(draft > 0, (target / draft).clamp(max=1.0), (target > 0).float())
            # Serial products preserve monotonicity despite FP32 rounding at unit ratios.
            prefixes = [ratio[:, 0]]
            for depth in range(1, drafts.shape[1]):
                prefixes.append(prefixes[-1] * ratio[:, depth])
            out.survival.fill_(-1.0)
            out.survival[:, : drafts.shape[1]].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.0))
        return out


@dataclass
class SpeculativeCommitOutput:
    """Invocation-local outputs returned by functional ``PreparedSpeculativeStateCommit``."""

    emitted_ids: torch.Tensor
    committed_input_ids: torch.Tensor
    emitted_count: torch.Tensor
    accepted_count: torch.Tensor
    accepted_drafts: torch.Tensor
    commit_column: torch.Tensor
    consumed_before: torch.Tensor
    generated_before: torch.Tensor
    history_before: torch.Tensor


class PreparedSpeculativeStateCommit:
    """Single-GPU commit of a verified chain prefix, optionally publishing completion vectors.

    A round emitting ``t`` tokens commits verification input ``t - 1``, leaving
    emitted token ``t - 1`` pending. Exact snapshot maintenance selects the
    committed state column after the request's model submissions have drained.
    """

    def __init__(
        self,
        requests: DeviceRequestState,
        acceptance: SpeculativeAcceptance,
        input_ids,
        slots,
        generations,
        live_rows,
        completion,
        frame_index,
        submission_sequence,
        *,
        logits=None,
        logprobs=None,
        rng=None,
        draft_context_lag=1,
        token_limits=None,
        buffers=None,
        verification_width=None,
        compact_logits=False,
        grammar_delivery=None,
    ):
        records = None if completion is None else completion.records
        batch, width = input_ids.shape
        tokens = width if completion is None else completion.token_capacity
        if width > tokens:
            raise ValueError("native speculative width exceeds completion token capacity")
        reported_width = width if verification_width is None else verification_width
        if type(reported_width) is not int or not width <= reported_width <= tokens:
            raise ValueError(
                "verification_width must be an integer between native speculative width and completion token capacity"
            )
        self.token_capacity = tokens
        self.verification_width = reported_width
        record_fields = VECTOR_TOKENS_FIELD + tokens
        _geometry(batch, width)
        device = input_ids.device
        if draft_context_lag is not None and (type(draft_context_lag) is not int or draft_context_lag < 0):
            raise ValueError("draft_context_lag must be a nonnegative token count or None")
        self.draft_context_lag = draft_context_lag
        self.history = getattr(requests, "ple_history", None)
        self._pool_backed_state = (
            not requests.consumed_tokens.is_contiguous()
            or requests.consumed_tokens.storage_offset() != 0
            or (
                requests.consumed_tokens.untyped_storage().nbytes()
                != requests.consumed_tokens.numel() * requests.consumed_tokens.element_size()
            )
            or self.history is not None
        )
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._batch = batch
        self._width = width
        self._compact_logits = bool(compact_logits and completion is not None and logprobs is None)
        if completion is None:
            if logits is not None or logprobs is not None:
                raise ValueError("private state commit does not publish logprobs")
        elif logprobs is None:
            if logits is None or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("target_logits requires BF16 or FP32 storage")
            if self._compact_logits:
                if (
                    logits.ndim != 2
                    or logits.shape[0] < 1
                    or logits.shape[1] != requests.vocab_size
                    or logits.device != device
                    or not logits.is_contiguous()
                ):
                    raise ValueError(
                        "compact target_logits requires contiguous non-empty 2D [tokens,vocabulary] on request device"
                    )
            else:
                _tensor(logits, (batch, width, requests.vocab_size), logits.dtype, device, "target_logits")
        elif logits is not None:
            raise ValueError("raw target logits and a prepared logprob reduction are mutually exclusive")
        elif not callable(logprobs) or not callable(getattr(logprobs, "prepare", None)):
            raise TypeError("the logprob reduction requires prepare() and captured execution")
        _tensor(input_ids, (batch, width), torch.int64, device, "input_ids")
        _metadata(requests, slots, generations, live_rows, batch, device)
        acceptance.validate(batch, width, device)
        if completion is not None:
            validate_completion_buffers(completion.buffers(), requests.capacity, tokens)
            _tensor(records, (2, requests.capacity, record_fields), torch.int64, device, "completion_records")
            _tensor(frame_index, (1,), torch.int32, device, "frame_index")
            _tensor(submission_sequence, (1,), torch.int64, device, "submission_sequence")
        if rng is not None:
            for name in ("generation", "target_offset"):
                _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.requested = None if completion is None else completion.requested
        logprob_logits = (
            torch.empty((batch, width, requests.vocab_size), dtype=logits.dtype, device=device)
            if self._compact_logits
            else logits
        )
        self.logprobs = (
            None
            if completion is None
            else (
                PreparedLogprobs(logprob_logits, completion, slots, generations, live_rows, frame_index)
                if logprobs is None
                else logprobs
            )
        )
        self.state, self.acceptance, self.inputs, self.slots = requests, acceptance, input_ids, slots
        self.generations, self.live, self.records, self.frame, self.sequence = (
            generations, live_rows, records, frame_index, submission_sequence
        )
        self.grammar_delivery = resolve_grammar_delivery(
            requests, grammar_delivery, enabled=completion is not None
        )
        self.rng = rng
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.eos_columns = torch.arange(requests.eos_token_ids.shape[1], device=device)
        self.history_columns = torch.arange(2, device=device)

        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        self.emitted_ids = zeros(input_ids.shape).fill_(-1)
        self.committed_input_ids = zeros(input_ids.shape).fill_(-1)
        self.emitted_count = zeros((batch,), torch.int32)
        self.accepted_count = zeros((batch,), torch.int32)
        self.accepted_drafts = zeros((batch,), torch.int32)
        self.commit_column = zeros((batch,), torch.int32).fill_(-1)
        self.consumed_before = zeros((batch,))
        self.generated_before = zeros((batch,))
        self.history_before = zeros((batch, 2))
        self.consumed_after = zeros((requests.capacity,))
        self.history_after = zeros((requests.capacity, 2))
        self.owners = zeros((requests.capacity + 1,))
        self._records = zeros((requests.capacity, record_fields))
        self.survival = None if completion is None else completion.speculative_survival
        self._survival = zeros((requests.capacity, tokens - 1), torch.float32) if self.survival is not None else None
        self.survival_columns = torch.arange(tokens - 1, device=device)
        self.idle_record = _idle_completion_record(
            record_fields, device=device, draft_context_lag=draft_context_lag
        )

    def prepare(self):
        if self.logprobs is not None:
            self.logprobs.prepare()
            if self._compact_logits:
                if self.slots.is_cuda and self.requested is not None:
                    # Eagerly compile and load _requested_logit_row_gather before CUDA graph capture.
                    device = self.slots.device
                    vocab = int(self.state.vocab_size)
                    dtype = self.logprobs.logits.dtype if self.logprobs.logits is not None else torch.bfloat16
                    dummy_logits = torch.zeros((1, vocab), dtype=dtype, device=device)
                    dummy_idx = torch.zeros((self._batch * self._width,), dtype=torch.int64, device=device)
                    self._gather_compact_logprobs(dummy_logits, self.slots, self.live, dummy_idx)
                    torch.cuda.synchronize(device)
                self.logprobs.release_logits()

    _output_names = (
        "emitted_ids",
        "committed_input_ids",
        "emitted_count",
        "accepted_count",
        "accepted_drafts",
        "commit_column",
        "consumed_before",
        "generated_before",
        "history_before",
    )
    _temporary_names = ("owners", "consumed_after", "history_after", "_records", "_survival")

    def functional(self, *, session=None, dynamic_inputs=False):
        if getattr(self, "_functional", False):
            return self

        def layout(names):
            return {
                name: (tuple(tensor.shape), tensor.stride(), tensor.dtype)
                for name in names
                if (tensor := getattr(self, name)) is not None
            }

        self._output_layout = layout(self._output_names)
        self._temporary_layout = layout(self._temporary_names)
        self._record_fields = self.idle_record.numel()
        for name in (
            *self._output_names,
            *self._temporary_names,
            "acceptance",
            "inputs",
            "rows",
            "columns",
            "eos_columns",
            "history_columns",
            "survival_columns",
            "idle_record",
        ):
            setattr(self, name, None)
        if dynamic_inputs:
            self.slots = self.generations = self.live = self.token_limits = None
        if self.logprobs is not None:
            self.logprobs.functional(session=session, dynamic_inputs=dynamic_inputs)
        self._functional = True
        return self

    def _publish_logprobs(self, logits, *, slots, generations, live_rows, sample_indices, raw_lse=None):
        extra = {"raw_lse": raw_lse} if raw_lse is not None else {}
        if self._compact_logits:
            gathered = self._gather_compact_logprobs(logits, slots, live_rows, sample_indices)
            self.logprobs.run(gathered, slots=slots, generations=generations, live_rows=live_rows, **extra)
        elif logits is None:
            self.logprobs()
        elif sample_indices is not None:
            self.logprobs.run(
                logits,
                slots=slots,
                generations=generations,
                live_rows=live_rows,
                sample_indices=sample_indices,
                **extra,
            )
        else:
            self.logprobs.run(logits, slots=slots, generations=generations, live_rows=live_rows, **extra)

    def _gather_compact_logprobs(self, logits, slots, live_rows, sample_indices):
        """Materialize ``[batch, width, vocab]`` reduction input from compact logit rows."""
        if logits.device.type == "cuda" and _compact_gather_operands_supported(
            logits, sample_indices, slots, self.requested
        ):
            vocab = logits.shape[1]
            gathered = torch.empty((self._batch, self._width, vocab), dtype=logits.dtype, device=logits.device)
            blocks = triton.cdiv(vocab, _LOGPROB_GATHER_BLOCK)
            torch.library.wrap_triton(_requested_logit_row_gather)[(self._batch * self._width, blocks)](
                logits,
                sample_indices,
                self.requested,
                slots,
                live_rows,
                gathered,
                logits.shape[0],
                V=vocab,
                WIDTH=self._width,
                CAPACITY=self.requested.numel(),
                BLOCK=_LOGPROB_GATHER_BLOCK,
            )
            return gathered
        safe_indices = sample_indices.clamp(0, logits.shape[0] - 1)
        return logits[safe_indices].view(self._batch, self._width, -1)

    def _logprobs_requested(self, slots, live_rows) -> bool:
        if self.requested is None:
            return False
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return True
        try:
            if torch.cuda.is_current_stream_capturing():
                return True
        except RuntimeError:
            pass
        n_live = min(int(live_rows[0].item()), int(slots.numel()))
        if n_live <= 0:
            return False
        active_slots = slots[:n_live]
        valid = (active_slots >= 0) & (active_slots < self.requested.numel())
        if not bool(valid.any().item()):
            return False
        return bool((self.requested[active_slots[valid].long()] != 0).any().item())

    def _run_logprobs(self, logits, slots, generations, live_rows, sample_indices, raw_lse=None):
        if self.records is not None and self._logprobs_requested(slots, live_rows):
            self._publish_logprobs(
                logits,
                slots=slots,
                generations=generations,
                live_rows=live_rows,
                sample_indices=sample_indices,
                raw_lse=raw_lse,
            )

    def _can_fuse_triton(self, state, inputs, out) -> bool:
        batch, width = inputs.shape
        block_w = 1 if width == 1 else max(8, triton.next_power_of_2(width))
        return (
            inputs.is_cuda
            and batch <= 64
            and state.capacity <= 64
            and triton.next_power_of_2(batch) * block_w <= 1024
            and state.consumed_tokens.ndim == 1
            and state.consumed_tokens.shape == (state.capacity,)
            and state.consumed_tokens.dtype == torch.int64
            and state.rng_counter.ndim == 1
            and state.rng_counter.numel() == state.capacity
            and state.rng_counter.dtype in (torch.uint64, torch.int64)
            and all(
                t.is_contiguous()
                for t in (
                    state.generation,
                    state.status,
                    state.error_code,
                    state.generated_tokens,
                    state.pending_token,
                    state.max_new_tokens,
                    state.eos_count,
                    state.eos_token_ids,
                    state.histogram,
                    out.emitted_ids,
                    out.committed_input_ids,
                    out.emitted_count,
                    out.accepted_count,
                    out.accepted_drafts,
                    out.commit_column,
                    out.consumed_before,
                    out.generated_before,
                    out.history_before,
                )
            )
            and (
                self.history is None
                or (
                    self.history.shape == (state.capacity, 2)
                    and self.history.dtype == torch.int64
                    and self.history.stride(1) == 1
                )
            )
            and (
                self.rng is None
                or (self.rng.generation.is_contiguous() and self.rng.target_offset.is_contiguous())
            )
            and (self.records is None or self.records.is_contiguous())
            and (self.survival is None or self.survival.is_contiguous())
        )

    def __call__(
        self,
        logits=None,
        *,
        acceptance=None,
        inputs=None,
        slots=None,
        generations=None,
        live_rows=None,
        token_limits=None,
        sample_indices=None,
        raw_lse=None,
    ):
        functional = getattr(self, "_functional", False)
        state = self.state
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live if live_rows is None else live_rows
        token_limits = self.token_limits if token_limits is None else token_limits
        acceptance = self.acceptance if acceptance is None else acceptance
        inputs = self.inputs if inputs is None else inputs
        if self._compact_logits and self.records is not None:
            if logits is None or sample_indices is None:
                raise ValueError("compact commit requires runtime logits and sample_indices")
            expected_device = state.histogram.device
            if (
                logits.ndim != 2
                or logits.shape[0] < 1
                or logits.shape[1] != state.vocab_size
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.device != expected_device
                or not logits.is_contiguous()
            ):
                raise ValueError(
                    "compact target_logits requires contiguous non-empty 2D [tokens,vocabulary] on request device"
                )
            _tensor(sample_indices, (self._batch * self._width,), torch.int64, expected_device, "sample_indices")
        if functional:
            output = {
                name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                for name, (shape, stride, dtype) in self._output_layout.items()
            }
            out = SpeculativeCommitOutput(**output)
        else:
            out = self

        if self._can_fuse_triton(state, inputs, out):
            batch, width = inputs.shape
            block_b = triton.next_power_of_2(batch)
            block_c = triton.next_power_of_2(state.capacity)
            block_w = 1 if width == 1 else max(8, triton.next_power_of_2(width))
            slots_c = slots.contiguous()
            generations_c = generations.contiguous()
            live_c = live_rows.contiguous()
            acc_surv_c = acceptance.survival.contiguous()
            has_history = self.history is not None
            has_rng = self.rng is not None
            has_limits = token_limits is not None
            has_records = self.records is not None
            has_survival = self.survival is not None
            stage_pool = (
                (torch.compiler.is_compiling() or get_proxy_mode() is not None)
                and (self._pool_backed_state or not state.consumed_tokens.is_contiguous())
            )
            if stage_pool:
                consumed_stage = (
                    torch.empty((state.capacity,), dtype=torch.int64, device=inputs.device)
                    if functional
                    else self.consumed_after
                )
                if has_history:
                    history_stage = (
                        torch.empty((state.capacity, 2), dtype=torch.int64, device=inputs.device)
                        if functional
                        else self.history_after
                    )
                else:
                    history_stage = state.generation
            else:
                consumed_stage = state.generation
                history_stage = state.generation
            elements = block_b * block_w
            if max(block_b, block_c) <= 8 and elements <= 64:
                num_warps = 1
            elif elements <= 128:
                num_warps = 2
            elif elements <= 512:
                num_warps = 4
            else:
                num_warps = 8
            torch.library.wrap_triton(_fused_speculative_commit_kernel)[(1,)](
                state.generation,
                state.status,
                state.error_code,
                state.consumed_tokens,
                state.generated_tokens,
                state.pending_token,
                state.max_new_tokens,
                state.eos_token_ids,
                state.eos_count,
                state.rng_counter,
                state.histogram,
                self.history if has_history else state.generation,
                self.rng.generation if has_rng else state.generation,
                self.rng.target_offset if has_rng else state.generation,
                token_limits.contiguous() if has_limits else slots_c,
                self.records if has_records else state.generation,
                self.survival if has_survival else acc_surv_c,
                self.frame.contiguous() if (has_records or has_survival) else live_c,
                self.sequence.contiguous() if has_records else generations_c,
                acc_surv_c,
                slots_c,
                generations_c,
                live_c,
                inputs.contiguous(),
                acceptance.token_ids.contiguous(),
                acceptance.proposed_count.contiguous(),
                acceptance.accepted_drafts.contiguous(),
                acceptance.offered_drafts.contiguous(),
                acceptance.valid.contiguous(),
                acceptance.rng_increment.contiguous(),
                out.emitted_ids,
                out.committed_input_ids,
                out.emitted_count,
                out.accepted_count,
                out.accepted_drafts,
                out.commit_column,
                out.consumed_before,
                out.generated_before,
                out.history_before,
                consumed_stage,
                history_stage,
                state.consumed_tokens.stride(0),
                state.rng_counter.stride(0),
                self.history.stride(0) if has_history else 0,
                BATCH=batch,
                CAPACITY=state.capacity,
                WIDTH=width,
                TOKEN_CAPACITY=self.token_capacity,
                VERIFICATION_WIDTH=self.verification_width,
                VOCAB_SIZE=state.vocab_size,
                EOS_WIDTH=state.eos_token_ids.shape[1],
                DRAFT_CONTEXT_LAG=-1 if self.draft_context_lag is None else int(self.draft_context_lag),
                HAS_HISTORY=has_history,
                HAS_RNG=has_rng,
                HAS_TOKEN_LIMITS=has_limits,
                HAS_RECORDS=has_records,
                HAS_SURVIVAL=has_survival,
                STAGE_POOL_STATE=stage_pool,
                BLOCK_B=block_b,
                BLOCK_C=block_c,
                BLOCK_W=block_w,
                RUNNING_STATE=RUNNING,
                FINISHED_STATE=FINISHED,
                ERROR_STATE=ERROR,
                ERR_INVALID_DIST=INVALID_DISTRIBUTION,
                ERR_DUP_SLOT=DUPLICATE_SLOT,
                ERR_INVALID_SPEC=INVALID_SPECULATION,
                num_warps=num_warps,
                num_stages=1,
            )
            if stage_pool:
                state.consumed_tokens.copy_(consumed_stage)
                if has_history:
                    self.history.copy_(history_stage)
            self._run_logprobs(logits, slots, generations, live_rows, sample_indices, raw_lse=raw_lse)
            self._record_grammar_commit(slots, generations, live_rows, out)
            return out

        if functional:
            if self.history is None:
                out.history_before.zero_()
            scratch = {
                name: torch.empty_strided(shape, stride, dtype=dtype, device=inputs.device)
                for name, (shape, stride, dtype) in self._temporary_layout.items()
            }
            rows = torch.arange(inputs.shape[0], device=inputs.device)
            columns = torch.arange(inputs.shape[1], device=inputs.device)
            eos_columns = torch.arange(state.eos_token_ids.shape[1], device=inputs.device)
            history_columns = torch.arange(2, device=inputs.device)
            survival_columns = torch.arange(self.token_capacity - 1, device=inputs.device)
            idle_record = _idle_completion_record(
                self._record_fields, device=inputs.device, draft_context_lag=self.draft_context_lag
            )
        else:
            scratch = {name: getattr(self, name) for name in self._temporary_names}
            rows, columns = self.rows, self.columns
            eos_columns, history_columns = self.eos_columns, self.history_columns
            survival_columns, idle_record = self.survival_columns, self.idle_record
        owners = scratch["owners"]
        consumed_after, history_after = scratch["consumed_after"], scratch["history_after"]
        record_output, survival_output = scratch.get("_records"), scratch.get("_survival")
        counter = state.rng_counter.view(torch.int64)
        width = columns.numel()
        safe = slots.long().clamp(0, state.capacity - 1)
        selected = (
            (rows < live_rows[0])
            & (live_rows[0] >= 0)
            & (live_rows[0] <= rows.numel())
            & (slots >= 0)
            & (slots < state.capacity)
            & (state.generation[safe] == generations)
        )
        out.consumed_before.copy_(state.consumed_tokens[safe])
        out.generated_before.copy_(state.generated_tokens[safe])
        if self.history is not None:
            out.history_before.copy_(self.history[safe])

        matches = selected[:, None] & selected[None, :] & (slots[:, None] == slots[None, :])
        count = matches.sum(1)
        row = torch.where(matches, rows[None, :], 0).amax(1).clamp(0, rows.numel() - 1)
        leader = selected & (row == rows)
        ids = acceptance.token_ids[row]
        inputs = inputs[row]
        proposed = acceptance.proposed_count[row].long()
        accepted = acceptance.accepted_drafts[row].long()
        offered = acceptance.offered_drafts[row].long()
        distribution_valid = acceptance.valid[row]
        increment = acceptance.rng_increment[row]
        status_before, error_before = state.status[safe], state.error_code[safe]
        generated_before, pending_before = state.generated_tokens[safe], state.pending_token[safe]
        max_new_tokens = state.max_new_tokens[safe]
        remaining = (max_new_tokens - generated_before).clamp_min(0)
        enabled = (count == 1) & (status_before == RUNNING) & (remaining > 0)
        proposal = columns[None, :] < proposed[:, None]
        framing_valid = (
            (offered >= 0)
            & (offered <= width - 1)
            & (pending_before >= 0)
            & (pending_before < state.vocab_size)
            & (inputs[:, 0] == pending_before)
        )
        framing_valid &= (((ids >= 0) & (ids < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= (((inputs >= 0) & (inputs < state.vocab_size)) | ~proposal).all(-1)
        framing_valid &= ((ids[:, :-1] == inputs[:, 1:]) | ~(columns[None, :-1] < accepted[:, None])).all(-1)
        if self.rng is None:
            framing_valid &= increment == 0
        else:
            framing_valid &= increment >= 0
        if token_limits is not None:
            limits = token_limits[row]
            framing_valid &= (limits >= 1) & (limits <= width)
        shape_valid = (
            framing_valid
            & (proposed >= 1)
            & (proposed <= width)
            & (accepted == proposed - 1)
            & (offered >= accepted)
        )
        valid = distribution_valid & shape_valid
        eos = (
            (ids[:, :, None] == state.eos_token_ids[safe][:, None, :])
            & (eos_columns[None, None, :] < state.eos_count[safe][:, None, None])
        ).any(-1)
        eos_position = torch.where(eos & proposal, columns[None, :] + 1, width).amin(-1)
        emitted = torch.minimum(torch.minimum(proposed, remaining), eos_position)
        if token_limits is not None:
            emitted = torch.minimum(emitted, token_limits[row])
        emitted = torch.where(enabled & valid, emitted, 0)
        emitted_drafts = torch.minimum(accepted.clamp_min(0), emitted)
        take = columns[None, :] < emitted[:, None]
        pending = ids.gather(1, (emitted - 1).clamp(0, width - 1)[:, None])[:, 0]
        consumed = state.consumed_tokens[safe] + emitted
        generated = generated_before + emitted
        terminal = (generated >= max_new_tokens) | (eos & take).any(-1)
        failed = enabled & ~valid
        duplicate = count > 1
        status = torch.where(
            duplicate | failed,
            ERROR,
            torch.where(
                (count == 1) & (status_before == RUNNING) & (terminal | (remaining == 0)),
                FINISHED,
                status_before,
            ),
        )
        speculation_valid = torch.where(
            distribution_valid, shape_valid, framing_valid & (shape_valid | ((proposed == 0) & (accepted == 0)))
        )
        error = torch.where(
            duplicate,
            DUPLICATE_SLOT,
            torch.where(
                failed, torch.where(speculation_valid, INVALID_DISTRIBUTION, INVALID_SPECULATION), error_before
            ),
        )
        generation = state.generation[safe]
        counter = state.rng_counter.view(torch.int64)
        counters = counter[safe] + emitted.view(-1, *([1] * (counter.dim() - 1)))
        if self.history is not None:
            history = self.history[safe]
            tail = torch.cat((history, inputs), 1).gather(1, emitted[:, None] + history_columns[None, :])
            history = torch.where((emitted > 0)[:, None], tail, history)
        if self.rng is not None:
            offset = self.rng.target_offset[safe]
            base = torch.where(self.rng.generation[safe] == generation, offset, 0)
            advance = (emitted > 0) & (increment > 0)
            rng_offset = torch.where(advance, base + increment, offset)
            rng_generation = torch.where(advance, generation, self.rng.generation[safe])
        live = enabled & valid
        if self.records is not None:
            record = torch.cat(
                (
                    torch.stack(
                        (
                            generation,
                            self.sequence.expand_as(generation),
                            consumed,
                            generated,
                            torch.where(emitted > 0, pending, -1),
                            status.long(),
                            error.long(),
                            torch.zeros_like(emitted),
                            emitted,
                            torch.where(live, offered, 0),
                            emitted_drafts,
                            torch.zeros_like(emitted),
                            torch.full_like(emitted, -1),
                            (
                                (consumed - self.draft_context_lag).clamp_min(0)
                                if self.draft_context_lag is not None
                                else torch.full_like(emitted, -1)
                            ),
                            torch.zeros_like(emitted),
                            torch.full_like(emitted, self.verification_width),
                        ),
                        1,
                    ),
                    torch.where(take, ids, -1),
                    torch.full(
                        (emitted.numel(), self.token_capacity - width), -1, dtype=torch.int64, device=ids.device
                    ),
                ),
                1,
            )

        out.emitted_ids.copy_(torch.where(selected[:, None] & take, ids, -1))
        out.committed_input_ids.copy_(torch.where(selected[:, None] & take, inputs, -1))
        out.emitted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_count.copy_(torch.where(selected, emitted, 0))
        out.accepted_drafts.copy_(torch.where(selected, emitted_drafts, 0))
        out.commit_column.copy_(torch.where(selected, emitted - 1, -1))
        owners.fill_(-1)
        owners.scatter_(0, torch.where(leader, safe, state.capacity), rows)
        owner = owners[: state.capacity]
        owned, source = owner >= 0, owner.clamp_min(0)
        if survival_output is not None:
            logical = torch.minimum(offered, (remaining - 1).clamp_min(0))
            if token_limits is not None:
                logical = torch.minimum(logical, (token_limits[row] - 1).clamp_min(0))
            extent = torch.minimum(logical, torch.where(emitted > emitted_drafts, logical, emitted_drafts))
            observed = owned[:, None] & live[source, None] & (survival_columns < extent[source, None])
            values = torch.cat(
                (
                    acceptance.survival[row][source],
                    torch.full((state.capacity, self.token_capacity - width), -1.0, device=ids.device),
                ),
                1,
            )
            survival_output.copy_(torch.where(observed, values, -1.0))
            self.survival.index_copy_(0, self.frame.long(), survival_output.unsqueeze(0))

        def updated(tensor, values):
            mask = owned.view(-1, *([1] * (tensor.dim() - 1)))
            return torch.where(mask, values[source].to(tensor.dtype), tensor)

        def commit(tensor, values):
            tensor.copy_(updated(tensor, values))

        consumed_after.copy_(updated(state.consumed_tokens, consumed))
        if self.history is not None:
            history_after.copy_(updated(self.history, history))
        if self.records is not None:
            record_output.copy_(torch.where(owned[:, None], record[source], idle_record))
        state.histogram.view(-1).scatter_add_(
            0,
            (safe[:, None] * state.vocab_size + ids.clamp(0, state.vocab_size - 1)).view(-1),
            (take & leader[:, None]).to(torch.int32).view(-1),
        )
        commit(state.generated_tokens, generated)
        commit(state.pending_token, torch.where(emitted > 0, pending, pending_before))
        commit(counter, counters)
        commit(state.status, status)
        commit(state.error_code, error)
        if self.rng is not None:
            commit(self.rng.target_offset, rng_offset)
            commit(self.rng.generation, rng_generation)
        state.consumed_tokens.copy_(consumed_after)
        if self.history is not None:
            self.history.copy_(history_after)
        if self.records is not None:
            self.records.index_copy_(0, self.frame.long(), record_output.unsqueeze(0))
            self._run_logprobs(logits, slots, generations, live_rows, sample_indices, raw_lse=raw_lse)
        self._record_grammar_commit(slots, generations, live_rows, out)
        return out

    def _record_grammar_commit(self, slots, generations, live_rows, out):
        gd = self.grammar_delivery
        if gd is None:
            return
        record_grammar_commit(
            slots,
            generations,
            live_rows,
            self.state.generation,
            out.emitted_count,
            out.emitted_ids,
            self.sequence,
            gd.last_commit_seq,
            gd.last_emitted_count,
            gd.last_emitted_tokens,
        )


class PreparedSpeculativeCommit(PreparedSpeculativeStateCommit):
    """Commit a verified prefix and publish the prepared completion token vector."""

    def __init__(
        self,
        requests,
        acceptance,
        input_ids,
        slots,
        generations,
        live_rows,
        completion,
        frame_index,
        submission_sequence,
        **kwargs,
    ):
        if completion is None:
            raise ValueError("native speculative commit requires completion storage")
        super().__init__(
            requests,
            acceptance,
            input_ids,
            slots,
            generations,
            live_rows,
            completion,
            frame_index,
            submission_sequence,
            **kwargs,
        )


__all__ = [
    "DRAFT_RNG_DOMAIN",
    "INVALID_SPECULATION",
    "PreparedProbabilityMask",
    "PreparedProbabilityNormalization",
    "PreparedSpeculativeCommit",
    "PreparedSpeculativeDistributions",
    "PreparedSpeculativeStateCommit",
    "PreparedStochasticVerification",
    "SpeculativeAcceptance",
    "SpeculativeCommitOutput",
    "SpeculativeRngState",
    "TARGET_RNG_DOMAIN",
    "VOCABULARY_SLICES",
    "resolve_grammar_delivery",
]
