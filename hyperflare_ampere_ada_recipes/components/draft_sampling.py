# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU (TP1) bounded top-k draft proposals over at most ``DRAFT_CANDIDATES`` tokens.

Proposals follow the request policy after penalties, grammar, and temperature:
top-k, softmax, top-p, and min-p, each retaining boundary ties among the
candidates, then renormalization. A request whose top-k exceeds
``DRAFT_CANDIDATES`` (including disabled top-k) proposes from the
``DRAFT_CANDIDATES`` highest scores. Chain verification receives the exact
distribution each draft was drawn from, preserving exact target output
distributions while avoiding dense full-vocabulary sorting.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.sampling import RUNNING
from ignition.preparation.triton import launch_triton, prepare_triton

from .speculation import PreparedSpeculativeDistributions

DRAFT_CANDIDATES = 64
BLOCK = 4096
_SCORE_BLOCK = BLOCK
_MAX_FUSED_WALK_SUPPORT = 32
_MAX_FUSED_WALK_DEPTH = 16
_MAX_FUSED_WALK_BATCH = 128


@triton.jit
def _round_bf16(value):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _row_is_live(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    row,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Return ``(live, safe_slot)`` matching ``speculation._live`` without batch-unrolled loops."""
    live_rows = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        (row < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe) == tl.load(Generations + row))
    )
    b_offs = tl.arange(0, BATCH_PAD)
    b_mask = b_offs < BATCH
    other_slots = tl.load(Slots + b_offs, mask=b_mask, other=-1).to(tl.int64)
    other_safe = tl.minimum(tl.maximum(other_slots, 0), CAPACITY - 1)
    other_gens = tl.load(Generations + b_offs, mask=b_mask, other=0)
    other_state_gens = tl.load(Generation + other_safe, mask=b_mask, other=-1)
    other_selected = (
        b_mask
        & (b_offs < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (other_slots >= 0)
        & (other_slots < CAPACITY)
        & (other_state_gens == other_gens)
    )
    sharing = tl.sum((other_selected & (other_slots == slot)).to(tl.int32), axis=0)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return live, safe


@triton.jit
def _orderable(scores):
    # Signed integers ordered like IEEE float scores; NaN orders above +inf and is rejected later.
    bits = scores.to(tl.int32, bitcast=True)
    bits = tl.where(scores == 0.0, 0, bits)
    ordered = tl.where(bits < 0, bits ^ 2147483647, bits)
    return tl.where(scores != scores, 2147483647, ordered)


@triton.jit
def _kth_largest(ordered, k):
    # Largest pivot with at least k values >= pivot, by 32-bit binary search.
    low = tl.full((), -2147483648, tl.int64)
    high = tl.full((), 2147483647, tl.int64)
    wide = ordered.to(tl.int64)
    for _ in range(32):
        middle = (low + high + 1) >> 1
        enough = tl.sum((wide >= middle).to(tl.int32), 0) >= k
        low = tl.where(enough, middle, low)
        high = tl.where(enough, high, middle - 1)
    return low


@triton.jit
def _candidate_positions(ordered, pivot, present, K: tl.constexpr):
    # Every strictly higher score survives before ties at the pivot consume remaining slots.
    above = present & (ordered.to(tl.int64) > pivot)
    tied = present & (ordered.to(tl.int64) == pivot)
    higher_count = tl.sum(above.to(tl.int32), 0)
    position = tl.where(
        above,
        tl.cumsum(above.to(tl.int32), 0) - 1,
        higher_count + tl.cumsum(tied.to(tl.int32), 0) - 1,
    )
    take = (above | tied) & (position < K)
    count = tl.minimum(higher_count + tl.sum(tied.to(tl.int32), 0), K)
    return position, take, count


@triton.jit
def _block_candidates(
    Scores,
    Probabilities,
    TopK,
    Candidates,
    V: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    tokens = block * BLOCK + tl.arange(0, BLOCK)
    inside = tokens < V
    scores = tl.load(Scores + row * V + tokens, inside, other=-float("inf"))
    tl.store(Probabilities + row * V + tokens, tl.zeros((BLOCK,), tl.float32), inside)
    k = tl.minimum(tl.maximum(tl.load(TopK + row), 1), K)
    ordered = tl.where(inside, _orderable(scores), -2147483648)
    position, take, count = _candidate_positions(ordered, _kth_largest(ordered, k), inside, K)
    keys = (ordered.to(tl.int64) << 32) | (2147483647 - tokens).to(tl.int64)
    base = Candidates + (row * BLOCKS + block) * K
    slots = tl.arange(0, K)
    tl.store(base + slots, tl.full((K,), -9223372036854775808, tl.int64), slots >= count)
    tl.store(base + position, keys, take)


@triton.jit
def _shortlist_candidates(
    Scores,
    Ids,
    Candidates,
    id_stride,
    V: tl.constexpr,
    SUPPORT: tl.constexpr,
    POOL: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.arange(0, POOL)
    padding = index - SUPPORT
    token = tl.load(Ids + row * id_stride + index, index < SUPPORT, other=0)
    token = tl.where(index < SUPPORT, token, padding)
    present = (index < SUPPORT) | ((padding >= 0) & (padding < K + SUPPORT) & (padding < V))
    for entry in tl.static_range(SUPPORT):
        support_id = tl.load(Ids + row * id_stride + entry)
        present &= (index < SUPPORT) | (token != support_id)
    present &= (token >= 0) & (token < V)
    scores = tl.load(Scores + row * V + token, present, other=-float("inf"))
    keys = (_orderable(scores).to(tl.int64) << 32) | (2147483647 - token).to(tl.int64)
    tl.store(Candidates + row * POOL + index, tl.where(present, keys, -9223372036854775808))


@triton.jit
def _select_and_sample(
    Candidates,
    Selected,
    Probabilities,
    Valid,
    TopK,
    TopP,
    Params,
    Slots,
    Seed,
    Offset,
    Sampled,
    V: tl.constexpr,
    BLOCKS: tl.constexpr,
    POOL: tl.constexpr,
    K: tl.constexpr,
    SLOTS: tl.constexpr,
    SupportIds,
    SupportProbabilities,
    WRITE_SUPPORT: tl.constexpr,
    WRITE_DENSE: tl.constexpr = True,
):
    row = tl.program_id(0)
    index = tl.arange(0, POOL)
    pool = tl.load(Candidates + row * BLOCKS * K + index, index < BLOCKS * K, other=-9223372036854775808)
    top_k = tl.minimum(tl.maximum(tl.load(TopK + row), 1), K)
    present = pool != -9223372036854775808
    ordered = (pool >> 32).to(tl.int32)
    position, take, _ = _candidate_positions(ordered, _kth_largest(ordered, top_k), present, K)
    rank = tl.arange(0, K)
    tl.store(Selected + row * K + rank, tl.full((K,), -9223372036854775808, tl.int64))
    tl.debug_barrier()
    tl.store(Selected + row * K + position, pool, take)
    tl.debug_barrier()
    keys = tl.sort(tl.load(Selected + row * K + rank), descending=True)
    ordered = (keys >> 32).to(tl.int32)
    scores = tl.where(ordered < 0, ordered ^ 2147483647, ordered).to(tl.float32, bitcast=True)
    tokens = 2147483647 - (keys & 2147483647).to(tl.int32)
    present = keys != -9223372036854775808
    has_invalid = tl.max((present & ((scores != scores) | (scores == float("inf")))).to(tl.int32), 0)
    finite = present & (scores == scores) & (scores != float("inf")) & (scores != -float("inf"))

    slot = tl.minimum(tl.maximum(tl.load(Slots + row), 0), SLOTS - 1)
    min_p = tl.load(Params + slot * 6 + 2)
    top_p = tl.load(TopP + row)

    pivot = tl.max(tl.where((rank == top_k - 1) & present, scores, -float("inf")), 0)
    kept = finite & (scores >= pivot)
    maximum = tl.max(tl.where(kept, scores, -float("inf")), 0)
    weights = tl.where(kept, tl.exp(scores - maximum), 0.0)
    probabilities = weights / tl.sum(weights, 0)
    before = tl.cumsum(probabilities, 0) - probabilities
    cutoff = tl.min(tl.where(kept & (before < top_p), probabilities, float("inf")), 0)
    kept &= probabilities >= cutoff
    probabilities = tl.where(kept, probabilities, 0.0)
    probabilities = probabilities / tl.sum(probabilities, 0)
    kept &= (probabilities > 0.0) & (probabilities >= tl.max(probabilities, 0) * min_p)
    probabilities = tl.where(kept, probabilities, 0.0)
    mass = tl.sum(probabilities, 0)
    valid = (tl.load(Valid + row) != 0) & (has_invalid == 0) & (mass > 0.0) & (mass == mass) & (mass != float("inf"))
    probabilities = probabilities / tl.where(mass > 0.0, mass, 1.0)

    seed = tl.load(Seed + row)
    offset = (tl.load(Offset + row) & 4294967295).to(tl.uint32)
    uniform = tl.rand(seed, offset)
    cumulative = tl.cumsum(probabilities, 0)
    chosen = tl.sum(((cumulative <= uniform) & kept).to(tl.int32), 0)
    last = tl.max(tl.where(kept, rank, 0), 0)
    chosen = tl.minimum(chosen, last)
    sampled = tl.sum(tl.where(rank == chosen, tokens, 0), 0)
    sampled = tl.where(valid, sampled, 0)

    if WRITE_DENSE:
        tl.store(Probabilities + row * V + tokens, probabilities, kept & valid)
        tl.store(Probabilities + row * V + sampled, 1.0, ~valid)
    tl.store(Valid + row, valid)
    tl.store(Sampled + row, sampled.to(tl.int64))
    if WRITE_SUPPORT:
        if WRITE_DENSE:
            tl.debug_barrier()
            local_keys = tl.load(Selected + row * K + rank)
            support_ids = tl.where(
                local_keys != -9223372036854775808,
                2147483647 - (local_keys & 2147483647).to(tl.int32),
                0,
            )
            support_probabilities = tl.load(Probabilities + row * V + support_ids)
            tl.store(SupportIds + row * K + rank, tl.where(valid, support_ids, 0))
            tl.store(SupportProbabilities + row * K + rank, tl.where(valid, support_probabilities, 1.0))
        else:
            zero_probability = tl.sum(tl.where(kept & (tokens == 0), probabilities, 0.0), 0)
            support_ids = tl.where(valid & kept, tokens, 0)
            support_probabilities = tl.where(valid, tl.where(kept, probabilities, zero_probability), 1.0)
            tl.store(SupportIds + row * K + rank, support_ids)
            tl.store(SupportProbabilities + row * K + rank, support_probabilities)


@triton.jit
def _draft_score_values(
    Logits,
    Bias,
    Histogram,
    Candidates,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    hist_stride,
    mask_stride,
    candidate_stride,
    logit_stride,
    bias_stride,
    ADD_BIAS: tl.constexpr,
    CAPACITY: tl.constexpr,
    V: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + row * logit_stride + token, mask=inside, other=0.0).to(tl.float32)
    if ADD_BIAS:
        score = score + tl.load(Bias + row * bias_stride + token, mask=inside, other=0.0).to(tl.float32)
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
        for index in tl.static_range(PREFIX):
            draft = tl.load(Candidates + row * candidate_stride + index)
            count += ((token == draft) & (draft >= 0) & (draft < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.0))
    if tl.load(GrammarEnabled + safe) != 0:
        word = tl.load(GrammarMask + safe * mask_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    return token, inside, score


@triton.jit
def _draft_scores(
    Logits,
    Histogram,
    Candidates,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    Scores,
    BlockMax,
    hist_stride,
    mask_stride,
    candidate_stride,
    CAPACITY: tl.constexpr,
    V: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    token, inside, score = _draft_score_values(
        Logits, Logits, Histogram, Candidates, Slots, Params,
        GrammarMask, GrammarEnabled, hist_stride, mask_stride, candidate_stride, V, V,
        False, CAPACITY, V, PREFIX, BLOCK,
    )
    row, block = tl.program_id(0), tl.program_id(1)
    tl.store(Scores + row * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + row * BLOCKS + block, maximum)


@triton.jit
def _draft_score_candidates(
    Logits,
    Bias,
    Histogram,
    PrefixIds,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    TopK,
    Probabilities,
    LocalCandidates,
    BlockMax,
    hist_stride,
    mask_stride,
    candidate_stride,
    logit_stride,
    bias_stride,
    ADD_BIAS: tl.constexpr,
    CAPACITY: tl.constexpr,
    V: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    K: tl.constexpr,
):
    tokens, inside, scores = _draft_score_values(
        Logits, Bias, Histogram, PrefixIds, Slots, Params,
        GrammarMask, GrammarEnabled, hist_stride, mask_stride, candidate_stride, logit_stride,
        bias_stride, ADD_BIAS, CAPACITY, V, PREFIX, BLOCK,
    )
    row, block = tl.program_id(0), tl.program_id(1)
    has_nan = tl.max((inside & (scores != scores)).to(tl.int32), 0)
    block_max = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, scores, -float("inf")), 0))
    tl.store(BlockMax + row * BLOCKS + block, block_max)
    tl.store(Probabilities + row * V + tokens, tl.zeros((BLOCK,), tl.float32), inside)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    top_k = tl.load(TopK + safe)
    k = tl.minimum(tl.maximum(tl.where(top_k > 0, top_k, V), 1), K)
    ordered = tl.where(inside, _orderable(scores), -2147483648)
    position, take, count = _candidate_positions(ordered, _kth_largest(ordered, k), inside, K)
    keys = (ordered.to(tl.int64) << 32) | (2147483647 - tokens).to(tl.int64)
    base = LocalCandidates + (row * BLOCKS + block) * K
    slots = tl.arange(0, K)
    tl.store(base + slots, tl.full((K,), -9223372036854775808, tl.int64), slots >= count)
    tl.store(base + position, keys, take)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH) & (slot >= 0) & (slot < CAPACITY)
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _draft_scores_finish(
    BlockMax,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    Maximum,
    Valid,
    PackedTopK,
    PackedTopP,
    candidate_stride,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    V: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK_COUNT: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.arange(0, BLOCK_COUNT)
    present = block < BLOCKS
    maxima = tl.load(BlockMax + row * BLOCKS + block, mask=present, other=-float("inf"))
    has_nan = tl.max((present & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for index in tl.static_range(PREFIX):
        draft = tl.load(Candidates + row * candidate_stride + index)
        prefix_valid &= (draft >= 0) & (draft < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    tl.store(Maximum + row, maximum)
    tl.store(Valid + row, live & prefix_valid & finite)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + row, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + row, tl.load(Params + safe * 6 + 1))


@triton.jit(do_not_specialize=["candidate_stride", "score_stride", "id_stride"])
def _draft_shortlist_score_candidates(
    ShortlistScores,
    ShortlistIds,
    Histogram,
    PrefixIds,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarMask,
    GrammarEnabled,
    LocalCandidates,
    Maximum,
    Valid,
    PackedTopK,
    PackedTopP,
    hist_stride,
    mask_stride,
    candidate_stride,
    score_stride,
    id_stride,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    V: tl.constexpr,
    PREFIX: tl.constexpr,
    SUPPORT: tl.constexpr,
    POOL: tl.constexpr,
    K: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Score shortlisted tokens and emit candidate keys without materializing full-vocab logits."""
    row = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows, other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for index in tl.static_range(PREFIX):
        draft = tl.load(PrefixIds + row * candidate_stride + index)
        prefix_valid &= (draft >= 0) & (draft < V)

    index = tl.arange(0, POOL)
    is_support = index < SUPPORT
    padding = index - SUPPORT
    token = tl.load(ShortlistIds + row * id_stride + index, is_support, other=0)
    token = tl.where(is_support, token, padding)
    present = is_support | ((padding >= 0) & (padding < K + SUPPORT) & (padding < V))
    for entry in tl.static_range(SUPPORT):
        support_id = tl.load(ShortlistIds + row * id_stride + entry)
        present &= is_support | (token != support_id)
    present &= (token >= 0) & (token < V)

    score = tl.load(ShortlistScores + row * score_stride + index, is_support, other=-float("inf")).to(tl.float32)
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
        count = tl.load(Histogram + safe * hist_stride + token, is_support & present, other=0)
        for idx in tl.static_range(PREFIX):
            draft = tl.load(PrefixIds + row * candidate_stride + idx)
            count += ((token == draft) & (draft >= 0) & (draft < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.0))
    if tl.load(GrammarEnabled + safe) != 0:
        word = tl.load(GrammarMask + safe * mask_stride + token // 32, is_support & present, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    score = tl.where(is_support, score, -float("inf"))

    has_nan = tl.max((is_support & present & (score != score)).to(tl.int32), 0)
    maximum = tl.where(
        has_nan != 0,
        float("nan"),
        tl.max(tl.where(is_support & present, score, -float("inf")), 0),
    )
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    tl.store(Maximum + row, maximum)
    tl.store(Valid + row, live & prefix_valid & finite)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + row, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + row, tl.load(Params + safe * 6 + 1))

    keys = (_orderable(score).to(tl.int64) << 32) | (2147483647 - token).to(tl.int64)
    tl.store(LocalCandidates + row * POOL + index, tl.where(present, keys, -9223372036854775808))


class PreparedDraftProposal:
    """Captured candidate selection over explicit request-policy inputs for one draft position."""

    def __init__(
        self,
        scores,
        probabilities,
        valid,
        top_k,
        top_p,
        params,
        slots,
        seed,
        offset,
        sampled,
        *,
        capacity,
        candidates=None,
        selected=None,
    ):
        rows, vocab = scores.shape[0], scores.shape[-1]
        self.blocks = triton.cdiv(vocab, BLOCK)
        self.candidates = (
            torch.empty((rows, self.blocks, DRAFT_CANDIDATES), dtype=torch.int64, device=scores.device)
            if candidates is None
            else candidates
        )
        self.selected = (
            torch.empty((rows, DRAFT_CANDIDATES), dtype=torch.int64, device=scores.device)
            if selected is None
            else selected
        )
        for tensor, shape in (
            (self.candidates, (rows, self.blocks, DRAFT_CANDIDATES)),
            (self.selected, (rows, DRAFT_CANDIDATES)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.int64
                or tensor.device != scores.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("draft proposal scratch requires contiguous Int64 tensors on the score device")
        pool = triton.next_power_of_2(self.blocks * DRAFT_CANDIDATES)
        self._block_args = (scores, probabilities, top_k, self.candidates, vocab, self.blocks, BLOCK, DRAFT_CANDIDATES)
        self._select_args = (
            self.selected, probabilities, valid, top_k, top_p, params, slots, seed, offset, sampled, vocab
        )
        self._candidate_source = self.candidates
        self._candidate_geometry = (self.blocks, pool, DRAFT_CANDIDATES, capacity)
        self._shortlist_args = None
        self._grids = ((rows, self.blocks, 1), (rows, 1, 1))
        self._kernels = None
        self._support = None
        self._write_dense = True

    def bind_shortlist(self, ids, candidates):
        if self._kernels is not None:
            raise RuntimeError("draft shortlist must be bound before prepare()")
        rows, vocab = self._block_args[0].shape[0], self._block_args[4]
        if (
            ids.ndim != 2
            or ids.shape[0] != rows
            or not 0 < ids.shape[1] <= DRAFT_CANDIDATES
            or ids.dtype != torch.int64
            or ids.device != self.selected.device
            or ids.stride(-1) != 1
        ):
            raise ValueError("draft shortlist requires Int64 token rows with at most 64 candidates")
        shape = (rows, 4, DRAFT_CANDIDATES)
        if (
            candidates.shape != shape
            or candidates.dtype != torch.int64
            or candidates.device != ids.device
            or not candidates.is_contiguous()
        ):
            raise ValueError("draft shortlist scratch requires contiguous Int64 candidate storage")
        self._candidate_source = candidates
        self._candidate_geometry = (4, 4 * DRAFT_CANDIDATES, DRAFT_CANDIDATES, self._candidate_geometry[-1])
        self._shortlist_args = (
            self._block_args[0], ids, candidates, ids.stride(0), vocab, ids.shape[1], 4 * DRAFT_CANDIDATES, DRAFT_CANDIDATES
        )

    def bind_support(self, ids, probabilities, *, write_dense=True):
        """Bind sparse support outputs before graph capture, preserving candidate order."""
        shape = (self.selected.shape[0], DRAFT_CANDIDATES)
        for tensor, dtype in ((ids, torch.int64), (probabilities, torch.float32)):
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or tensor.device != self.selected.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("draft support requires contiguous Int64 IDs and FP32 probabilities")
        self._support = ids, probabilities
        self._write_dense = bool(write_dense)
        if self._kernels is not None:
            self._kernels = self._kernels[:-1] + (self._prepare_select(),)

    def _prepare_select(self):
        support = (self.selected, self._block_args[1]) if self._support is None else self._support
        return prepare_triton(
            _select_and_sample,
            (self._candidate_source, *self._select_args, *self._candidate_geometry, *support),
            self._grids[1],
            WRITE_SUPPORT=self._support is not None,
            WRITE_DENSE=self._write_dense,
            num_warps=4,
        )

    def prepare(self, *, candidates_prepared=False):
        if self._shortlist_args is not None:
            self._kernels = (
                ()
                if candidates_prepared
                else (prepare_triton(_shortlist_candidates, self._shortlist_args, self._grids[1], num_warps=4),)
            ) + (self._prepare_select(),)
        else:
            self._kernels = (
                ()
                if candidates_prepared
                else (prepare_triton(_block_candidates, self._block_args, self._grids[0], num_warps=8),)
            ) + (self._prepare_select(),)
        self()

    def __call__(self):
        if self._kernels is None:
            raise RuntimeError("draft proposal prepare() must complete before capture")
        if self._shortlist_args is not None and self._write_dense:
            self._block_args[1].zero_()
        for kernel in self._kernels:
            kernel()


class PreparedDraftDistribution(PreparedSpeculativeDistributions):
    """Single-GPU one-position conditional proposal filtered and sampled via ``PreparedDraftProposal``."""

    _needs_vocab_ids = False

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return {
            **PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
            "block_max": ((batch, triton.cdiv(vocab, _SCORE_BLOCK)), torch.float32),
            "proposal_candidates": ((batch, triton.cdiv(vocab, BLOCK), DRAFT_CANDIDATES), torch.int64),
            "proposal_selected": ((batch, DRAFT_CANDIDATES), torch.int64),
            "shortlist_candidates": ((batch, 4, DRAFT_CANDIDATES), torch.int64),
        }

    def __init__(
        self,
        logits,
        requests,
        slots,
        generations,
        live_rows,
        candidate_prefix_ids,
        *,
        seed,
        offset,
        sampled,
        prefix_offset=0,
        workspace=None,
    ):
        super().__init__(
            logits,
            requests,
            slots,
            generations,
            live_rows,
            candidate_prefix_ids,
            prefix_offset=prefix_offset,
            workspace=workspace,
            grammar_delivery=False,
        )
        if logits.shape[1] != 1:
            raise ValueError("draft proposals cover one position")
        self._score_kernels = None
        self.proposal = PreparedDraftProposal(
            self.scores,
            self.probabilities,
            self.valid,
            self.packed_top_k,
            self.packed_top_p,
            requests.parameters,
            slots,
            seed,
            offset,
            sampled,
            capacity=requests.capacity,
            candidates=self.proposal_candidates,
            selected=self.proposal_selected,
        )
        self.sampled = sampled
        self.source_logits, self.source_bias = None, None
        self.has_source_logits = False
        self.source_shortlist_scores = None
        self.has_shortlist_scores = False
        self._shortlist_score_kernel = None
        self._candidate_kernels = None

    def bind_shortlist(self, ids):
        """Bind unique token IDs covering every finite logit."""
        if self._prepared or self.source_logits is not None or self.source_shortlist_scores is not None:
            raise RuntimeError("draft shortlist must be bound before preparation without bound logits")
        self.proposal.bind_shortlist(ids, self.shortlist_candidates)

    def bind_shortlist_scores(self, scores, ids):
        """Score and sample directly from shortlist values without materializing dense logits."""
        if self._prepared or self.source_logits is not None or self.proposal._shortlist_args is not None:
            raise RuntimeError("draft shortlist scores must be bound before preparation without bound logits")
        rows = self.logits.shape[0]
        if (
            scores.ndim != 2
            or scores.shape[0] != rows
            or not 0 < scores.shape[1] <= DRAFT_CANDIDATES
            or scores.dtype != torch.float32
            or scores.device != self.logits.device
            or scores.stride(-1) != 1
            or ids.shape != scores.shape
        ):
            raise ValueError(
                "draft shortlist scores require matching FP32 scores and Int64 IDs with at most 64 candidates"
            )
        self.proposal.bind_shortlist(ids, self.shortlist_candidates)
        self.source_shortlist_scores = scores
        self.has_shortlist_scores = True

    def bind_logits(self, logits, bias=None):
        """Read strided BF16/FP32 head rows and bias with FP32 addition without staging logits."""
        if self._prepared or self.proposal._shortlist_args is not None:
            raise RuntimeError("draft logits must be bound before preparation without a shortlist")
        shape = (self.logits.shape[0], self.logits.shape[-1])
        if (
            self.logits.dtype != torch.float32
            or logits.shape != shape
            or logits.device != self.logits.device
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or logits.stride(-1) != 1
            or logits.stride(0) < shape[1]
        ):
            raise ValueError("bound draft logits require FP32 staging and BF16/FP32 contiguous vocabulary rows")
        if bias is not None and (
            bias.shape != shape
            or bias.dtype not in (torch.bfloat16, torch.float32)
            or bias.device != logits.device
            or bias.stride(-1) != 1
            or bias.stride(0) < shape[1]
        ):
            raise ValueError("draft bias requires BF16/FP32 contiguous vocabulary rows on the logit device")
        self.source_logits, self.source_bias = logits, bias
        self.has_source_logits = True

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("draft proposals require CUDA")
        state = self.state
        batch, _, vocab = self.logits.shape
        blocks = self.block_max.shape[1]
        if self.source_shortlist_scores is not None:
            shortlist_ids = self.proposal._shortlist_args[1]
            self._score_kernels = ()
            self._shortlist_score_kernel = prepare_triton(
                _draft_shortlist_score_candidates,
                (
                    self.source_shortlist_scores,
                    shortlist_ids,
                    state.histogram,
                    self.candidates,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.top_k,
                    state.parameters,
                    state.grammar_mask,
                    state.grammar_enabled,
                    self.shortlist_candidates,
                    self.maximum,
                    self.valid,
                    self.packed_top_k,
                    self.packed_top_p,
                    state.histogram.stride(0),
                    state.grammar_mask.stride(0),
                    self.candidates.stride(0),
                    self.source_shortlist_scores.stride(0),
                    shortlist_ids.stride(0),
                ),
                (batch, 1, 1),
                CAPACITY=state.capacity,
                BATCH=batch,
                V=vocab,
                PREFIX=self.prefix_offset,
                SUPPORT=self.source_shortlist_scores.shape[1],
                POOL=4 * DRAFT_CANDIDATES,
                K=DRAFT_CANDIDATES,
                RUNNING_STATE=RUNNING,
                num_warps=4,
                enable_fp_fusion=False,
            )
            self._prepared = True
            self._shortlist_score_kernel()
            self.proposal.prepare(candidates_prepared=True)
            return

        self._score_kernels = (
            prepare_triton(
                _draft_scores,
                (
                    self.logits,
                    state.histogram,
                    self.candidates,
                    self.slots,
                    state.parameters,
                    state.grammar_mask,
                    state.grammar_enabled,
                    self.scores,
                    self.block_max,
                    state.histogram.stride(0),
                    state.grammar_mask.stride(0),
                    self.candidates.stride(0),
                ),
                (batch, blocks, 1),
                CAPACITY=state.capacity,
                V=vocab,
                PREFIX=self.prefix_offset,
                BLOCK=_SCORE_BLOCK,
                BLOCKS=blocks,
                num_warps=8,
                enable_fp_fusion=False,
            ),
            prepare_triton(
                _draft_scores_finish,
                (
                    self.block_max,
                    self.candidates,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.top_k,
                    state.parameters,
                    self.maximum,
                    self.valid,
                    self.packed_top_k,
                    self.packed_top_p,
                    self.candidates.stride(0),
                ),
                (batch, 1, 1),
                CAPACITY=state.capacity,
                BATCH=batch,
                V=vocab,
                PREFIX=self.prefix_offset,
                BLOCKS=blocks,
                BLOCK_COUNT=triton.next_power_of_2(blocks),
                RUNNING_STATE=RUNNING,
                num_warps=1,
            ),
        )
        if self.source_logits is not None:
            bias = self.source_logits if self.source_bias is None else self.source_bias
            self._candidate_kernels = (
                prepare_triton(
                    _draft_score_candidates,
                    (
                        self.source_logits,
                        bias,
                        state.histogram,
                        self.candidates,
                        self.slots,
                        state.parameters,
                        state.grammar_mask,
                        state.grammar_enabled,
                        state.top_k,
                        self.probabilities,
                        self.proposal_candidates,
                        self.block_max,
                        state.histogram.stride(0),
                        state.grammar_mask.stride(0),
                        self.candidates.stride(0),
                        self.source_logits.stride(0),
                        bias.stride(0),
                    ),
                    (batch, blocks, 1),
                    ADD_BIAS=self.source_bias is not None,
                    CAPACITY=state.capacity,
                    V=vocab,
                    PREFIX=self.prefix_offset,
                    BLOCK=BLOCK,
                    BLOCKS=blocks,
                    K=DRAFT_CANDIDATES,
                    num_warps=8,
                    enable_fp_fusion=False,
                ),
                self._score_kernels[1],
            )
        self._prepared = True
        self.prepare_scores()
        if self._candidate_kernels is not None:
            for kernel in self._candidate_kernels:
                kernel()
        self.proposal.prepare(candidates_prepared=self._candidate_kernels is not None)

    def prepare_scores(self):
        """Compute one-position scores in two kernels without materializing penalty counts."""
        if self.source_logits is not None:
            self.logits[:, 0].copy_(self.source_logits.float())
            if self.source_bias is not None:
                self.logits[:, 0].add_(self.source_bias)
        for kernel in self._score_kernels:
            kernel()

    def release_scratch(self):
        scratch = {id(getattr(self, name)): name for name in self.layout if name != "valid"}
        scratch[id(self.logits)] = "logits"
        if self.source_logits is not None:
            scratch[id(self.source_logits)] = "source_logits"
        if self.source_shortlist_scores is not None:
            scratch[id(self.source_shortlist_scores)] = "shortlist_scores"
        if self.proposal._shortlist_args is not None:
            scratch[id(self.proposal._shortlist_args[1])] = "shortlist_ids"
        kernels = (
            *self._score_kernels,
            *(self._candidate_kernels or ()),
            *((self._shortlist_score_kernel,) if self._shortlist_score_kernel is not None else ()),
            *self.proposal._kernels,
        )
        seen = set()
        for kernel in kernels:
            if id(kernel) in seen:
                continue
            seen.add(id(kernel))
            kernel.scratch_slots = tuple(
                (index, scratch[id(value)]) for index, value in enumerate(kernel.args) if id(value) in scratch
            )
            slots = {index for index, _ in kernel.scratch_slots}
            kernel.args = tuple(None if index in slots else value for index, value in enumerate(kernel.args))
        self._runtime_shortlist = self.proposal._shortlist_args is not None
        self._write_dense = self.proposal._write_dense
        self.proposal._block_args = None
        self.proposal._select_args = None
        self.proposal._shortlist_args = None
        self.proposal._candidate_source = None
        self.proposal.candidates = None
        self.proposal.selected = None
        for name in self.layout:
            if name != "valid":
                setattr(self, name, None)
        self.normalization.output = None
        self.normalization.valid = None
        self.logits = None
        self.source_logits = None
        self.source_shortlist_scores = None

    def functional(self, *, session=None, dynamic_inputs=False):
        del session
        if getattr(self, "_functional", False):
            return self
        if not self._prepared:
            raise RuntimeError("draft proposal requires prepare() before functional conversion")
        has_support = self.proposal._support is not None
        if not hasattr(self, "_runtime_shortlist"):
            self.release_scratch()

        def runtime_slots(kernel, slots):
            bindings = dict(kernel.scratch_slots)
            bindings.update(slots)
            kernel.scratch_slots = tuple(sorted(bindings.items()))
            kernel.args = tuple(None if index in bindings else value for index, value in enumerate(kernel.args))

        if self._score_kernels:
            runtime_slots(self._score_kernels[0], {2: "candidates"})
            runtime_slots(self._score_kernels[1], {1: "candidates", 10: "valid"})
        if self._shortlist_score_kernel is not None:
            runtime_slots(
                self._shortlist_score_kernel,
                {
                    0: "shortlist_scores",
                    1: "shortlist_ids",
                    3: "candidates",
                    14: "maximum",
                    15: "valid",
                    16: "packed_top_k",
                    17: "packed_top_p",
                },
            )
        if self._candidate_kernels is not None:
            runtime_slots(
                self._candidate_kernels[0],
                {
                    1: "source_bias" if self.source_bias is not None else "source_logits",
                    3: "candidates",
                },
            )
        if dynamic_inputs:
            if self._score_kernels:
                runtime_slots(self._score_kernels[0], {3: "slots"})
                runtime_slots(self._score_kernels[1], {2: "slots", 3: "generations", 4: "live_rows"})
            if self._shortlist_score_kernel is not None:
                runtime_slots(self._shortlist_score_kernel, {4: "slots", 5: "generations", 6: "live_rows"})
            runtime_slots(self.proposal._kernels[-1], {7: "slots"})
            if self._candidate_kernels is not None:
                runtime_slots(self._candidate_kernels[0], {4: "slots"})
            self.slots = self.generations = self.live_rows = None
        self.source_bias = None
        select_slots = {3: "valid", 8: "seed", 9: "offset", 10: "sampled"}
        if not self._write_dense:
            select_slots[2] = "maximum"
        runtime_slots(self.proposal._kernels[-1], select_slots)
        if has_support:
            runtime_slots(self.proposal._kernels[-1], {16: "support_ids", 17: "support_probabilities"})
        if self._shortlist_score_kernel is not None:
            keep = {"maximum", "valid", "packed_top_k", "packed_top_p", "proposal_selected", "shortlist_candidates"}
            if self._write_dense:
                keep.add("probabilities")
            self.layout = {name: spec for name, spec in self.layout.items() if name in keep}
        self._has_support = has_support
        self.proposal._support = None
        self.sampled = self.valid = self.candidates = None
        self.rows = self.columns = None
        self.normalization.functional()
        self._functional = True
        return self

    def run(
        self,
        scratch,
        logits=None,
        *,
        source_logits=None,
        source_bias=None,
        shortlist_scores=None,
        shortlist_ids=None,
        candidates=None,
        seed=None,
        offset=None,
        sampled=None,
        slots=None,
        generations=None,
        live_rows=None,
    ):
        if not self._prepared:
            raise RuntimeError("draft proposal requires prepare() before capture")

        functional = getattr(self, "_functional", False)
        source_bias = self.source_bias if source_bias is None else source_bias
        slots = self.slots if slots is None else slots
        generations = self.generations if generations is None else generations
        live_rows = self.live_rows if live_rows is None else live_rows
        runtime = dict(
            logits=logits,
            source_logits=source_logits,
            source_bias=source_bias,
            shortlist_scores=shortlist_scores,
            shortlist_ids=shortlist_ids,
            candidates=candidates,
            seed=seed,
            offset=offset,
            sampled=sampled,
            slots=slots,
            generations=generations,
            live_rows=live_rows,
        )
        if functional and self._has_support:
            scratch = dict(scratch)
            ref = shortlist_scores if logits is None else logits
            batch = ref.shape[0]
            if "support_ids" not in scratch:
                scratch["support_ids"] = torch.empty((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=ref.device)
            if "support_probabilities" not in scratch:
                scratch["support_probabilities"] = torch.empty(
                    (batch, DRAFT_CANDIDATES), dtype=torch.float32, device=ref.device
                )

        def launch(kernel):
            args = list(kernel.args)
            for index, name in kernel.scratch_slots:
                args[index] = runtime[name] if name in runtime else scratch[name]
            if functional:
                if self._shortlist_score_kernel is not None and kernel is self._shortlist_score_kernel:
                    args[20] = candidates.stride(0)
                    args[21] = shortlist_scores.stride(0)
                    args[22] = shortlist_ids.stride(0)
                elif self._score_kernels and kernel is self._score_kernels[0]:
                    args[11] = candidates.stride(0)
                elif self._score_kernels and kernel is self._score_kernels[1]:
                    args[13] = candidates.stride(0)
                elif self._candidate_kernels is not None and kernel is self._candidate_kernels[0]:
                    args[14] = candidates.stride(0)
                    args[15] = source_logits.stride(0)
                    args[16] = (source_logits if source_bias is None else source_bias).stride(0)
                elif (
                    self._runtime_shortlist
                    and self._shortlist_score_kernel is None
                    and kernel is self.proposal._kernels[0]
                ):
                    args[3] = shortlist_ids.stride(0)
            launch_triton(kernel.kernel, kernel.compiled, tuple(args), kernel.grid, **kernel.options)

        if self._shortlist_score_kernel is not None:
            launch(self._shortlist_score_kernel)
        elif self._candidate_kernels is None:
            if source_logits is not None:
                logits[:, 0].copy_(source_logits.float())
                if source_bias is not None:
                    logits[:, 0].add_(source_bias)
            for kernel in self._score_kernels:
                launch(kernel)
        else:
            for kernel in self._candidate_kernels:
                launch(kernel)
        if self._runtime_shortlist and self._write_dense:
            scratch["probabilities"].zero_()
        for kernel in self.proposal._kernels:
            launch(kernel)
        return scratch.get("probabilities")

    def __call__(self):
        if not self._prepared:
            raise RuntimeError("draft proposal requires prepare() before capture")
        if self._shortlist_score_kernel is not None:
            self._shortlist_score_kernel()
        elif self._candidate_kernels is None:
            self.prepare_scores()
        else:
            for kernel in self._candidate_kernels:
                kernel()
        self.proposal()
        return self.probabilities


def draft_block_layout(batch: int, depth: int, *, support_width: int = DRAFT_CANDIDATES, compact: bool = False):
    """Return tensor shapes and dtypes for multi-step draft walk outputs."""
    lead = (batch, depth) if compact else (depth, batch)
    return dict(
        support_ids=((*lead, support_width), torch.int64),
        support_probabilities=((*lead, support_width), torch.float32),
        sampled=(lead, torch.int64),
        valid=(lead, torch.bool),
    )


def _fused_walk_launch_config(rank_dim: int) -> tuple[int, int]:
    return min(128, max(16, triton.next_power_of_2(rank_dim))), 4


@triton.jit
def _fused_selector_draft_walk(
    PredecessorW,
    SuccessorW,
    Features,
    Unary,
    ShortlistIds,
    InitialPred,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarMask,
    GrammarEnabled,
    Seed,
    BaseOffset,
    Active,
    Limits,
    OutSupportIds,
    OutSupportProbs,
    OutSampled,
    OutValid,
    pred_w_stride,
    succ_w_stride,
    feat_b_stride,
    feat_t_stride,
    unary_b_stride,
    unary_t_stride,
    id_b_stride,
    id_t_stride,
    hist_stride,
    mask_stride,
    PRED_VOCAB: tl.constexpr,
    SUCC_VOCAB: tl.constexpr,
    V: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    DEPTH: tl.constexpr,
    D_PAD: tl.constexpr,
    SUPPORT: tl.constexpr,
    K_PAD: tl.constexpr,
    K_OUT: tl.constexpr,
    RANK_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RUNNING_VAL: tl.constexpr,
    HAS_ACTIVE_LIMITS: tl.constexpr,
    COMPACT_OUT: tl.constexpr,
):
    """Single persistent per-request walk fusing selector scoring and conditional draft sampling."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_VAL,
    )
    row_active = (tl.load(Active + row) != 0) if HAS_ACTIVE_LIMITS else True
    row_limit = tl.load(Limits + row) if HAS_ACTIVE_LIMITS else (DEPTH + 1)

    temperature = tl.load(Params + safe * 6)
    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    grammar_enabled = tl.load(GrammarEnabled + safe) != 0
    raw_top_k = tl.load(TopK + safe)
    top_k = tl.minimum(tl.maximum(tl.where(raw_top_k > 0, raw_top_k, V), 1), 64)
    temp_divisor = tl.where(temperature > 0.0, temperature, 1.0)
    seed = tl.load(Seed + row)
    base_offset = tl.load(BaseOffset + row)

    k_offs = tl.arange(0, K_PAD)
    is_support = k_offs < SUPPORT
    d_offs = tl.arange(0, D_PAD)
    r_offs = tl.arange(0, BLOCK_R)
    prev_token = tl.load(InitialPred + row).to(tl.int64)
    prefix_tokens = tl.full((D_PAD,), -1, dtype=tl.int32)

    for t in range(DEPTH):
        pred_valid = (prev_token >= 0) & (prev_token < PRED_VOCAB)
        safe_pred = tl.minimum(tl.maximum(prev_token, 0), PRED_VOCAB - 1)
        raw_ids = tl.load(
            ShortlistIds + row_i64 * id_b_stride + t * id_t_stride + k_offs, mask=is_support, other=0
        ).to(tl.int64)
        unary_val = tl.load(
            Unary + row_i64 * unary_b_stride + t * unary_t_stride + k_offs, mask=is_support, other=-float("inf")
        ).to(tl.float32)
        cand_in_succ = is_support & pred_valid & (raw_ids >= 0) & (raw_ids < SUCC_VOCAB)
        safe_succ_ids = tl.minimum(tl.maximum(raw_ids, 0), SUCC_VOCAB - 1)

        acc = tl.zeros((K_PAD,), dtype=tl.float32)
        feat_base = row_i64 * feat_b_stride + t * feat_t_stride
        pred_base = safe_pred * pred_w_stride
        for r0 in tl.static_range(0, RANK_DIM, BLOCK_R):
            r_idx = r0 + r_offs
            r_valid = r_idx < RANK_DIM
            p_val = tl.load(
                PredecessorW + pred_base + r_idx, mask=r_valid, other=0, eviction_policy="evict_first"
            ).to(tl.float32)
            f_val = tl.load(Features + feat_base + r_idx, mask=r_valid, other=0).to(tl.float32)
            s_val = tl.load(
                SuccessorW + safe_succ_ids[:, None] * succ_w_stride + r_idx[None, :],
                mask=is_support[:, None] & r_valid[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += tl.sum(s_val * _round_bf16(p_val * f_val).to(tl.float32)[None, :], axis=1)
        score = tl.where(cand_in_succ, unary_val + _round_bf16(acc).to(tl.float32), -float("inf"))

        present = is_support & (raw_ids >= 0) & (raw_ids < V)
        token_i32 = raw_ids.to(tl.int32)
        if not neutral:
            count = tl.load(Histogram + safe * hist_stride + token_i32, mask=present, other=0)
            matches = (
                (token_i32[:, None] == prefix_tokens[None, :])
                & (d_offs[None, :] < t)
                & (prefix_tokens[None, :] >= 0)
                & (prefix_tokens[None, :] < V)
            )
            count += tl.sum(matches.to(tl.int32), axis=1)
            score = tl.where(
                count > 0, tl.where(score > 0.0, tl.math.div_rn(score, repetition), score * repetition), score
            )
            score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
        score = tl.math.div_rn(score, temp_divisor)
        if grammar_enabled:
            word = tl.load(GrammarMask + safe * mask_stride + token_i32 // 32, mask=present, other=0)
            score = tl.where(((word >> (token_i32 % 32)) & 1) != 0, score, -float("inf"))

        has_nan = tl.max((present & (score != score)).to(tl.int32), axis=0)
        max_pre = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(present, score, -float("inf")), axis=0))
        valid_pre = live & (max_pre == max_pre) & (tl.abs(max_pre) < float("inf"))

        keys = tl.where(
            present,
            (_orderable(score).to(tl.int64) << 32) | (2147483647 - token_i32).to(tl.int64),
            tl.full((K_PAD,), -9223372036854775808, dtype=tl.int64),
        )
        sorted_keys = tl.sort(keys, descending=True)
        s_ordered = (sorted_keys >> 32).to(tl.int32)
        s_scores = tl.where(s_ordered < 0, s_ordered ^ 2147483647, s_ordered).to(tl.float32, bitcast=True)
        s_tokens = 2147483647 - (sorted_keys & 2147483647).to(tl.int32)
        s_present = sorted_keys != -9223372036854775808
        s_finite = s_present & (s_scores == s_scores) & (s_scores != float("inf")) & (s_scores != -float("inf"))

        pivot = tl.max(tl.where((k_offs == top_k - 1) & s_present, s_scores, -float("inf")), axis=0)
        kept = s_finite & (s_scores >= pivot)
        max_kept = tl.max(tl.where(kept, s_scores, -float("inf")), axis=0)
        weights = tl.where(kept, tl.exp(s_scores - max_kept), 0.0)
        probs = weights / tl.sum(weights, axis=0)
        before_prob = tl.cumsum(probs, axis=0) - probs
        cutoff = tl.min(tl.where(kept & (before_prob < top_p), probs, float("inf")), axis=0)
        kept &= probs >= cutoff
        probs = tl.where(kept, probs, 0.0)
        probs = probs / tl.sum(probs, axis=0)
        kept &= (probs > 0.0) & (probs >= tl.max(probs, axis=0) * min_p)
        probs = tl.where(kept, probs, 0.0)
        mass = tl.sum(probs, axis=0)
        valid = valid_pre & (mass > 0.0) & (mass == mass) & (mass != float("inf"))
        probs = probs / tl.where(mass > 0.0, mass, 1.0)

        step_offset = ((base_offset + (4 * t).to(tl.int64)) & tl.full((), 4294967295, dtype=tl.int64)).to(tl.uint32)
        uniform = tl.rand(seed, step_offset)
        cumulative = tl.cumsum(probs, axis=0)
        last_kept = tl.max(tl.where(kept, k_offs, 0), axis=0)
        chosen = tl.minimum(tl.sum(((cumulative <= uniform) & kept).to(tl.int32), axis=0), last_kept)
        sampled_token = tl.sum(tl.where(k_offs == chosen, s_tokens, 0), axis=0)
        sampled = tl.where(valid, sampled_token, 0)

        step_idx = (row_i64 * DEPTH + t) if COMPACT_OUT else (t * BATCH + row_i64)
        sup_base = step_idx * K_OUT
        sup_ids = tl.where(valid & kept, s_tokens, 0).to(tl.int64)
        if COMPACT_OUT:
            sup_probs = tl.where(valid, tl.where(kept, probs, 0.0), tl.where(k_offs == 0, 1.0, 0.0))
        else:
            zero_prob = tl.sum(tl.where(kept & (s_tokens == 0), probs, 0.0), axis=0)
            pad_prob = tl.where(valid, zero_prob, 1.0)
            sup_probs = tl.where(valid, tl.where(kept, probs, zero_prob), 1.0)
            if K_OUT > K_PAD:
                for tail in tl.static_range(K_PAD, K_OUT, K_PAD):
                    tl.store(OutSupportIds + sup_base + tail + k_offs, tl.zeros((K_PAD,), dtype=tl.int64))
                    tl.store(OutSupportProbs + sup_base + tail + k_offs, tl.full((K_PAD,), pad_prob, dtype=tl.float32))
        tl.store(OutSupportIds + sup_base + k_offs, sup_ids, mask=k_offs < K_OUT)
        tl.store(OutSupportProbs + sup_base + k_offs, sup_probs, mask=k_offs < K_OUT)
        tl.store(OutSampled + step_idx, sampled.to(tl.int64))
        tl.store(OutValid + step_idx, (valid & row_active & (t < row_limit - 1)) if HAS_ACTIVE_LIMITS else valid)

        prev_token = sampled.to(tl.int64)
        prefix_tokens = tl.where(d_offs == t, sampled, prefix_tokens)


def _tensor_ok(tensor, device, shape, dtypes, *, contig=True) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype in dtypes
        and (shape is None or tensor.shape == shape)
        and (tensor.is_contiguous() if contig else (tensor.ndim > 0 and tensor.stride(-1) == 1))
    )


def _selector_and_requests_ok(weights, requests) -> tuple[torch.device, int] | None:
    if not isinstance(weights, dict) or "predecessor" not in weights or "successor" not in weights:
        return None
    pred_w, succ_w = weights["predecessor"], weights["successor"]
    if (
        not isinstance(pred_w, torch.Tensor)
        or not pred_w.is_cuda
        or not _tensor_ok(pred_w, pred_w.device, None, (torch.bfloat16,), contig=False)
        or not _tensor_ok(succ_w, pred_w.device, None, (torch.bfloat16,), contig=False)
        or pred_w.ndim != 2
        or succ_w.ndim != 2
        or pred_w.shape[0] <= 0
        or succ_w.shape[0] <= 0
        or pred_w.shape[1] <= 0
        or pred_w.shape[1] != succ_w.shape[1]
    ):
        return None
    device = pred_w.device
    vocab = getattr(requests, "vocab_size", 0)
    cap = getattr(requests, "capacity", 0)
    if not 0 < vocab < 2**31 or cap <= 0:
        return None
    int_t = (torch.int32, torch.int64)
    req_checks = (
        (requests.histogram, (cap, vocab), (torch.int32,), False),
        (requests.grammar_mask, (cap, triton.cdiv(vocab, 32)), (torch.int32,), False),
        (requests.parameters, (cap, 6), (torch.float32,), True),
        (requests.generation, (cap,), int_t, True),
        (requests.status, (cap,), int_t, True),
        (requests.top_k, (cap,), int_t, True),
        (requests.grammar_enabled, (cap,), (torch.bool, torch.uint8, *int_t), True),
    )
    if not all(_tensor_ok(t, device, sh, dt, contig=cg) for t, sh, dt, cg in req_checks):
        return None
    return device, pred_w.shape[1]


def can_prepare_fused_selector_walk(selector, batch: int, depth: int, requests) -> bool:
    """Return True when ``selector`` and ``requests`` satisfy the compact fused draft-walk contract."""
    support = getattr(selector, "top_k", 0)
    if not (
        1 <= batch <= _MAX_FUSED_WALK_BATCH
        and 1 <= depth <= _MAX_FUSED_WALK_DEPTH
        and 1 <= support <= _MAX_FUSED_WALK_SUPPORT
    ):
        return False
    if getattr(selector, "post_softcap", None) is not None:
        return False
    weights = getattr(selector, "weights", None)
    checked = _selector_and_requests_ok(weights, requests)
    if checked is None:
        return False
    valid_vocab = getattr(selector, "valid_vocabulary", None)
    if valid_vocab is not None and (type(valid_vocab) is not int or valid_vocab <= 0):
        return False
    proj = weights.get("projection")
    return (
        isinstance(proj, torch.Tensor)
        and proj.ndim == 2
        and _tensor_ok(proj, checked[0], (checked[1], proj.shape[1]), (torch.bfloat16,), contig=False)
    )


def can_fused_selector_draft_walk(
    weights,
    features,
    unary,
    shortlist_ids,
    initial_pred,
    requests,
    slots,
    generations,
    live_rows,
    seed,
    base_offset,
    block_state,
    *,
    active=None,
    limits=None,
    compact: bool = False,
    post_softcap=None,
    valid_vocabulary=None,
) -> bool:
    if post_softcap is not None:
        return False
    checked = _selector_and_requests_ok(weights, requests)
    if checked is None or block_state is None or (active is None) != (limits is None):
        return False
    if valid_vocabulary is not None and (type(valid_vocabulary) is not int or valid_vocabulary <= 0):
        return False
    if compact and (active is None or limits is None):
        return False
    device, rank_dim = checked
    if (
        not _tensor_ok(features, device, None, (torch.bfloat16,), contig=False)
        or not _tensor_ok(unary, device, None, (torch.float32, torch.bfloat16), contig=False)
        or not _tensor_ok(shortlist_ids, device, None, (torch.int64,), contig=False)
        or features.ndim != 3
        or unary.ndim != 3
        or shortlist_ids.ndim != 3
    ):
        return False
    batch, depth, feat_rank = features.shape
    support = unary.shape[2]
    if (
        feat_rank != rank_dim
        or unary.shape[:2] != (batch, depth)
        or shortlist_ids.shape != (batch, depth, support)
        or not (
            1 <= batch <= _MAX_FUSED_WALK_BATCH
            and 1 <= depth <= _MAX_FUSED_WALK_DEPTH
            and 1 <= support <= _MAX_FUSED_WALK_SUPPORT
        )
    ):
        return False
    int_t = (torch.int32, torch.int64)
    step_checks = [
        (initial_pred, (batch,), (torch.int64,)),
        (slots, (batch,), int_t),
        (generations, (batch,), (requests.generation.dtype,)),
        (live_rows, (1,), int_t),
        (seed, (batch,), (torch.int64,)),
        (base_offset, (batch,), (torch.int64,)),
    ]
    if active is not None:
        step_checks.extend([(active, (batch,), (torch.bool,)), (limits, (batch,), int_t)])
    if any(not _tensor_ok(t, device, sh, dt) for t, sh, dt in step_checks):
        return False
    expected = draft_block_layout(
        batch, depth, support_width=support if compact else DRAFT_CANDIDATES, compact=compact
    )
    return all(
        key in block_state and _tensor_ok(block_state[key], device, sh, (dt,))
        for key, (sh, dt) in expected.items()
    )


def fused_selector_draft_walk(
    weights,
    features,
    unary,
    shortlist_ids,
    initial_pred,
    requests,
    slots,
    generations,
    live_rows,
    seed,
    base_offset,
    block_state,
    *,
    active=None,
    limits=None,
    compact: bool = False,
    valid_vocabulary: int | None = None,
) -> None:
    """Execute the full sequential selector-scoring and conditional sampling walk in one launch."""
    if valid_vocabulary is not None and (type(valid_vocabulary) is not int or valid_vocabulary <= 0):
        raise ValueError("valid_vocabulary must be a positive integer")
    pred_w, succ_w = weights["predecessor"], weights["successor"]
    succ_limit = succ_w.shape[0] if valid_vocabulary is None else min(succ_w.shape[0], valid_vocabulary)
    batch, depth, rank_dim = features.shape
    support = unary.shape[2]
    batch_pad = max(2, triton.next_power_of_2(batch))
    d_pad = max(2, triton.next_power_of_2(depth))
    k_pad = max(2, triton.next_power_of_2(support))
    k_out = support if compact else DRAFT_CANDIDATES
    has_active_limits = active is not None and limits is not None
    if compact and not has_active_limits:
        raise ValueError("compact fused selector draft walk requires active and limits tensors")
    block_r, num_warps = _fused_walk_launch_config(rank_dim)
    torch.library.wrap_triton(_fused_selector_draft_walk)[(batch,)](
        pred_w,
        succ_w,
        features,
        unary,
        shortlist_ids,
        initial_pred,
        requests.histogram,
        slots,
        generations,
        live_rows,
        requests.generation,
        requests.status,
        requests.top_k,
        requests.parameters,
        requests.grammar_mask,
        requests.grammar_enabled,
        seed,
        base_offset,
        active if has_active_limits else requests.grammar_enabled,
        limits if has_active_limits else slots,
        block_state["support_ids"],
        block_state["support_probabilities"],
        block_state["sampled"],
        block_state["valid"],
        pred_w.stride(0),
        succ_w.stride(0),
        features.stride(0),
        features.stride(1),
        unary.stride(0),
        unary.stride(1),
        shortlist_ids.stride(0),
        shortlist_ids.stride(1),
        requests.histogram.stride(0),
        requests.grammar_mask.stride(0),
        pred_w.shape[0],
        succ_limit,
        int(requests.vocab_size),
        int(requests.capacity),
        batch,
        batch_pad,
        depth,
        d_pad,
        support,
        k_pad,
        k_out,
        rank_dim,
        block_r,
        RUNNING,
        has_active_limits,
        compact,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )


@triton.jit
def _fused_lattice_draft_walk(
    Scores,
    ShortlistIds,
    InitialPred,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarMask,
    GrammarEnabled,
    Seed,
    BaseOffset,
    Active,
    Limits,
    OutSupportIds,
    OutSupportProbs,
    OutSampled,
    OutValid,
    scores_b_stride,
    scores_t_stride,
    scores_p_stride,
    id_b_stride,
    id_t_stride,
    hist_stride,
    mask_stride,
    V: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    DEPTH: tl.constexpr,
    D_PAD: tl.constexpr,
    SUPPORT: tl.constexpr,
    K_PAD: tl.constexpr,
    K_OUT: tl.constexpr,
    RUNNING_VAL: tl.constexpr,
    HAS_ACTIVE_LIMITS: tl.constexpr,
    COMPACT_OUT: tl.constexpr,
):
    """Single per-request walk over a precomputed ``[B, D, K, K]`` transition lattice."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_VAL,
    )
    row_active = (tl.load(Active + row) != 0) if HAS_ACTIVE_LIMITS else True
    row_limit = tl.load(Limits + row) if HAS_ACTIVE_LIMITS else (DEPTH + 1)

    temperature = tl.load(Params + safe * 6)
    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    grammar_enabled = tl.load(GrammarEnabled + safe) != 0
    raw_top_k = tl.load(TopK + safe)
    top_k = tl.minimum(tl.maximum(tl.where(raw_top_k > 0, raw_top_k, V), 1), 64)
    temp_divisor = tl.where(temperature > 0.0, temperature, 1.0)
    seed = tl.load(Seed + row)
    base_offset = tl.load(BaseOffset + row)

    k_offs = tl.arange(0, K_PAD)
    is_support = k_offs < SUPPORT
    d_offs = tl.arange(0, D_PAD)
    prev_token = tl.load(InitialPred + row).to(tl.int64)
    prev_ids = tl.zeros((K_PAD,), dtype=tl.int64)
    prefix_tokens = tl.full((D_PAD,), -1, dtype=tl.int32)

    for t in range(DEPTH):
        raw_ids = tl.load(
            ShortlistIds + row_i64 * id_b_stride + t * id_t_stride + k_offs,
            mask=is_support,
            other=0,
        ).to(tl.int64)
        if t == 0:
            prev_idx = tl.full((), 0, dtype=tl.int32)
        else:
            prev_idx = tl.argmax((is_support & (prev_ids == prev_token)).to(tl.int32), axis=0, tie_break_left=True)
        score = tl.load(
            Scores + row_i64 * scores_b_stride + t * scores_t_stride + prev_idx.to(tl.int64) * scores_p_stride + k_offs,
            mask=is_support,
            other=-float("inf"),
        ).to(tl.float32)

        present = is_support & (raw_ids >= 0) & (raw_ids < V)
        token_i32 = raw_ids.to(tl.int32)
        if not neutral:
            count = tl.load(Histogram + safe * hist_stride + token_i32, mask=present, other=0)
            matches = (
                (token_i32[:, None] == prefix_tokens[None, :])
                & (d_offs[None, :] < t)
                & (prefix_tokens[None, :] >= 0)
                & (prefix_tokens[None, :] < V)
            )
            count += tl.sum(matches.to(tl.int32), axis=1)
            score = tl.where(
                count > 0, tl.where(score > 0.0, tl.math.div_rn(score, repetition), score * repetition), score
            )
            score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
        score = tl.math.div_rn(score, temp_divisor)
        if grammar_enabled:
            word = tl.load(GrammarMask + safe * mask_stride + token_i32 // 32, mask=present, other=0)
            score = tl.where(((word >> (token_i32 % 32)) & 1) != 0, score, -float("inf"))

        has_nan = tl.max((present & (score != score)).to(tl.int32), axis=0)
        max_pre = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(present, score, -float("inf")), axis=0))
        valid_pre = live & (max_pre == max_pre) & (tl.abs(max_pre) < float("inf"))

        keys = tl.where(
            present,
            (_orderable(score).to(tl.int64) << 32) | (2147483647 - token_i32).to(tl.int64),
            tl.full((K_PAD,), -9223372036854775808, dtype=tl.int64),
        )
        sorted_keys = tl.sort(keys, descending=True)
        s_ordered = (sorted_keys >> 32).to(tl.int32)
        s_scores = tl.where(s_ordered < 0, s_ordered ^ 2147483647, s_ordered).to(tl.float32, bitcast=True)
        s_tokens = 2147483647 - (sorted_keys & 2147483647).to(tl.int32)
        s_present = sorted_keys != -9223372036854775808
        s_finite = s_present & (s_scores == s_scores) & (s_scores != float("inf")) & (s_scores != -float("inf"))

        pivot = tl.max(tl.where((k_offs == top_k - 1) & s_present, s_scores, -float("inf")), axis=0)
        kept = s_finite & (s_scores >= pivot)
        max_kept = tl.max(tl.where(kept, s_scores, -float("inf")), axis=0)
        weights = tl.where(kept, tl.exp(s_scores - max_kept), 0.0)
        probs = weights / tl.sum(weights, axis=0)
        before_prob = tl.cumsum(probs, axis=0) - probs
        cutoff = tl.min(tl.where(kept & (before_prob < top_p), probs, float("inf")), axis=0)
        kept &= probs >= cutoff
        probs = tl.where(kept, probs, 0.0)
        probs = probs / tl.sum(probs, axis=0)
        kept &= (probs > 0.0) & (probs >= tl.max(probs, axis=0) * min_p)
        probs = tl.where(kept, probs, 0.0)
        mass = tl.sum(probs, axis=0)
        valid = valid_pre & (mass > 0.0) & (mass == mass) & (mass != float("inf"))
        probs = probs / tl.where(mass > 0.0, mass, 1.0)

        step_offset = ((base_offset + (4 * t).to(tl.int64)) & tl.full((), 4294967295, dtype=tl.int64)).to(tl.uint32)
        uniform = tl.rand(seed, step_offset)
        cumulative = tl.cumsum(probs, axis=0)
        last_kept = tl.max(tl.where(kept, k_offs, 0), axis=0)
        chosen = tl.minimum(tl.sum(((cumulative <= uniform) & kept).to(tl.int32), axis=0), last_kept)
        sampled_token = tl.sum(tl.where(k_offs == chosen, s_tokens, 0), axis=0)
        sampled = tl.where(valid, sampled_token, 0)

        step_idx = (row_i64 * DEPTH + t) if COMPACT_OUT else (t * BATCH + row_i64)
        sup_base = step_idx * K_OUT
        sup_ids = tl.where(valid & kept, s_tokens, 0).to(tl.int64)
        if COMPACT_OUT:
            sup_probs = tl.where(valid, tl.where(kept, probs, 0.0), tl.where(k_offs == 0, 1.0, 0.0))
        else:
            zero_prob = tl.sum(tl.where(kept & (s_tokens == 0), probs, 0.0), axis=0)
            pad_prob = tl.where(valid, zero_prob, 1.0)
            sup_probs = tl.where(valid, tl.where(kept, probs, zero_prob), 1.0)
            if K_OUT > K_PAD:
                for tail in tl.static_range(K_PAD, K_OUT, K_PAD):
                    tl.store(OutSupportIds + sup_base + tail + k_offs, tl.zeros((K_PAD,), dtype=tl.int64))
                    tl.store(OutSupportProbs + sup_base + tail + k_offs, tl.full((K_PAD,), pad_prob, dtype=tl.float32))
        tl.store(OutSupportIds + sup_base + k_offs, sup_ids, mask=k_offs < K_OUT)
        tl.store(OutSupportProbs + sup_base + k_offs, sup_probs, mask=k_offs < K_OUT)
        tl.store(OutSampled + step_idx, sampled.to(tl.int64))
        tl.store(OutValid + step_idx, (valid & row_active & (t < row_limit - 1)) if HAS_ACTIVE_LIMITS else valid)

        prev_ids = raw_ids
        prev_token = sampled.to(tl.int64)
        prefix_tokens = tl.where(d_offs == t, sampled, prefix_tokens)


def can_fused_lattice_draft_walk(
    scores,
    shortlist_ids,
    initial_pred,
    requests,
    slots,
    generations,
    live_rows,
    seed,
    base_offset,
    block_state,
    *,
    active=None,
    limits=None,
    compact: bool = False,
) -> bool:
    """Return True when a ``[B, D, K, K]`` transition lattice satisfies the fused walk contract."""
    if not isinstance(scores, torch.Tensor) or not scores.is_cuda or scores.ndim != 4:
        return False
    device = scores.device
    vocab = getattr(requests, "vocab_size", 0)
    cap = getattr(requests, "capacity", 0)
    if not 0 < vocab < 2**31 or cap <= 0 or block_state is None or (active is None) != (limits is None):
        return False
    if compact and (active is None or limits is None):
        return False
    batch, depth, prev_k, support = scores.shape
    if (
        prev_k != support
        or not (
            1 <= batch <= _MAX_FUSED_WALK_BATCH
            and 1 <= depth <= _MAX_FUSED_WALK_DEPTH
            and 1 <= support <= _MAX_FUSED_WALK_SUPPORT
        )
        or not _tensor_ok(scores, device, None, (torch.float32, torch.bfloat16), contig=False)
        or not _tensor_ok(shortlist_ids, device, (batch, depth, support), (torch.int64,), contig=False)
    ):
        return False
    int_t = (torch.int32, torch.int64)
    checks = [
        (requests.histogram, (cap, vocab), (torch.int32,), False),
        (requests.grammar_mask, (cap, triton.cdiv(vocab, 32)), (torch.int32,), False),
        (requests.parameters, (cap, 6), (torch.float32,), True),
        (requests.generation, (cap,), int_t, True),
        (requests.status, (cap,), int_t, True),
        (requests.top_k, (cap,), int_t, True),
        (requests.grammar_enabled, (cap,), (torch.bool, torch.uint8, *int_t), True),
        (initial_pred, (batch,), (torch.int64,), True),
        (slots, (batch,), int_t, True),
        (generations, (batch,), (requests.generation.dtype,), True),
        (live_rows, (1,), int_t, True),
        (seed, (batch,), (torch.int64,), True),
        (base_offset, (batch,), (torch.int64,), True),
    ]
    if active is not None:
        checks.extend([(active, (batch,), (torch.bool,), True), (limits, (batch,), int_t, True)])
    if any(not _tensor_ok(t, device, sh, dt, contig=cg) for t, sh, dt, cg in checks):
        return False
    expected = draft_block_layout(
        batch, depth, support_width=support if compact else DRAFT_CANDIDATES, compact=compact
    )
    return all(
        key in block_state and _tensor_ok(block_state[key], device, sh, (dt,))
        for key, (sh, dt) in expected.items()
    )


def fused_lattice_draft_walk(
    scores,
    shortlist_ids,
    initial_pred,
    requests,
    slots,
    generations,
    live_rows,
    seed,
    base_offset,
    block_state,
    *,
    active=None,
    limits=None,
    compact: bool = False,
) -> None:
    """Execute a full sequential transition-lattice sampling walk in one kernel launch."""
    batch, depth, _, support = scores.shape
    batch_pad = max(2, triton.next_power_of_2(batch))
    d_pad = max(2, triton.next_power_of_2(depth))
    k_pad = max(2, triton.next_power_of_2(support))
    k_out = support if compact else DRAFT_CANDIDATES
    has_active_limits = active is not None and limits is not None
    if compact and not has_active_limits:
        raise ValueError("compact fused lattice draft walk requires active and limits tensors")
    torch.library.wrap_triton(_fused_lattice_draft_walk)[(batch,)](
        scores,
        shortlist_ids,
        initial_pred,
        requests.histogram,
        slots,
        generations,
        live_rows,
        requests.generation,
        requests.status,
        requests.top_k,
        requests.parameters,
        requests.grammar_mask,
        requests.grammar_enabled,
        seed,
        base_offset,
        active if has_active_limits else requests.grammar_enabled,
        limits if has_active_limits else slots,
        block_state["support_ids"],
        block_state["support_probabilities"],
        block_state["sampled"],
        block_state["valid"],
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        shortlist_ids.stride(0),
        shortlist_ids.stride(1),
        requests.histogram.stride(0),
        requests.grammar_mask.stride(0),
        int(requests.vocab_size),
        int(requests.capacity),
        batch,
        batch_pad,
        depth,
        d_pad,
        support,
        k_pad,
        k_out,
        RUNNING,
        has_active_limits,
        compact,
        num_warps=2,
        enable_fp_fusion=False,
    )


__all__ = [
    "BLOCK",
    "DRAFT_CANDIDATES",
    "PreparedDraftDistribution",
    "PreparedDraftProposal",
    "can_fused_lattice_draft_walk",
    "can_fused_selector_draft_walk",
    "can_prepare_fused_selector_walk",
    "draft_block_layout",
    "fused_lattice_draft_walk",
    "fused_selector_draft_walk",
]
