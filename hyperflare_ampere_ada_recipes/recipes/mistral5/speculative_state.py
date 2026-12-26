# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Short-convolution speculative rollback state for Mistral 5's 32 Gated DeltaProduct layers.

``ConvSpeculativeState`` snapshots 32-layer causal short-conv history
(``[32, max_seqs, 3, conv_dim]`` BF16) before speculative verification and
executes single-launch rollback/commit for every ``accepted_len in [0, max_width]``
with zero host syncs and zero dynamic allocations. Supports both standard
3-column conv caches (``[slots, 3, C]`` or ``[slots, C, 3]`` via recorded
pre-conv verify inputs) and extended speculative-tail caches
(``[slots, C, 3 + max_spec]``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton

MAX_VERIFY_WIDTH = 4
MTP_DEPTH = 3
GDP_CONV_KERNEL_SIZE = 4
GDP_CONV_STATE_LEN = 3
GDP_NUM_HOUSEHOLDER = 3
GDP_KEY_HEAD_DIM = 128
GDP_VALUE_HEAD_DIM = 64


# ---------------------------------------------------------------------------
# Triton kernels for 32-layer short-conv snapshot, verify, and rollback/commit
# ---------------------------------------------------------------------------


@triton.jit
def _snapshot_conv_history_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    source_slots_ptr,
    num_seqs_ptr,
    snapshot_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Snapshot pre-verify causal short-conv history across all GDP layers in one launch."""
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    slot = tl.load(source_slots_ptr + row).to(tl.int64)
    invalid = (slot < 0) | (HAS_NULL_SLOT & (slot == NULL_SLOT))
    if invalid:
        return

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    src_base = slot * slot_stride + c * CHAN_STRIDE
    dst_base = layer * snap_layer_stride + row * snap_row_stride + c

    for pos in tl.static_range(STATE_LEN):
        val = tl.load(base_ptr + src_base + pos * POS_STRIDE, mask=c_mask, other=0.0)
        tl.store(snapshot_ptr + dst_base + pos * snap_pos_stride, val, mask=c_mask)


@triton.jit
def _record_conv_verify_inputs_kernel(
    raw_inputs_ptr,
    query_start_loc_ptr,
    num_seqs_ptr,
    verify_inputs_ptr,
    raw_row_stride,
    ver_row_stride,
    ver_step_stride,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Capture packed pre-conv verification inputs into [row, step, conv_dim] staging."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    start = tl.load(query_start_loc_ptr + row).to(tl.int64)
    end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
    length = end - start

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    for step in tl.static_range(MAX_WIDTH):
        active = (step < length) & c_mask
        val = tl.load(raw_inputs_ptr + (start + step) * raw_row_stride + c, mask=active, other=0.0)
        tl.store(verify_inputs_ptr + row * ver_row_stride + step * ver_step_stride + c, val, mask=active)


@triton.jit
def _verify_layer_short_conv_kernel(
    raw_inputs_ptr,
    conv_weight_ptr,
    conv_bias_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    source_slots_ptr,
    state_is_fresh_ptr,
    num_seqs_ptr,
    out_ptr,
    verify_inputs_ptr,
    raw_row_stride,
    out_row_stride,
    state_slot_stride,
    ver_row_stride,
    ver_step_stride,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_FRESH: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    ROUND_BEFORE_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Run causal depthwise conv1d + SiLU for verification without mutating conv_state.

    Records the raw pre-conv verification inputs into ``verify_inputs_ptr`` so
    that the single-launch 32-layer commit kernel can advance or roll back
    ``conv_state`` for any ``accepted_len in [0, MAX_WIDTH]``.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= MAX_SEQS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    start = tl.load(query_start_loc_ptr + row).to(tl.int64)
    end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
    length = end - start
    if length <= 0:
        return

    slot = tl.load(source_slots_ptr + row).to(tl.int64)
    live = (slot >= 0) & ~(HAS_NULL_SLOT & (slot == NULL_SLOT))
    fresh = tl.load(state_is_fresh_ptr + row).to(tl.int1) if HAS_FRESH else False

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    state_base = slot * state_slot_stride + c * CHAN_STRIDE

    # Load pre-verify history [h0, h1, h2].
    h0 = tl.load(conv_state_ptr + state_base + 0 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)
    h1 = tl.load(conv_state_ptr + state_base + 1 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)
    h2 = tl.load(conv_state_ptr + state_base + 2 * POS_STRIDE, mask=live & ~fresh & c_mask, other=0.0).to(tl.float32)

    # Load conv weights [C, 4] and optional bias.
    w0 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_weight_ptr + c * KERNEL_SIZE + 3, mask=c_mask, other=0.0).to(tl.float32)
    bias = tl.load(conv_bias_ptr + c, mask=c_mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    # Stream up to MAX_WIDTH tokens, recording raw pre-conv inputs and computing conv1d + SiLU.
    for step in tl.static_range(MAX_WIDTH):
        in_step = step < length
        x_raw = tl.load(raw_inputs_ptr + (start + step) * raw_row_stride + c, mask=in_step & c_mask, other=0.0)
        tl.store(
            verify_inputs_ptr + row * ver_row_stride + step * ver_step_stride + c,
            x_raw,
            mask=in_step & c_mask,
        )
        x_f32 = x_raw.to(tl.float32)
        acc = h0 * w0 + h1 * w1 + h2 * w2 + x_f32 * w3 + bias
        conv = acc.to(tl.bfloat16).to(tl.float32) if ROUND_BEFORE_SILU else acc
        act = (conv * tl.sigmoid(conv)).to(tl.bfloat16)
        tl.store(
            out_ptr + (start + step) * out_row_stride + c,
            tl.where(live, act, 0.0).to(tl.bfloat16),
            mask=in_step & c_mask,
        )
        h0 = h1
        h1 = h2
        h2 = x_f32


@triton.jit
def _commit_conv_history_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    snapshot_ptr,
    verify_inputs_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    ver_layer_stride,
    ver_row_stride,
    ver_step_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Commit or roll back multi-layer causal short-conv history for accepted_len in [0, MAX_WIDTH].

    Given pre-verify snapshot ``[h0, h1, h2]`` and verify raw inputs
    ``[x0, ..., x_{MAX_WIDTH-1}]``, writes the 3-element window starting at index
    ``k = clamp(accepted_len, 0, MAX_WIDTH)`` of ``[h0, h1, h2, x0, ..., x_{MAX_WIDTH-1}]``
    into ``conv_state[final_slot]`` across all GDP layers in a single launch.
    """
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    dst_slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (dst_slot < 0) | (HAS_NULL_SLOT & (dst_slot == NULL_SLOT)):
        return
    k = tl.load(accepted_lens_ptr + row).to(tl.int32)
    k = tl.minimum(tl.maximum(k, 0), MAX_WIDTH)

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    snap_base = layer * snap_layer_stride + row * snap_row_stride + c
    ver_base = layer * ver_layer_stride + row * ver_row_stride + c

    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    dst_base = dst_slot * slot_stride + c * CHAN_STRIDE

    for out_pos in tl.static_range(STATE_LEN):
        seq_idx = k + out_pos
        from_snap = seq_idx < STATE_LEN
        snap_idx = tl.minimum(seq_idx, STATE_LEN - 1)
        ver_idx = tl.maximum(seq_idx - STATE_LEN, 0)
        s_val = tl.load(snapshot_ptr + snap_base + snap_idx * snap_pos_stride, mask=from_snap & c_mask, other=0.0)
        v_val = tl.load(verify_inputs_ptr + ver_base + ver_idx * ver_step_stride, mask=(~from_snap) & c_mask, other=0.0)
        chosen = tl.where(from_snap, s_val, v_val)
        tl.store(base_ptr + dst_base + out_pos * POS_STRIDE, chosen, mask=c_mask)


@triton.jit
def _rollback_conv_tail_32l_kernel(
    conv_base_addrs_ptr,
    conv_slot_strides_ptr,
    snapshot_ptr,
    source_slots_ptr,
    final_slots_ptr,
    accepted_lens_ptr,
    num_seqs_ptr,
    snap_layer_stride,
    snap_row_stride,
    snap_pos_stride,
    NUM_LAYERS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
    MAX_WIDTH: tl.constexpr,
    CONV_DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    CHAN_STRIDE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Commit/rollback 32 layers of extended ``[slots, C, 3 + max_spec]`` conv caches in one launch.

    After speculative verification writes ``[h1, h2, x0, ..., x_{MAX_WIDTH-1}]`` into
    columns ``0..(2 + max_spec)``, restores ``[h0, h1, h2]`` from ``snapshot`` when
    ``accepted_len == 0`` or shifts columns ``(k - 1) .. (k + 1)`` into ``0..2`` when
    ``accepted_len == k in 1..MAX_WIDTH``.
    """
    lr = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    layer = lr // MAX_SEQS
    row = lr % MAX_SEQS
    if layer >= NUM_LAYERS:
        return
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    if row >= num_seqs:
        return
    src_slot = tl.load(source_slots_ptr + row).to(tl.int64)
    dst_slot = tl.load(final_slots_ptr + row).to(tl.int64)
    if (
        (src_slot < 0)
        | (dst_slot < 0)
        | (HAS_NULL_SLOT & ((src_slot == NULL_SLOT) | (dst_slot == NULL_SLOT)))
    ):
        return
    k = tl.load(accepted_lens_ptr + row).to(tl.int32)
    k = tl.minimum(tl.maximum(k, 0), MAX_WIDTH)
    # In-place k == 1 keeps [h1, h2, x0] already sitting in columns 0..2.
    if (k == 1) & (src_slot == dst_slot):
        return

    c = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM
    base_ptr = tl.load(conv_base_addrs_ptr + layer).to(tl.pointer_type(tl.bfloat16))
    slot_stride = tl.load(conv_slot_strides_ptr + layer).to(tl.int64)
    src_base = src_slot * slot_stride + c * CHAN_STRIDE
    dst_base = dst_slot * slot_stride + c * CHAN_STRIDE
    snap_base = layer * snap_layer_stride + row * snap_row_stride + c

    # Load all three committed columns into registers before writing dst_slot to avoid aliasing.
    is_zero = k == 0
    shift = tl.maximum(k - 1, 0)
    v0 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 0 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 0) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    v1 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 1 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 1) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    v2 = tl.where(
        is_zero,
        tl.load(snapshot_ptr + snap_base + 2 * snap_pos_stride, mask=is_zero & c_mask, other=0.0),
        tl.load(base_ptr + src_base + (shift + 2) * POS_STRIDE, mask=(~is_zero) & c_mask, other=0.0),
    )
    tl.store(base_ptr + dst_base + 0 * POS_STRIDE, v0, mask=c_mask)
    tl.store(base_ptr + dst_base + 1 * POS_STRIDE, v1, mask=c_mask)
    tl.store(base_ptr + dst_base + 2 * POS_STRIDE, v2, mask=c_mask)


# ---------------------------------------------------------------------------
# Speculative short-conv state container
# ---------------------------------------------------------------------------


class ConvSpeculativeState:
    """Multi-layer causal short-conv snapshot and accepted-length rollback/commit state.

    Maintains ``snapshot [num_layers, max_seqs, 3, conv_dim]`` BF16 and
    ``verify_inputs [num_layers, max_seqs, max_width, conv_dim]`` BF16 so all GDP
    layers snapshot and commit/roll back in single CUDA launches with zero host
    syncs across every ``accepted_len in [0, max_width]``.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        max_seqs: int,
        conv_dim: int,
        device: torch.device | str,
        max_width: int = MAX_VERIFY_WIDTH,
        state_len: int = GDP_CONV_STATE_LEN,
        null_state_index: int | None = None,
        allocate_verify_inputs: bool = True,
        snapshot: torch.Tensor | None = None,
    ) -> None:
        if any(type(v) is not int or v <= 0 for v in (num_layers, max_seqs, conv_dim, max_width, state_len)):
            raise ValueError("ConvSpeculativeState dimensions must be positive integers")
        if state_len != GDP_CONV_STATE_LEN:
            raise ValueError(f"Mistral 5 GDP short-conv requires state_len={GDP_CONV_STATE_LEN}, got {state_len}")
        self.num_layers = num_layers
        self.max_seqs = max_seqs
        self.conv_dim = conv_dim
        self.max_width = max_width
        self.state_len = state_len
        self.null_state_index = null_state_index
        self.device = torch.device(device)

        if snapshot is None:
            self.snapshot = torch.zeros(
                (num_layers, max_seqs, state_len, conv_dim), dtype=torch.bfloat16, device=self.device
            )
        else:
            expected_shape = (num_layers, max_seqs, state_len, conv_dim)
            if (
                snapshot.shape != expected_shape
                or snapshot.dtype != torch.bfloat16
                or snapshot.device != self.device
                or snapshot.stride(3) != 1
                or snapshot.stride(2) < conv_dim
                or snapshot.stride(1) < state_len * snapshot.stride(2)
                or snapshot.stride(0) < max_seqs * snapshot.stride(1)
            ):
                raise ValueError(
                    f"ConvSpeculativeState snapshot must be BF16 {expected_shape} on {self.device} "
                    f"with non-overlapping strides and contiguous channels, got {snapshot.dtype} "
                    f"{tuple(snapshot.shape)} stride={snapshot.stride()} on {snapshot.device}"
                )
            self.snapshot = snapshot
        self.verify_inputs: torch.Tensor | None = (
            torch.zeros((num_layers, max_seqs, max_width, conv_dim), dtype=torch.bfloat16, device=self.device)
            if allocate_verify_inputs
            else None
        )
        self.conv_base_addrs = torch.zeros((num_layers,), dtype=torch.int64, device=self.device)
        self.conv_slot_strides = torch.zeros((num_layers,), dtype=torch.int64, device=self.device)

        self._bound_states: tuple[torch.Tensor, ...] = ()
        self._pos_stride: int = 0
        self._chan_stride: int = 0
        self._state_cols: int = 0
        self._block_c = 256
        self._grid_32l = (num_layers * max_seqs, triton.cdiv(conv_dim, self._block_c), 1)
        self._grid_1l = (max_seqs, triton.cdiv(conv_dim, self._block_c), 1)

        self._snap_prog = None
        self._snap_opts: dict[str, object] = {}
        self._commit_prog = None
        self._commit_opts: dict[str, object] = {}
        self._tail_prog = None
        self._tail_opts: dict[str, object] = {}
        self._record_prog = None
        self._record_opts: dict[str, object] = {}
        self._verify_prog_cache: dict[tuple[bool, bool, bool], tuple[object, dict[str, object]]] = {}

    @property
    def nbytes(self) -> int:
        total = self.snapshot.nbytes + self.conv_base_addrs.nbytes + self.conv_slot_strides.nbytes
        if self.verify_inputs is not None:
            total += self.verify_inputs.nbytes
        return total

    def bind_conv_states(
        self,
        conv_states: Sequence[torch.Tensor] | torch.Tensor,
        *,
        index_dtype: torch.dtype = torch.int32,
    ) -> None:
        """Bind persistent conv_state tensors across all GDP layers and precompile kernels.

        Accepts either a stacked 4D tensor ``[num_layers, slots, 3, conv_dim]`` /
        ``[num_layers, slots, conv_dim, cols]`` or a sequence of ``num_layers``
        3D tensors ``[slots, 3, conv_dim]`` / ``[slots, conv_dim, cols]`` (BF16).
        """
        if isinstance(conv_states, torch.Tensor):
            if conv_states.ndim != 4 or int(conv_states.shape[0]) != self.num_layers:
                raise ValueError(f"Stacked conv_states must have leading dim {self.num_layers}")
            layers = tuple(conv_states[i] for i in range(self.num_layers))
        else:
            layers = tuple(conv_states)
            if len(layers) != self.num_layers:
                raise ValueError(f"Expected {self.num_layers} conv_state tensors, got {len(layers)}")

        first = layers[0]
        if first.ndim != 3 or first.dtype != torch.bfloat16 or first.device != self.device:
            raise ValueError("Each conv_state must be a 3D BF16 tensor on the state device")

        d1, d2 = int(first.shape[1]), int(first.shape[2])
        if d1 == self.state_len and d2 == self.conv_dim:
            pos_stride, chan_stride, state_cols = int(first.stride(1)), int(first.stride(2)), self.state_len
        elif d1 == self.conv_dim and d2 >= self.state_len:
            pos_stride, chan_stride, state_cols = int(first.stride(2)), int(first.stride(1)), d2
        else:
            raise ValueError(
                f"Unsupported conv_state shape {tuple(first.shape)} for state_len={self.state_len}, "
                f"conv_dim={self.conv_dim}"
            )

        addrs: list[int] = []
        strides: list[int] = []
        for idx, t in enumerate(layers):
            if (
                t.ndim != 3
                or t.dtype != torch.bfloat16
                or t.device != self.device
                or tuple(t.shape[1:]) != tuple(first.shape[1:])
                or (int(t.stride(1)), int(t.stride(2))) != (int(first.stride(1)), int(first.stride(2)))
            ):
                raise ValueError(f"Layer {idx} conv_state layout disagrees with layer 0")
            addrs.append(int(t.data_ptr()))
            strides.append(int(t.stride(0)))

        self._bound_states = layers
        self._pos_stride = pos_stride
        self._chan_stride = chan_stride
        self._state_cols = state_cols
        self._verify_prog_cache.clear()
        self.conv_base_addrs.copy_(torch.tensor(addrs, dtype=torch.int64, device=self.device))
        self.conv_slot_strides.copy_(torch.tensor(strides, dtype=torch.int64, device=self.device))

        # Precompile all 32-layer kernels so capture/replay triggers zero JIT compilation.
        has_null = self.null_state_index is not None
        null_val = -1 if self.null_state_index is None else int(self.null_state_index)
        dummy_slots = torch.zeros((self.max_seqs,), dtype=index_dtype, device=self.device)
        dummy_acc = torch.zeros((self.max_seqs,), dtype=torch.int32, device=self.device)
        dummy_nseqs = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self._snap_opts = dict(
            NUM_LAYERS=self.num_layers,
            MAX_SEQS=self.max_seqs,
            CONV_DIM=self.conv_dim,
            STATE_LEN=self.state_len,
            POS_STRIDE=pos_stride,
            CHAN_STRIDE=chan_stride,
            HAS_NULL_SLOT=has_null,
            NULL_SLOT=null_val,
            BLOCK_C=self._block_c,
            num_warps=4,
        )
        self._snap_prog = prepare_triton(
            _snapshot_conv_history_32l_kernel,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                dummy_slots,
                dummy_nseqs,
                self.snapshot,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._snap_opts,
        ).compiled

        if self.verify_inputs is not None:
            self._commit_opts = dict(
                NUM_LAYERS=self.num_layers,
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                STATE_LEN=self.state_len,
                POS_STRIDE=pos_stride,
                CHAN_STRIDE=chan_stride,
                HAS_NULL_SLOT=has_null,
                NULL_SLOT=null_val,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._commit_prog = prepare_triton(
                _commit_conv_history_32l_kernel,
                (
                    self.conv_base_addrs,
                    self.conv_slot_strides,
                    self.snapshot,
                    self.verify_inputs,
                    dummy_slots,
                    dummy_acc,
                    dummy_nseqs,
                    self.snapshot.stride(0),
                    self.snapshot.stride(1),
                    self.snapshot.stride(2),
                    self.verify_inputs.stride(0),
                    self.verify_inputs.stride(1),
                    self.verify_inputs.stride(2),
                ),
                self._grid_32l,
                **self._commit_opts,
            ).compiled

            dummy_raw = torch.zeros(
                (self.max_seqs * self.max_width, self.conv_dim), dtype=torch.bfloat16, device=self.device
            )
            dummy_qsl = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)
            self._record_opts = dict(
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._record_prog = prepare_triton(
                _record_conv_verify_inputs_kernel,
                (
                    dummy_raw,
                    dummy_qsl,
                    dummy_nseqs,
                    self.verify_inputs[0],
                    dummy_raw.stride(0),
                    self.verify_inputs[0].stride(0),
                    self.verify_inputs[0].stride(1),
                ),
                self._grid_1l,
                **self._record_opts,
            ).compiled

            dummy_conv_weight = torch.zeros(
                (self.conv_dim, GDP_CONV_KERNEL_SIZE), dtype=torch.bfloat16, device=self.device
            )
            dummy_conv_bias = torch.zeros((self.conv_dim,), dtype=torch.bfloat16, device=self.device)
            dummy_fresh = torch.zeros((self.max_seqs,), dtype=torch.bool, device=self.device)
            dummy_out = torch.zeros_like(dummy_raw)
            sample_state = self._bound_states[0]
            sample_buf = self.verify_inputs[0]
            for has_bias in (False, True):
                bias_arg = dummy_conv_bias if has_bias else dummy_conv_weight[:, 0]
                for has_fresh in (False, True):
                    fresh_arg = dummy_fresh if has_fresh else dummy_nseqs
                    for round_before_silu in (True, False):
                        opts = dict(
                            MAX_SEQS=self.max_seqs,
                            MAX_WIDTH=self.max_width,
                            CONV_DIM=self.conv_dim,
                            KERNEL_SIZE=GDP_CONV_KERNEL_SIZE,
                            STATE_LEN=self.state_len,
                            POS_STRIDE=pos_stride,
                            CHAN_STRIDE=chan_stride,
                            HAS_BIAS=has_bias,
                            HAS_FRESH=has_fresh,
                            HAS_NULL_SLOT=has_null,
                            NULL_SLOT=null_val,
                            ROUND_BEFORE_SILU=round_before_silu,
                            BLOCK_C=self._block_c,
                            num_warps=4,
                        )
                        prog = prepare_triton(
                            _verify_layer_short_conv_kernel,
                            (
                                dummy_raw,
                                dummy_conv_weight,
                                bias_arg,
                                sample_state,
                                dummy_qsl,
                                dummy_slots,
                                fresh_arg,
                                dummy_nseqs,
                                dummy_out,
                                sample_buf,
                                dummy_raw.stride(0),
                                dummy_out.stride(0),
                                sample_state.stride(0),
                                sample_buf.stride(0),
                                sample_buf.stride(1),
                            ),
                            self._grid_1l,
                            **opts,
                        ).compiled
                        self._verify_prog_cache[(has_bias, has_fresh, round_before_silu)] = (prog, opts)

        if state_cols >= self.state_len + (self.max_width - 1):
            self._tail_opts = dict(
                NUM_LAYERS=self.num_layers,
                MAX_SEQS=self.max_seqs,
                MAX_WIDTH=self.max_width,
                CONV_DIM=self.conv_dim,
                STATE_LEN=self.state_len,
                POS_STRIDE=pos_stride,
                CHAN_STRIDE=chan_stride,
                HAS_NULL_SLOT=has_null,
                NULL_SLOT=null_val,
                BLOCK_C=self._block_c,
                num_warps=4,
            )
            self._tail_prog = prepare_triton(
                _rollback_conv_tail_32l_kernel,
                (
                    self.conv_base_addrs,
                    self.conv_slot_strides,
                    self.snapshot,
                    dummy_slots,
                    dummy_slots,
                    dummy_acc,
                    dummy_nseqs,
                    self.snapshot.stride(0),
                    self.snapshot.stride(1),
                    self.snapshot.stride(2),
                ),
                self._grid_32l,
                **self._tail_opts,
            ).compiled

    def _require_bound(self) -> None:
        if not self._bound_states:
            raise RuntimeError("ConvSpeculativeState requires bind_conv_states() before use")

    @torch.no_grad()
    def snapshot_history(self, source_state_indices: torch.Tensor, num_seqs: torch.Tensor) -> None:
        """Snapshot pre-verify 3-token conv history across all GDP layers in one launch."""
        self._require_bound()
        launch_triton(
            _snapshot_conv_history_32l_kernel,
            self._snap_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                source_state_indices,
                num_seqs,
                self.snapshot,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._snap_opts,
        )

    @torch.no_grad()
    def record_verify_inputs(
        self,
        layer_idx: int,
        raw_inputs: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_seqs: torch.Tensor,
    ) -> None:
        """Record one GDP layer's raw pre-conv verification inputs for later commit/rollback."""
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("ConvSpeculativeState was created with allocate_verify_inputs=False")
        layer_buf = self.verify_inputs[layer_idx]
        launch_triton(
            _record_conv_verify_inputs_kernel,
            self._record_prog,
            (
                raw_inputs,
                query_start_loc,
                num_seqs,
                layer_buf,
                raw_inputs.stride(0),
                layer_buf.stride(0),
                layer_buf.stride(1),
            ),
            self._grid_1l,
            **self._record_opts,
        )

    @torch.no_grad()
    def verify_layer_conv(
        self,
        layer_idx: int,
        raw_inputs: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        source_state_indices: torch.Tensor,
        num_seqs: torch.Tensor,
        out: torch.Tensor,
        *,
        conv_bias: torch.Tensor | None = None,
        state_is_fresh: torch.Tensor | None = None,
        round_before_silu: bool = True,
    ) -> torch.Tensor:
        """Execute causal conv1d + SiLU verification for one GDP layer without mutating conv_state.

        Records ``raw_inputs`` into ``self.verify_inputs[layer_idx]`` so
        ``commit_history`` can finalize all 32 layers in a single launch.
        """
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("verify_layer_conv requires allocate_verify_inputs=True")
        conv_state = self._bound_states[layer_idx]
        layer_buf = self.verify_inputs[layer_idx]
        has_bias = conv_bias is not None
        has_fresh = state_is_fresh is not None
        key = (has_bias, has_fresh, bool(round_before_silu))
        bias_arg = conv_bias if conv_bias is not None else conv_weight[:, 0]
        fresh_arg = state_is_fresh if state_is_fresh is not None else num_seqs
        entry = self._verify_prog_cache.get(key)
        if entry is None:
            raise RuntimeError(
                f"ConvSpeculativeState.verify_layer_conv variant {key} was not precompiled; "
                "call bind_conv_states() with allocate_verify_inputs=True before capture"
            )
        prog, opts = entry
        launch_triton(
            _verify_layer_short_conv_kernel,
            prog,
            (
                raw_inputs,
                conv_weight,
                bias_arg,
                conv_state,
                query_start_loc,
                source_state_indices,
                fresh_arg,
                num_seqs,
                out,
                layer_buf,
                raw_inputs.stride(0),
                out.stride(0),
                conv_state.stride(0),
                layer_buf.stride(0),
                layer_buf.stride(1),
            ),
            self._grid_1l,
            **opts,
        )
        return out

    @torch.no_grad()
    def commit_history(
        self,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        *,
        final_state_indices: torch.Tensor | None = None,
    ) -> None:
        """Commit/roll back all GDP layers' conv_state from snapshot + verify_inputs in one launch."""
        self._require_bound()
        if self.verify_inputs is None:
            raise RuntimeError("commit_history requires allocate_verify_inputs=True")
        dst_slots = source_state_indices if final_state_indices is None else final_state_indices
        launch_triton(
            _commit_conv_history_32l_kernel,
            self._commit_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                self.snapshot,
                self.verify_inputs,
                dst_slots,
                accepted_lens,
                num_seqs,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
                self.verify_inputs.stride(0),
                self.verify_inputs.stride(1),
                self.verify_inputs.stride(2),
            ),
            self._grid_32l,
            **self._commit_opts,
        )

    @torch.no_grad()
    def rollback_speculative_tail(
        self,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        *,
        final_state_indices: torch.Tensor | None = None,
    ) -> None:
        """Commit/roll back 32 layers of extended ``[slots, C, 3 + max_spec]`` caches in one launch."""
        self._require_bound()
        if self._tail_prog is None:
            raise RuntimeError(
                f"rollback_speculative_tail requires conv_state cols >= {self.state_len + self.max_width - 1}, "
                f"got {self._state_cols}"
            )
        dst_slots = source_state_indices if final_state_indices is None else final_state_indices
        launch_triton(
            _rollback_conv_tail_32l_kernel,
            self._tail_prog,
            (
                self.conv_base_addrs,
                self.conv_slot_strides,
                self.snapshot,
                source_state_indices,
                dst_slots,
                accepted_lens,
                num_seqs,
                self.snapshot.stride(0),
                self.snapshot.stride(1),
                self.snapshot.stride(2),
            ),
            self._grid_32l,
            **self._tail_opts,
        )


__all__ = [
    "GDP_CONV_KERNEL_SIZE",
    "GDP_CONV_STATE_LEN",
    "GDP_KEY_HEAD_DIM",
    "GDP_NUM_HOUSEHOLDER",
    "GDP_VALUE_HEAD_DIM",
    "MAX_VERIFY_WIDTH",
    "MTP_DEPTH",
    "ConvSpeculativeState",
]
