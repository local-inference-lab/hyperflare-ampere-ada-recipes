# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU TP=1 preparation and CUDA graph capture for Mistral 5 EXL3 on SM80/SM86/SM89."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.grammar_delivery import (
    publish_grammar_proposals,
    publish_single_token_grammar_proposals,
)
from ignition.components.sampling import (
    ERROR,
    RUNNING,
    AdmissionBuffers,
    DeviceRequestState,
    PreparedCompletion,
    PreparedSampling,
)
from ignition.components.state import gather_rows, save_hidden, scatter_rows
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as _pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.compile_pool import worker_device_bytes_override
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused, tuning_growth_bytes_override
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_ampere_ada_recipes.components.capabilities import require_ampere_or_ada
from hyperflare_ampere_ada_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_ampere_ada_recipes.components.exl3 import (
    TrellisProjection,
    exl3_disposable_tensors,
    release_exl3_session_state,
)
from hyperflare_ampere_ada_recipes.components.paged_runtime import (
    BATCH_VALIDATION_ERROR,
    BatchInputs,
    PreparedMaintenance,
    PreparedResume,
)
from hyperflare_ampere_ada_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import Mistral5Config
from .contract import prepare as prepare_contract
from .decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from .frontend import VOCABULARY, prepare as prepare_frontend_settings, runtime_assets
from .gdp import GDPMultiLayerRecords
from .mtp import MTPMetadata, MTPPool, PreparedMistral5MTP
from .pool import PAGE_TOKENS, Mistral5StatePool, continuation_layout, page_bytes
from .recipe import (
    RECIPE,
    Mistral5Parameters,
    _LOW_VRAM_HEADROOM_MAX_BYTES,
)
from .speculative_state import ConvSpeculativeState
from .tokenizer import convert_with_config
from .weights import (
    Mistral5Weights,
    inspect_mistral5_checkpoint,
    transient_storage_context,
    validate_checkpoint_inventory,
)

# Functional maintenance graphs compile through ForwardCache; bound EXL3 decoder,
# MTP, and resume graphs capture directly into CUDA graphs without TorchDynamo.
_COMPILED_KINDS = ("init", "restore", "snapshot")
_TERMINAL_PREFILL_MIN_TOKENS = 256


def _default_parameters() -> Mistral5Parameters:
    return replace(RECIPE.parameters, max_concurrency=4)


def _has_terminal_prefill_op() -> bool:
    return hasattr(_pb, "TERMINAL_PREFILL")


def _terminal_prefill_capacities(prefill_caps: tuple[int, ...]) -> tuple[int, ...]:
    if not _has_terminal_prefill_op():
        return ()
    return tuple(cap for cap in prefill_caps if cap > _TERMINAL_PREFILL_MIN_TOKENS)


def _prefill_variants(cap: int, terminal_caps: frozenset[int]) -> tuple[tuple[str, bool], ...]:
    if cap in terminal_caps:
        return (("prefill", False), ("terminal_prefill", True))
    return (("prefill", True),)


def _is_low_vram_discrete_gpu(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(device)
    return not bool(props.is_integrated) and int(props.total_memory) <= _LOW_VRAM_HEADROOM_MAX_BYTES


def _sample_rows(config: PreparationConfig, slots: int) -> int:
    if not config.mtp:
        return slots
    return max(slots, max((b * w for b, w in config.speculative_shapes), default=slots))


def _decode_batch_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    batches = {b for b, w in config.speculative_shapes if w > 1}
    return tuple(sorted(batches)) if batches else (slots,)


def _absorb_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    caps = set(config.prefill_capacities)
    caps.update(b * w for b, w in config.speculative_shapes)
    return tuple(sorted(caps)) if caps else (slots,)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Single-GPU TP=1 preparation settings for Mistral 5 EXL3 on SM80/SM86/SM89."""

    parameters: Mistral5Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    pages: int | None = None
    minimum_pages: int | None = None

    @property
    def mtp(self) -> bool:
        return (
            self.parameters.speculation is not None
            and max(self.speculative_widths, default=1) > 1
        )

    @property
    def max_draft_tokens(self) -> int:
        if not self.mtp:
            return 0
        return max(self.speculative_widths) - 1

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.mtp:
            return ()
        return speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
        )

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // PAGE_TOKENS + int(self.mtp)) * self.max_active

    @property
    def preparation_pages(self) -> int:
        min_prefill_pages = -(-self.prefill_chunk_size // PAGE_TOKENS) + 2
        return min(self.page_capacity, max(2 * self.request_capacity, min_prefill_pages))

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mistral5Parameters):
            raise TypeError("Mistral 5 PreparationConfig requires Mistral5Parameters")
        if type(self.compile_decoder) is not bool:
            raise TypeError("compile_decoder must be a boolean")
        if not isinstance(self.devices, tuple) or len(self.devices) != 1 or type(self.devices[0]) is not int or self.devices[0] < 0:
            raise ValueError("Mistral 5 EXL3 on Ampere/Ada requires exactly one CUDA device ordinal")
        if self.mtp_only and (not self.mtp or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled MTP speculation with positive draft depth")
        if self.mtp and max(self.speculative_widths) > 8:
            raise ValueError("Mistral 5 MTP verification supports at most seven draft tokens (width <= 8)")
        if self.speculative_fixed_width is not None and (
            type(self.speculative_fixed_width) is not int
            or self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed speculative width must belong to the configured widths")
        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError(f"Mistral 5 context must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, 1048576]")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS:
            raise ValueError(f"prefill chunk size must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, context]")
        request_capacity(self.max_active)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2_147_483_647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError("minimum page capacity must be positive and at most the fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


class _Mistral5Batch:
    """Single-GPU request validator and bound ``Mistral5Metadata`` unpacker."""

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: Mistral5Metadata,
        pool: Mistral5StatePool,
        *,
        mode: str,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"Mistral 5 batch mode must be 'prefill' or 'decode', got {mode!r}")
        rows = int(metadata.gdp.state_slot_ids.numel())
        tokens = int(metadata.token_ids.numel())
        if mode == "prefill" and rows != 1:
            raise ValueError("Mistral 5 prefill batch requires rows == 1")
        if mode == "decode" and tokens != rows:
            raise ValueError("Mistral 5 decode batch requires one token per sequence row")
        self.inputs = inputs
        self.requests = requests
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.rows = rows
        self.tokens = tokens
        self.capacity = requests.capacity
        self.blocks = int(inputs.page_tables.shape[1])
        self.token_ids_i64 = torch.zeros((tokens,), dtype=torch.int64, device=requests.generation.device)

    def _resident_rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        row_ids = torch.arange(self.rows, device=device)
        resident = (row_ids < b.live_rows) & (slots >= 0) & (slots < self.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe_slots]
        return slots, safe_slots, resident

    def present_rows(self) -> torch.Tensor:
        _, safe_slots, resident = self._resident_rows()
        return resident & (self.requests.status[safe_slots] == RUNNING)

    def validate(self, *, draft_tables: torch.Tensor | None = None) -> torch.Tensor:
        """Validate active rows and return per-row boolean mask of invalid present rows."""
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots, safe_slots, resident = self._resident_rows()
        block_ids = torch.arange(self.blocks, device=device)
        token_offsets = torch.arange(self.tokens, device=device)

        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = b.query_lengths[: self.rows] if self.mode == "prefill" else torch.ones_like(safe_slots)
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        positions = r.consumed_tokens[safe_slots]
        ends = positions + nonneg_lengths
        live_rows_valid = (b.live_rows[0] >= 0) & (b.live_rows[0] <= self.rows)
        max_query = self.tokens if self.mode == "prefill" else 1
        pages_cap = self.pool.memory_capacity[1]
        state_cap = self.pool.memory_capacity[0]

        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= max_query)
        valid &= (positions >= 0) & (ends <= self.blocks * PAGE_TOKENS)
        pages = b.page_tables[safe_slots]
        valid &= (((pages >= 0) & (pages < pages_cap)) | (block_ids >= (ends[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)).all(1)
        state_rows = b.request_state_rows[safe_slots, 0]
        valid &= (state_rows > 0) & (state_rows < state_cap)

        if draft_tables is not None and self.mode == "prefill":
            skip = (positions == 0).long()
            draft_length = (nonneg_lengths - skip).clamp_min(0)
            draft_start = (positions - 1).clamp_min(0)
            draft_end = draft_start + draft_length
            valid &= draft_end <= draft_tables.shape[1] * PAGE_TOKENS
            draft_pages = draft_tables[safe_slots]
            valid &= (
                ((draft_pages >= 0) & (draft_pages < pages_cap))
                | (block_ids >= (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
            ).all(1)

        pending = r.pending_token[safe_slots]
        if self.mode == "prefill":
            uploaded = b.token_ids[: self.tokens]
            invalid_tokens = ((uploaded < 0) | (uploaded >= r.vocab_size)) & (token_offsets < nonneg_lengths[0])
            valid &= (pending < 0) & ~invalid_tokens.any()
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)

        present = resident & (r.status[safe_slots] == RUNNING)
        return present & ~valid

    def begin(
        self,
        bad_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mark invalid slots as ERROR and populate bound ``Mistral5Metadata``."""
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots, safe_slots, resident = self._resident_rows()
        slot_ids = torch.arange(self.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad_rows[None, :]).any(1)
        r.status.copy_(torch.where(bad_slots, ERROR, r.status))
        r.error_code.copy_(torch.where(bad_slots, BATCH_VALIDATION_ERROR, r.error_code))

        active = resident & (r.status[safe_slots] == RUNNING)
        positions = r.consumed_tokens[safe_slots]
        pending_tokens = r.pending_token[safe_slots]
        state_rows = b.request_state_rows[safe_slots, 0]
        meta = self.metadata

        if self.mode == "prefill":
            length = torch.where(active, b.query_lengths[:1], 0).to(torch.int32)
            start_pos = positions[0]
            is_fresh = start_pos == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(length)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh.view(1))
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh.view(1), state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(active.to(torch.int32))
            meta.gdp.num_tokens.copy_(length)

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int64, device=device)
            live = offsets < length[0].long()
            pos = start_pos + offsets
            meta.sparse_mqa.request_ids.zero_()
            page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
            phys_page = meta.sparse_mqa.page_table[0].index_select(0, page_col).to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            global_pos = torch.where(valid_pos, pos, -1)
            meta.sparse_mqa.positions.copy_(global_pos)
            meta.sparse_mqa.slots.copy_(
                torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
            )
            meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
            tok_i64 = torch.where(live, b.token_ids[: self.tokens], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_((length.long() - 1).clamp_min(0))
        else:
            lengths = active.to(torch.int32)
            ends = lengths.cumsum(0, dtype=torch.int32)
            starts = ends - lengths
            is_fresh = positions == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(ends)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh)
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(b.live_rows.clamp(0, self.rows))
            meta.gdp.num_tokens.copy_(ends[-1:])

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int32, device=device)
            row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(self.rows - 1)
            live = offsets < ends[-1]
            pos = positions[row_idx]
            meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
            meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
            page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
            phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            global_pos = torch.where(valid_pos, pos, -1)
            meta.sparse_mqa.positions.copy_(global_pos)
            meta.sparse_mqa.slots.copy_(
                torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
            )
            meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
            tok_i64 = torch.where(valid_pos, pending_tokens[row_idx], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_(starts.long().clamp(0, self.tokens - 1))

        return active, positions, safe_slots

    def finish(self, active: torch.Tensor, safe_slots: torch.Tensor) -> None:
        """Advance request consumed_tokens, clear pending_token, and persist pool cursor."""
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].long()
        lengths = (
            torch.where(active, b.query_lengths[: self.rows], 0).long()
            if self.mode == "prefill"
            else active.long()
        )
        slot_ids = torch.arange(self.capacity, device=device)
        matches = (slot_ids[:, None] == slots[None, :]) & active[None, :]
        slot_active = matches.any(1)
        delta = (matches.to(torch.int64) * lengths[None, :]).sum(1)
        r.consumed_tokens.copy_(torch.where(slot_active, r.consumed_tokens + delta, r.consumed_tokens))
        r.pending_token.copy_(torch.where(slot_active, -1, r.pending_token))

        new_consumed = r.consumed_tokens[safe_slots]
        scatter_rows(
            new_consumed.unsqueeze(-1),
            self.metadata.gdp.final_state_indices,
            self.pool.reserved_region("consumed_tokens"),
            active,
            memory_capacity=self.pool.memory_capacity,
        )


class _PreparedTextGeneration:
    """Execute validated TP=1 Mistral 5 prefill or decode, commit state, and optionally sample."""

    def __init__(
        self,
        decoder: PreparedMistral5Decoder,
        batch: _Mistral5Batch,
        pool: Mistral5StatePool,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        session,
        sample: bool = True,
    ) -> None:
        self.decoder = decoder
        self.batch = batch
        self.pool = pool
        self.sequence = sequence
        self.sample = bool(sample)
        self.sampling: PreparedSampling | None = None
        self.completion_recorder: PreparedCompletion | None = None
        rows = batch.rows
        if self.sample:
            assert decoder.scratch.logits is not None
            self.sampling = PreparedSampling(
                decoder.scratch.logits,
                batch.requests,
                batch.inputs.row_slot_ids[:rows],
                batch.inputs.row_generations[:rows],
                batch.inputs.live_rows,
                completion,
                frame,
                sequence,
                sample_enabled=batch.inputs.sample_enabled[:rows],
            )
            self.sampling.prepare()
            self.sampling.functional(session=session)
        else:
            self.completion_recorder = PreparedCompletion(
                batch.requests,
                batch.inputs.row_slot_ids[:rows],
                batch.inputs.row_generations[:rows],
                batch.inputs.live_rows,
                completion,
                frame,
                sequence,
            )
            self.completion_recorder.prepare()

    def forward(
        self,
        *,
        draft_tables: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bad_rows = self.batch.validate(draft_tables=draft_tables)
        active, start_positions, safe_slots = self.batch.begin(bad_rows)
        if self.sample:
            publish_single_token_grammar_proposals(
                self.batch.requests,
                self.batch.inputs.row_slot_ids[: self.batch.rows],
                self.batch.inputs.row_generations[: self.batch.rows],
                self.batch.inputs.live_rows,
                self.sequence,
            )
        embed_out = self.decoder.embedding()
        logits, final_hidden = self.decoder.forward_embeddings(
            embed_out,
            compute_logits=self.sample,
        )
        save_hidden(
            self.decoder.scratch.selected_hidden,
            self.pool.last_hidden,
            self.batch.metadata.gdp.final_state_indices,
            active.to(torch.int32),
        )
        self.batch.finish(active, safe_slots)
        if self.sample:
            assert logits is not None and self.sampling is not None
            self.sampling.run(logits)
        else:
            assert self.completion_recorder is not None
            self.completion_recorder()
        return final_hidden, active, start_positions, safe_slots

    def __call__(self) -> None:
        self.forward()


@triton.jit
def _shift_mtp_prefill_kernel(
    tokens_ptr,
    final_hidden_ptr,
    previous_ptr,
    start_positions_ptr,
    num_tokens_ptr,
    active_ptr,
    out_tokens_ptr,
    out_hidden_ptr,
    out_draft_start_ptr,
    out_draft_length_ptr,
    final_hidden_stride,
    out_hidden_stride,
    TOKENS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Build shifted ``(token[t+1], hidden[t])`` pairs for MTP prefill absorption in place."""
    row = tl.program_id(0).to(tl.int64)
    if row >= TOKENS:
        return
    before = tl.load(start_positions_ptr).to(tl.int64)
    length = tl.load(num_tokens_ptr).to(tl.int64)
    is_active = tl.load(active_ptr).to(tl.int1)
    skip = tl.where(before == 0, 1, 0)
    if row == 0:
        draft_start = tl.maximum(before - 1, 0)
        draft_length = tl.where(is_active, tl.maximum(length - skip, 0), 0).to(tl.int32)
        tl.store(out_draft_start_ptr, draft_start)
        tl.store(out_draft_length_ptr, draft_length)

    src = tl.minimum(row + skip, TOKENS - 1)
    tok = tl.load(tokens_ptr + src)
    tl.store(out_tokens_ptr + row, tok)

    use_prev = (row == 0) & (before > 0)
    h_src = tl.maximum(src - 1, 0)
    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < DIM
    h_cur = tl.load(final_hidden_ptr + h_src * final_hidden_stride + cols, mask=d_mask, other=0.0)
    h_prev = tl.load(previous_ptr + cols, mask=use_prev & d_mask, other=0.0)
    h_out = tl.where(use_prev, h_prev, h_cur)
    tl.store(out_hidden_ptr + row * out_hidden_stride + cols, h_out.to(tl.bfloat16), mask=d_mask)


def _align256(nbytes: int) -> int:
    return ((nbytes + 255) // 256) * 256


def _layout_bytes(layout: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> int:
    offset = 0
    for shape, dtype in layout.values():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        offset = _align256(offset) + numel * dtype.itemsize
    return offset


def _slice_layout(
    slab: torch.Tensor,
    layout: dict[str, tuple[tuple[int, ...], torch.dtype]],
) -> dict[str, torch.Tensor]:
    offset = 0
    views: dict[str, torch.Tensor] = {}
    for key, (shape, dtype) in layout.items():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        nbytes = numel * dtype.itemsize
        start = _align256(offset)
        end = start + nbytes
        if end > int(slab.numel()):
            raise ValueError(
                f"Speculative sampling scratch layout requires {end} bytes, "
                f"exceeding arena slab capacity {int(slab.numel())}"
            )
        views[key] = slab[start:end].view(dtype).view(shape)
        offset = end
    return views


class _SpeculativeWorkArena:
    """Shared fixed-address device buffers reused across serialized MTP prefill and speculative graphs."""

    def __init__(
        self,
        *,
        device: torch.device,
        max_batch: int,
        max_width: int,
        max_verify_tokens: int,
        max_draft_slots: int,
        max_prefill_tokens: int,
        dim: int,
        vocab: int,
        request_capacity: int,
        blocks: int,
        speculative_shapes: tuple[tuple[int, int], ...],
    ) -> None:
        self.device = device
        self.vocab = vocab
        self.previous = torch.zeros((max_batch, dim), dtype=torch.bfloat16, device=device)
        self.draft_hidden = torch.zeros((max_batch, dim), dtype=torch.bfloat16, device=device)
        self.drafts_flat = torch.zeros((max(1, max_draft_slots),), dtype=torch.int64, device=device)
        self.probabilities_flat = torch.zeros(
            (max(1, max_draft_slots) * vocab,), dtype=torch.float32, device=device
        )
        self.valid_flat = torch.zeros((max(1, max_draft_slots),), dtype=torch.bool, device=device)
        self.sampled = torch.zeros((max_batch,), dtype=torch.int64, device=device)
        self.candidates_flat = torch.zeros((max(1, max_verify_tokens),), dtype=torch.int64, device=device)
        self.context_bw_flat = torch.zeros(
            (max(1, max_verify_tokens) * dim,), dtype=torch.bfloat16, device=device
        )
        self.round_draft_tables = torch.full((max_batch, blocks), -1, dtype=torch.int32, device=device)

        self.prefill_shifted_tokens = torch.zeros((max_prefill_tokens,), dtype=torch.int64, device=device)
        self.prefill_shifted_hidden = torch.zeros(
            (max_prefill_tokens, dim), dtype=torch.bfloat16, device=device
        )
        self.prefill_draft_start = torch.zeros((1,), dtype=torch.int64, device=device)
        self.prefill_draft_length = torch.zeros((1,), dtype=torch.int32, device=device)

        # Constant index tables (kept outside disposable_tensors so snapshots preserve values).
        self.slot_ids = torch.arange(request_capacity, dtype=torch.int64, device=device)
        self.row_arange = torch.arange(max_batch, dtype=torch.int64, device=device)
        self.verify_offsets = torch.arange(max(1, max_verify_tokens), dtype=torch.int32, device=device)
        self.width_cols = torch.arange(max(1, max_width), dtype=torch.int64, device=device)
        self.block_ids = torch.arange(blocks, dtype=torch.int64, device=device)

        # Proposal scratch finishes before target distribution evaluation starts, so both share one slab.
        target_proposal_bytes = 256
        verify_bytes = 256
        for b, w in speculative_shapes:
            target_proposal_bytes = max(
                target_proposal_bytes,
                _layout_bytes(PreparedSpeculativeDistributions.scratch_layout(b, w, vocab)),
            )
            verify_bytes = max(
                verify_bytes,
                _layout_bytes(PreparedStochasticVerification.scratch_layout(b, w, vocab)),
            )
            if w > 1:
                target_proposal_bytes = max(
                    target_proposal_bytes,
                    _layout_bytes(PreparedDraftDistribution.scratch_layout(b, 1, vocab)),
                )
        self.target_proposal_slab = torch.zeros((target_proposal_bytes,), dtype=torch.uint8, device=device)
        self.verify_slab = torch.zeros((verify_bytes,), dtype=torch.uint8, device=device)

    def sampling_scratch(self, batch: int, width: int) -> dict[str, dict[str, torch.Tensor]]:
        scratch: dict[str, dict[str, torch.Tensor]] = {
            "target": _slice_layout(
                self.target_proposal_slab,
                PreparedSpeculativeDistributions.scratch_layout(batch, width, self.vocab),
            ),
            "verify": _slice_layout(
                self.verify_slab,
                PreparedStochasticVerification.scratch_layout(batch, width, self.vocab),
            ),
        }
        if width > 1:
            scratch["proposal"] = _slice_layout(
                self.target_proposal_slab,
                PreparedDraftDistribution.scratch_layout(batch, 1, self.vocab),
            )
        return scratch

    def disposable_tensors(self) -> list[torch.Tensor]:
        return [
            self.previous,
            self.draft_hidden,
            self.drafts_flat,
            self.probabilities_flat,
            self.valid_flat,
            self.sampled,
            self.candidates_flat,
            self.context_bw_flat,
            self.round_draft_tables,
            self.prefill_shifted_tokens,
            self.prefill_shifted_hidden,
            self.prefill_draft_start,
            self.prefill_draft_length,
            self.target_proposal_slab,
            self.verify_slab,
        ]


class _PreparedMTPPrefill:
    """Run Mistral 5 text prefill and absorb shifted ``(token[t+1], hidden[t])`` pairs into MTP."""

    def __init__(
        self,
        generation: _PreparedTextGeneration,
        mtp: PreparedMistral5MTP,
        draft_tables: torch.Tensor,
        spec_arena: _SpeculativeWorkArena,
    ) -> None:
        self.generation = generation
        self.mtp = mtp
        self.draft_tables = draft_tables
        self.spec_arena = spec_arena
        self.tokens = generation.batch.tokens
        self.dim = generation.decoder.config.dim
        self.previous = spec_arena.previous[:1]
        self.shifted_tokens = spec_arena.prefill_shifted_tokens[: self.tokens]
        self.shifted_hidden = spec_arena.prefill_shifted_hidden[: self.tokens]
        self.draft_start = spec_arena.prefill_draft_start
        self.draft_length = spec_arena.prefill_draft_length
        self.prefill_draft_tables = spec_arena.round_draft_tables[:1]

        b = generation.batch
        self._shift_opts = dict(
            TOKENS=self.tokens,
            DIM=self.dim,
            BLOCK_D=triton.next_power_of_2(self.dim),
            num_warps=4,
        )
        dummy_active = b.requests.status[:1] == RUNNING
        self._shift_prog = prepare_triton(
            _shift_mtp_prefill_kernel,
            (
                b.token_ids_i64,
                generation.decoder.scratch.final_hidden,
                self.previous,
                b.requests.consumed_tokens[:1],
                b.metadata.gdp.num_tokens,
                dummy_active,
                self.shifted_tokens,
                self.shifted_hidden,
                self.draft_start,
                self.draft_length,
                generation.decoder.scratch.final_hidden.stride(0),
                self.shifted_hidden.stride(0),
            ),
            (self.tokens, 1, 1),
            **self._shift_opts,
        ).compiled

    def __call__(self) -> None:
        g = self.generation
        b = g.batch
        slots = b.inputs.row_slot_ids[:1].long().clamp(0, b.capacity - 1)
        raw_state_rows = b.inputs.request_state_rows[slots, 0]
        safe_state_rows = torch.minimum(
            raw_state_rows.clamp_min(0), (g.pool.memory_capacity[0] - 1).clamp_min(0)
        )
        gather_rows(g.pool.last_hidden, safe_state_rows, self.previous)

        final_hidden, active, start_positions, safe_slots = g.forward(draft_tables=self.draft_tables)

        launch_triton(
            _shift_mtp_prefill_kernel,
            self._shift_prog,
            (
                b.token_ids_i64,
                final_hidden,
                self.previous,
                start_positions,
                b.metadata.gdp.num_tokens,
                active,
                self.shifted_tokens,
                self.shifted_hidden,
                self.draft_start,
                self.draft_length,
                final_hidden.stride(0),
                self.shifted_hidden.stride(0),
            ),
            (self.tokens, 1, 1),
            **self._shift_opts,
        )
        torch.index_select(self.draft_tables, 0, safe_slots, out=self.prefill_draft_tables)
        self.mtp.absorb_batch(
            self.shifted_tokens.unsqueeze(0),
            self.shifted_hidden.unsqueeze(0),
            start_positions=self.draft_start,
            counts=self.draft_length,
            page_tables=self.prefill_draft_tables,
        )


class _SpeculativeContext:
    """Shared TP=1 device state and prepared MTP drafter owned across speculative rounds."""

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        requests: DeviceRequestState,
        inputs: BatchInputs,
        *,
        workspaces: DecoderWorkspaces,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session: RecordedPreparationSession,
        max_prefill_tokens: int,
        prefill_capacities: tuple[int, ...],
        decode_batch_capacities: tuple[int, ...],
        absorb_capacities: tuple[int, ...],
        speculative_shapes: tuple[tuple[int, int], ...],
        max_verify_tokens: int,
        max_draft_tokens: int,
        core_storage=None,
    ) -> None:
        device = pool.backing.device
        blocks = int(inputs.page_tables.shape[1])
        assert inputs.draft_page_tables is not None
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.workspaces = workspaces
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.core_storage = core_storage
        self.max_width = int(max_draft_tokens) + 1
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = inputs.draft_page_tables
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        mtp_view = pool.mtp()
        assert mtp_view.index_k_cache is not None
        self.mtp_pool = MTPPool.from_views(
            mtp_view.key_cache,
            mtp_view.value_cache,
            mtp_view.index_k_cache,
        )
        decode_caps = tuple(sorted(set(decode_batch_capacities)))
        absorb_caps = tuple(sorted(set(absorb_capacities)))
        max_decode_batch = max(
            decode_caps[-1],
            max((b for b, _ in speculative_shapes), default=1),
        )
        absorb_shapes = (
            *((1, cap) for cap in prefill_capacities),
            *speculative_shapes,
        )

        assert weights.mtp is not None
        self.mtp = PreparedMistral5MTP(
            weights.config,
            weights.mtp,
            weights.embedding,
            weights.lm_head,
            self.mtp_pool,
            max_batch_size=max_decode_batch,
            max_prefill_tokens=max_prefill_tokens,
            decode_batch_capacities=decode_caps,
            absorb_capacities=absorb_caps,
            absorb_shapes=absorb_shapes,
            prefill_cache_only=True,
            max_pages_per_seq=blocks,
            default_depth=max(1, max_draft_tokens),
            session=session,
            workspace=workspaces.main,
            prefill_compute_logits=False,
            name="mistral5.mtp",
        )
        self.conv_states_by_batch: dict[int, ConvSpeculativeState] = {}
        self._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())
        cfg = weights.config
        self.shared_gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            max(1, max_verify_tokens),
            cfg.gdp.n_v_heads,
            1,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        self.shared_conv_snapshot = torch.zeros(
            (cfg.num_gdp_blocks, max_decode_batch, cfg.gdp.conv_kernel_size - 1, cfg.gdp.conv_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.shared_verify_scratch = DecoderScratch.allocate(
            max_verify_tokens,
            weights.config,
            device,
            logit_rows=max_verify_tokens,
            compute_logits=True,
        )
        max_draft_slots = max((b * (w - 1) for b, w in speculative_shapes), default=max_decode_batch)
        self.spec_arena = _SpeculativeWorkArena(
            device=device,
            max_batch=max_decode_batch,
            max_width=self.max_width,
            max_verify_tokens=max_verify_tokens,
            max_draft_slots=max_draft_slots,
            max_prefill_tokens=max_prefill_tokens,
            dim=cfg.dim,
            vocab=requests.vocab_size,
            request_capacity=requests.capacity,
            blocks=blocks,
            speculative_shapes=speculative_shapes,
        )

    def verify_scratch_for(self, tokens: int) -> DecoderScratch:
        return self.shared_verify_scratch.rows(tokens, logit_rows=tokens)

    def gdp_records_for(self, batch: int, width: int) -> GDPMultiLayerRecords:
        return self.shared_gdp_records.view(batch, width)

    def conv_state_for_batch(self, batch: int, max_width: int) -> ConvSpeculativeState:
        existing = self.conv_states_by_batch.get(batch)
        if existing is not None:
            return existing
        cfg = self.weights.config
        state = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=cfg.gdp.conv_dim,
            device=self.pool.backing.device,
            max_width=max(max_width, self.max_width),
            null_state_index=0,
            allocate_verify_inputs=False,
            snapshot=self.shared_conv_snapshot[:, :batch],
        )
        state.bind_conv_states(self._gdp_conv_views, index_dtype=torch.int64)
        self.conv_states_by_batch[batch] = state
        return state


class _PreparedSpeculativeRound:
    """Propose up to ``width - 1`` MTP drafts, verify with target backbone, and commit hybrid state."""

    def __init__(self, ctx: _SpeculativeContext, batch: int, width: int, name: str) -> None:
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.name = name
        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        vocab = ctx.requests.vocab_size
        dim = ctx.weights.config.dim

        self.gdp_records = ctx.gdp_records_for(batch, width)
        self.verify_metadata = Mistral5Metadata.allocate(
            batch * width,
            batch,
            blocks,
            device,
            logit_rows=batch * width,
        )
        self.verify_decoder = PreparedMistral5Decoder(
            ctx.weights,
            ctx.pool,
            self.verify_metadata,
            mode="verify",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            scratch=ctx.verify_scratch_for(batch * width),
            name=f"{name}.target",
            max_width=width,
            gdp_records=self.gdp_records,
        )
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self.validate_meta = Mistral5Metadata.allocate(batch, batch, blocks, device)
        self.validator = _Mistral5Batch(
            ctx.inputs,
            ctx.requests,
            self.validate_meta,
            ctx.pool,
            mode="decode",
        )

        arena = ctx.spec_arena
        self.sampling_scratch = arena.sampling_scratch(batch, width)
        self.previous = arena.previous[:batch]
        self.draft_hidden = arena.draft_hidden[:batch]
        self.drafts = arena.drafts_flat[: batch * (width - 1)].view(batch, width - 1)
        self.probabilities = arena.probabilities_flat[: batch * (width - 1) * vocab].view(
            batch, width - 1, vocab
        )
        self.valid = arena.valid_flat[: batch * (width - 1)].view(batch, width - 1)
        self.sampled = arena.sampled[:batch]
        self.candidates = arena.candidates_flat[: batch * width].view(batch, width)
        self.context_bw = arena.context_bw_flat[: batch * width * dim].view(batch, width, dim)
        self.round_draft_tables = arena.round_draft_tables[:batch]
        self.row_arange = arena.row_arange[:batch]

        row_args = (
            ctx.requests,
            ctx.inputs.row_slot_ids[:batch],
            ctx.inputs.row_generations[:batch],
            ctx.inputs.live_rows,
        )
        limits = ctx.inputs.query_lengths[:batch]

        assert self.verify_decoder.scratch.logits is not None
        logits_bw = self.verify_decoder.scratch.logits.view(batch, width, vocab)
        draft_lane_logits = ctx.mtp.decode_lane(batch).logits
        assert draft_lane_logits is not None
        draft_logits_view = draft_lane_logits.view(batch, 1, vocab)
        seed_view = ctx.requests.seed.view(torch.int64)[:batch]
        offset_view = ctx.draft_offset[:batch]

        self.target_dist = PreparedSpeculativeDistributions(
            logits_bw,
            *row_args,
            self.drafts,
            token_limits=limits,
            row_offsets=self.verify_metadata.gdp.query_start_loc[:batch],
            workspace=self.sampling_scratch["target"],
        )
        self.proposals = tuple(
            PreparedDraftDistribution(
                draft_logits_view,
                *row_args,
                self.drafts,
                prefix_offset=step,
                seed=seed_view,
                offset=offset_view,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for step in range(width - 1)
        )
        self.target_dist.prepare()
        for proposal in self.proposals:
            proposal.prepare()
        self.verify_op = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            self.target_dist.probabilities,
            *row_args,
            rng=ctx.rng,
            draft_valid=self.valid,
            target_valid=self.target_dist.valid,
            token_limits=limits,
            workspace=self.sampling_scratch["verify"],
        )
        self.verify_op.prepare()
        self.commit_op = PreparedSpeculativeCommit(
            ctx.requests,
            self.verify_op.output,
            self.candidates,
            ctx.inputs.row_slot_ids[:batch],
            ctx.inputs.row_generations[:batch],
            ctx.inputs.live_rows,
            ctx.completion,
            ctx.frame,
            ctx.sequence,
            logits=logits_bw,
            rng=ctx.rng,
            token_limits=limits,
        )
        self.commit_op.prepare()

        self.target_dist.functional(session=ctx.session)
        for proposal in self.proposals:
            proposal.functional(session=ctx.session)
        self.verify_op.functional(session=ctx.session)
        self.commit_op.functional(session=ctx.session)

    def close(self) -> None:
        return None

    def _run_mtp_draft_step(
        self,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        page_tables: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mtp = self.ctx.mtp
        b = self.batch
        d = mtp.decode_lane(b)
        mtp.prepare_decode_step_into_lane(d, tokens, hidden, positions, page_tables, active_mask)
        d.run_full(compute_logits=True)
        assert d.logits is not None
        self.draft_hidden.copy_(d.output_hidden[:b])
        return self.draft_hidden, d.logits[:b]

    def _populate_verify_metadata(
        self,
        safe_slots: torch.Tensor,
        limits: torch.Tensor,
        active: torch.Tensor,
        before: torch.Tensor,
        candidates: torch.Tensor,
    ) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        blocks = int(ctx.inputs.page_tables.shape[1])
        meta = self.verify_metadata

        lengths = torch.where(active, limits, 0).to(torch.int32)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        state_rows = ctx.inputs.request_state_rows[safe_slots, 0]
        is_fresh = before == 0

        meta.gdp.query_start_loc[0].zero_()
        meta.gdp.query_start_loc[1:].copy_(ends)
        meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
        meta.gdp.state_is_fresh.copy_(is_fresh)
        meta.gdp.num_accepted_tokens.fill_(1)
        meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
        meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
        meta.gdp.num_seqs.copy_(ctx.inputs.live_rows.clamp(0, b))
        meta.gdp.num_tokens.copy_(ends[-1:])

        meta.sparse_mqa.page_table.copy_(ctx.inputs.page_tables[safe_slots])
        offsets = ctx.spec_arena.verify_offsets[: b * w]
        row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(b - 1)
        col_idx = (offsets - starts[row_idx]).long()
        live = offsets < ends[-1]
        pos = before[row_idx] + col_idx
        meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
        meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
        page_col = (pos // PAGE_TOKENS).clamp(0, blocks - 1)
        phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
        valid_pos = live & (phys_page >= 0)
        global_pos = torch.where(valid_pos, pos, -1)
        meta.sparse_mqa.positions.copy_(global_pos)
        meta.sparse_mqa.slots.copy_(
            torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
        )
        meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))

        flat_src = (row_idx.long() * w + col_idx).clamp(0, b * w - 1)
        tok_i64 = torch.where(valid_pos, candidates.reshape(-1)[flat_src], 0)
        meta.token_ids.copy_(tok_i64.to(torch.int32))
        assert meta.logit_row_indices is not None
        cols = ctx.spec_arena.width_cols[:w]
        meta.logit_row_indices.copy_((starts[:, None].long() + cols).clamp(0, b * w - 1).reshape(-1))

    def _validate_round(
        self,
        safe: torch.Tensor,
        limits: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self.ctx
        w = self.width
        bad_rows = self.validator.validate()
        present_row = self.validator.present_rows()
        before_req = ctx.requests.consumed_tokens[safe]
        end = before_req + limits
        pages_cap = ctx.pool.memory_capacity[1]
        bad = (limits < 1) | (limits > w) | (end > ctx.inputs.page_tables.shape[1] * PAGE_TOKENS)
        pages = ctx.inputs.page_tables[safe]
        block_ids = ctx.spec_arena.block_ids
        required = block_ids < (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad |= (required & ((pages < 0) | (pages >= pages_cap))).any(1)

        draft_start = (before_req - 1).clamp_min(0)
        draft_end = draft_start + limits
        bad |= draft_end > ctx.draft_tables.shape[1] * PAGE_TOKENS
        draft_pages = ctx.draft_tables[safe]
        draft_required = block_ids < (draft_end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad |= (draft_required & ((draft_pages < 0) | (draft_pages >= pages_cap))).any(1)
        return bad_rows | (present_row & bad)

    def __call__(self) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        dim = ctx.weights.config.dim
        vocab = ctx.requests.vocab_size

        scratch = self.sampling_scratch
        slots = ctx.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, ctx.requests.capacity - 1)
        limits = ctx.inputs.query_lengths[:b]
        slot_ids = ctx.spec_arena.slot_ids

        bad_rows = self._validate_round(safe, limits)
        active, _, _ = self.validator.begin(bad_rows)
        before = ctx.requests.consumed_tokens[safe]
        pending = ctx.requests.pending_token[safe]

        previous = self.previous
        state_rows = ctx.inputs.request_state_rows[safe, 0]
        max_state_row = (ctx.pool.memory_capacity[0] - 1).clamp_min(0)
        safe_state_rows = torch.where(
            active,
            torch.minimum(state_rows.clamp_min(0), max_state_row),
            0,
        )
        gather_rows(ctx.pool.last_hidden, safe_state_rows, previous)

        base_offset = torch.where(
            ctx.draft_generation[safe] == ctx.requests.generation[safe],
            ctx.draft_offset[safe],
            0,
        )
        seed = ctx.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = self.drafts
        probabilities = self.probabilities
        valid = self.valid
        sampled = self.sampled
        drafts.zero_()
        probabilities.zero_()
        valid.zero_()
        sampled.zero_()
        torch.index_select(ctx.draft_tables, 0, safe, out=self.round_draft_tables)

        draft_hidden = previous
        for step in range(w - 1):
            proposing = active & (step < limits - 1)
            raw_token = pending if step == 0 else drafts[:, step - 1]
            token = torch.where(proposing, raw_token, 0)
            draft_pos = before - 1 + step
            draft_hidden, draft_logits = self._run_mtp_draft_step(
                token,
                draft_hidden,
                draft_pos,
                self.round_draft_tables,
                proposing,
            )
            self.proposals[step].run(
                scratch["proposal"],
                draft_logits.view(b, 1, vocab),
                candidates=drafts,
                seed=seed,
                offset=base_offset + 4 * step,
                sampled=sampled,
            )
            probabilities[:, step].copy_(scratch["proposal"]["probabilities"][:, 0])
            drafts[:, step].copy_(sampled)
            valid[:, step].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        base = torch.where(match, base_offset[None, :], 0).sum(1)
        ctx.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), ctx.draft_offset))
        ctx.draft_generation.copy_(torch.where(matched, ctx.requests.generation, ctx.draft_generation))

        candidates = self.candidates
        candidates[:, 0].copy_(pending)
        if w > 1:
            candidates[:, 1:].copy_(drafts)
        self._populate_verify_metadata(safe, limits, active, before, candidates)

        gd = getattr(self.target_dist, "grammar_delivery", None)
        cu_i32 = self.verify_metadata.gdp.query_start_loc[:b]
        if gd is not None:
            row_counts = self.verify_metadata.gdp.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                ctx.inputs.row_slot_ids[:b],
                ctx.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                ctx.inputs.live_rows,
                self.verify_metadata.gdp.num_tokens,
                drafts,
                ctx.requests.generation,
                ctx.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                ctx.sequence,
            )

        self.conv_state.snapshot_history(
            self.verify_metadata.gdp.initial_state_indices,
            self.verify_metadata.gdp.num_seqs,
        )
        verify_logits, _ = self.verify_decoder()
        assert verify_logits is not None

        logits_bw = verify_logits.view(b, w, vocab)
        self.target_dist.run(
            scratch["target"],
            logits_bw,
            candidates=drafts,
            **({"row_offsets": cu_i32} if gd is not None else {}),
        )
        acceptance = self.verify_op.run(
            scratch["verify"],
            probabilities,
            scratch["target"]["probabilities"],
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
        )
        committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates)

        emitted = committed.emitted_count.to(torch.int32)
        self.verify_decoder.commit_gdp_speculation(
            source_state_indices=self.verify_metadata.gdp.initial_state_indices,
            accepted_lens=emitted,
            num_seqs=self.verify_metadata.gdp.num_seqs,
            final_state_indices=self.verify_metadata.gdp.final_state_indices,
        )
        self.conv_state.rollback_speculative_tail(
            self.verify_metadata.gdp.initial_state_indices,
            emitted,
            self.verify_metadata.gdp.num_seqs,
            final_state_indices=self.verify_metadata.gdp.final_state_indices,
        )

        hidden_bw = self.verify_decoder.scratch.selected_hidden.view(b, w, dim)
        last_hidden = hidden_bw[self.row_arange, (emitted - 1).clamp_min(0).long()]
        emitted_active = (emitted > 0).to(torch.int32)
        emitted_state_rows = torch.where(emitted > 0, safe_state_rows, 0)
        save_hidden(
            last_hidden,
            ctx.pool.last_hidden,
            emitted_state_rows,
            emitted_active,
        )
        scatter_rows(
            ctx.requests.consumed_tokens[safe].unsqueeze(-1),
            emitted_state_rows,
            ctx.pool.reserved_region("consumed_tokens"),
            emitted > 0,
            memory_capacity=ctx.pool.memory_capacity,
        )

        context_bw = self.context_bw
        context_bw[:, 0].copy_(previous)
        if w > 1:
            context_bw[:, 1:].copy_(hidden_bw[:, :-1, :])
        ctx.mtp.absorb_batch(
            candidates,
            context_bw,
            start_positions=(before - 1).clamp_min(0),
            counts=emitted,
            page_tables=self.round_draft_tables,
        )


def _decoder_scratch_tensors(scratch: DecoderScratch) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    pending: list[object] = [scratch]
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.is_cuda:
                tensors.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return tensors


def _preparation_identities(
    params: dict[str, object],
    headers: list[str],
    config: PreparationConfig,
) -> tuple[str, dict[str, object], str]:
    tuning_payload: dict[str, object] = {
        "params": params,
        "headers": headers,
        "world_size": 1,
        "contract": "mistral5-sm8x-exl3.v1",
        "mtp": config.mtp,
    }
    forward_namespace: dict[str, object] = {}
    tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(
        json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
    ).hexdigest()
    return tuning_identity, forward_namespace, identity


class _RankCleanup:
    """Release preparation-owned resources on partial failures or teardown."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.graphs: dict[str, object] = {}
        self.decoders: list[object] = []
        self.session: RecordedPreparationSession | None = None

    def close(self) -> None:
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for graph in self.graphs.values():
            graph.reset()
        for decoder in dict.fromkeys(self.decoders):
            close_fn = getattr(decoder, "close", None)
            if callable(close_fn):
                close_fn()
        if self.session is not None:
            release_exl3_session_state(self.session)
            self.session.close()


@torch.no_grad()
@with_autotune_effort
def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load, tune, and capture a TP=1 Mistral 5 EXL3 core on SM80/SM86/SM89."""
    snapshot = Path(snapshot).resolve()
    device_ordinal = config.devices[0]
    device = torch.device("cuda", device_ordinal)
    torch.cuda.set_device(device)
    require_ampere_or_ada(
        torch.cuda.get_device_capability(device),
        context="Mistral 5 EXL3 preparation",
    )

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_mistral5_checkpoint(snapshot)
        model_cfg: Mistral5Config = manifest.config
        if config.context > model_cfg.max_position_embeddings:
            raise ValueError(
                f"Mistral 5 context {config.context} exceeds max_position_embeddings "
                f"{model_cfg.max_position_embeddings}"
            )
        validate_checkpoint_inventory(manifest, include_mtp=config.mtp)

    cleanup = _RankCleanup(device)
    try:
        low_vram_discrete = _is_low_vram_discrete_gpu(device)
        host_weight_allocator = (
            core_storage.host_allocate
            if (core_storage is not None and low_vram_discrete)
            else None
        )

        with phase(progress, "Load model weights"):
            weights = Mistral5Weights.load(
                manifest,
                device,
                include_mtp=config.mtp,
                host_allocator=host_weight_allocator,
                core_storage=core_storage,
                progress=progress,
            )
        release_unused()
        torch.cuda.empty_cache()

        with phase(progress, "Allocate model state"):
            layout = continuation_layout(
                model_cfg,
                speculative_tokens=config.max_draft_tokens,
                include_mtp=config.mtp,
                mtp_trailing_pages=config.mtp,
            )
            bytes_per_page = page_bytes(model_cfg, include_mtp=config.mtp)
            snapshots = 1 if core_storage is not None else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
            slots = config.request_capacity
            state_rows = snapshots + slots
            pages = config.preparation_pages if core_storage is not None else config.page_capacity
            blocks = config.context // PAGE_TOKENS
            total_device_bytes = torch.cuda.mem_get_info(device)[1]
            max_cache_pages = max(pages, total_device_bytes // bytes_per_page)
            max_state_rows = max(state_rows + 1, total_device_bytes // layout.row_bytes)
            backed_slots = state_rows + 1 if core_storage is not None else None

            pool = Mistral5StatePool.for_model(
                model_cfg,
                state_rows + 1,
                pages,
                device,
                speculative_tokens=config.max_draft_tokens,
                include_mtp=config.mtp,
                mtp_trailing_pages=config.mtp,
                page_tokens=PAGE_TOKENS,
                storage=core_storage,
                maximum_pages=max_cache_pages,
                maximum_rows=max_state_rows,
                backed_slots=backed_slots,
            )
            requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
            inputs = BatchInputs.allocate(
                config.prefill_chunk_size,
                blocks,
                device,
                capacity=slots,
                draft_blocks=blocks if config.mtp else None,
            )
            admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
            commands = StateCommands.allocate(device, capacity=slots)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            completion = CompletionOutputs.allocate(
                (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
                device=device,
            )

            params_file = snapshot / "config.json"
            if not params_file.is_file():
                params_file = snapshot / "params.json"
            tuning_identity, forward_namespace, identity = _preparation_identities(
                json.loads(params_file.read_text(encoding="utf-8")),
                [s.header_sha256 for s in manifest.shards],
                config,
            )
            session = RecordedPreparationSession(
                compile_workers=config.compile_workers,
                autotune_effort=config.autotune_effort,
                tuning_replica=config.tuning_replica,
                lock_gpu_clocks=config.lock_gpu_clocks,
                device=device,
                checkpoint=tuning_identity,
                forward_namespace=forward_namespace,
                workload_schema="mistral5-sm8x-exl3-v1",
                numerical_policy="default",
                headroom_bytes=config.headroom_bytes,
                benchmark_storage=core_storage,
            )
            session.__enter__()
            cleanup.session = session

            workspaces = DecoderWorkspaces.create(device)
            session.register_scratch(workspaces.main)

            buffers: dict[str, torch.Tensor] = dict(
                inputs.buffers(),
                **commands.buffers(),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                state_pool=pool.backing,
                memory_capacity=pool.memory_capacity,
                sampling_grammar_mask=requests.grammar_mask,
                request_pending_token=requests.pending_token,
                frame_index=frame,
                submission_sequence=sequence,
                **completion.buffers(),
            )

            spec_ctx: _SpeculativeContext | None = None
            if config.mtp:
                sample_rows = _sample_rows(config, slots)
                max_verify_tokens = max((b * w for b, w in config.speculative_shapes), default=config.max_active)
                spec_ctx = _SpeculativeContext(
                    weights,
                    pool,
                    requests,
                    inputs,
                    workspaces=workspaces,
                    completion=completion,
                    frame=frame,
                    sequence=sequence,
                    session=session,
                    max_prefill_tokens=max(config.prefill_chunk_size, sample_rows),
                    prefill_capacities=config.prefill_capacities,
                    decode_batch_capacities=_decode_batch_capacities(config, slots),
                    absorb_capacities=_absorb_capacities(config, slots),
                    speculative_shapes=config.speculative_shapes,
                    max_verify_tokens=max_verify_tokens,
                    max_draft_tokens=config.max_draft_tokens,
                    core_storage=core_storage,
                )

        forwards: dict[str, object] = {}
        signatures: dict[str, GraphSignature] = {}
        prefill_decoders: dict[
            int, tuple[PreparedMistral5Decoder, _Mistral5Batch, dict[str, _PreparedTextGeneration]]
        ] = {}
        decode_decoders: dict[int, PreparedMistral5Decoder] = {}
        speculative_rounds: list[_PreparedSpeculativeRound] = []
        resume_heads: list[TrellisProjection] = []
        zero_scratch_tensors: list[torch.Tensor] = []

        graph_modes = serving_modes(config.mtp, config.mtp_only)
        terminal_caps = frozenset(_terminal_prefill_capacities(config.prefill_capacities))
        base_prefill_fields = (
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "query_lengths",
            "token_ids",
            "page_tables",
            "sample_enabled",
            "sampling_grammar_mask",
        )
        base_decode_fields = (
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "page_tables",
            "sample_enabled",
            "sampling_grammar_mask",
        )
        spec_fields = (
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "query_lengths",
            "page_tables",
            "sample_enabled",
            "sampling_grammar_mask",
            "draft_page_tables",
        )
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

        graph_count = (
            len(graph_modes)
            * (len(config.prefill_capacities) + len(terminal_caps) + 4 * len(config.batch_capacities))
            + (len(config.batch_capacities) if False in graph_modes else 0)
            + (len(config.speculative_shapes) if config.mtp else 0)
        )

        with phase(progress, "Construct graph catalog", total=graph_count) as stage:
            def add(name: str, fn: object, kind: str, rows: int, tokens: int, fields, *, enabled=None) -> None:
                forwards[name] = fn
                signatures[name] = GraphSignature(
                    kind,
                    rows,
                    tokens,
                    tuple(fields),
                    speculation_enabled=enabled,
                )
                stage.update(advance=1)

            max_prefill_cap = max(config.prefill_capacities)
            shared_prefill_scratch = DecoderScratch.allocate(
                max_prefill_cap,
                model_cfg,
                device,
                logit_rows=1,
                compute_logits=True,
            )
            zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_prefill_scratch))
            prefill_indexer_supertile_k = 4096 if low_vram_discrete else 0

            for cap in reversed(config.prefill_capacities):
                meta = Mistral5Metadata.allocate(
                    cap,
                    1,
                    blocks,
                    device,
                    shared_page_table=True,
                    logit_rows=1,
                )
                decoder = PreparedMistral5Decoder(
                    weights,
                    pool,
                    meta,
                    mode="prefill",
                    session=session,
                    workspace=workspaces.main,
                    scratch=shared_prefill_scratch.rows(cap, logit_rows=1),
                    name=f"prefill{cap}",
                    indexer_supertile_k=prefill_indexer_supertile_k,
                )
                cleanup.decoders.append(decoder)
                batch = _Mistral5Batch(inputs, requests, meta, pool, mode="prefill")
                generations: dict[str, _PreparedTextGeneration] = {}
                for graph_kind, sample in _prefill_variants(cap, terminal_caps):
                    generations[graph_kind] = _PreparedTextGeneration(
                        decoder,
                        batch,
                        pool,
                        completion,
                        frame,
                        sequence,
                        session=session,
                        sample=sample,
                    )
                prefill_decoders[cap] = (decoder, batch, generations)

            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                for cap in reversed(config.prefill_capacities):
                    _, _, generations = prefill_decoders[cap]
                    for graph_kind, _ in _prefill_variants(cap, terminal_caps):
                        generation = generations[graph_kind]
                        name = f"{graph_kind}{cap}" + suffix
                        fwd: object = generation
                        fields = list(base_prefill_fields)
                        if enabled:
                            assert spec_ctx is not None
                            fwd = _PreparedMTPPrefill(
                                generation,
                                spec_ctx.mtp,
                                spec_ctx.draft_tables,
                                spec_ctx.spec_arena,
                            )
                            fields.append("draft_page_tables")
                        add(name, fwd, graph_kind, 1, cap, fields, enabled=enabled)

                if not enabled:
                    max_decode_cap = max(config.batch_capacities)
                    if (
                        spec_ctx is not None
                        and spec_ctx.shared_verify_scratch.embed_out.shape[0] >= max_decode_cap
                    ):
                        shared_decode_scratch = spec_ctx.shared_verify_scratch
                    else:
                        shared_decode_scratch = DecoderScratch.allocate(
                            max_decode_cap,
                            model_cfg,
                            device,
                            logit_rows=max_decode_cap,
                            compute_logits=True,
                        )
                        zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_decode_scratch))
                    for b_cap in config.batch_capacities:
                        name = f"decode{b_cap}"
                        meta = Mistral5Metadata.allocate(
                            b_cap,
                            b_cap,
                            blocks,
                            device,
                            logit_rows=b_cap,
                        )
                        decoder = PreparedMistral5Decoder(
                            weights,
                            pool,
                            meta,
                            mode="decode",
                            session=session,
                            workspace=workspaces.main,
                            scratch=shared_decode_scratch.rows(b_cap, logit_rows=b_cap),
                            name=name,
                        )
                        decode_decoders[b_cap] = decoder
                        cleanup.decoders.append(decoder)
                        batch = _Mistral5Batch(inputs, requests, meta, pool, mode="decode")
                        generation = _PreparedTextGeneration(
                            decoder,
                            batch,
                            pool,
                            completion,
                            frame,
                            sequence,
                            session=session,
                            sample=True,
                        )
                        add(name, generation, "decode", b_cap, 1, base_decode_fields, enabled=False)

            if spec_ctx is not None:
                zero_scratch_tensors.extend(_decoder_scratch_tensors(spec_ctx.shared_verify_scratch))
                zero_scratch_tensors.extend(
                    (
                        spec_ctx.shared_gdp_records.delta_cache,
                        spec_ctx.shared_gdp_records.k_cache,
                        spec_ctx.shared_gdp_records.decay_cache,
                    )
                )
                for b_cap, width in sorted(
                    config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True
                ):
                    name = f"decode{b_cap}w{width}"
                    round_op = _PreparedSpeculativeRound(spec_ctx, b_cap, width, name)
                    speculative_rounds.append(round_op)
                    cleanup.decoders.append(round_op)
                    cleanup.decoders.append(round_op.verify_decoder)
                    add(name, round_op, "speculative", b_cap, width, spec_fields, enabled=True)

            max_resume_rows = max(config.batch_capacities)
            shared_resume_hidden = torch.zeros((max_resume_rows, model_cfg.dim), dtype=torch.bfloat16, device=device)
            shared_resume_logits = torch.zeros((max_resume_rows, VOCABULARY), dtype=torch.bfloat16, device=device)
            zero_scratch_tensors.extend((shared_resume_hidden, shared_resume_logits))

            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                for b_cap in config.batch_capacities:
                    name = f"resume{b_cap}" + suffix
                    r_hidden = shared_resume_hidden[:b_cap]
                    r_logits = shared_resume_logits[:b_cap]
                    r_head = TrellisProjection(
                        r_hidden,
                        weights.lm_head,
                        r_logits,
                        session=session,
                        name=f"{name}.lm_head",
                        workspace=workspaces.main,
                    )
                    resume_heads.append(r_head)
                    resume_op = PreparedResume(
                        requests,
                        pool,
                        inputs,
                        r_head,
                        completion,
                        frame,
                        sequence,
                        rows=b_cap,
                        hidden=r_hidden,
                        logits=r_logits,
                        session=session,
                    )
                    add(name, resume_op, "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                    for mode in ("init", "restore", "snapshot"):
                        m_name = f"{mode}{b_cap}" + suffix
                        maint_op = PreparedMaintenance(
                            mode,
                            requests,
                            pool,
                            commands,
                            inputs,
                            completion,
                            frame,
                            sequence,
                            capacity=b_cap,
                            page_tokens=PAGE_TOKENS,
                            admission_buffers=None if mode == "snapshot" else admission,
                            draft_page_tables=spec_ctx.draft_tables if (enabled and spec_ctx is not None) else None,
                        )
                        m_fields = (
                            row_inputs
                            if mode == "snapshot"
                            else ("request_state_rows", *admission.__dataclass_fields__)
                        )
                        add(
                            m_name,
                            maint_op,
                            mode,
                            b_cap,
                            1,
                            (
                                *m_fields,
                                "page_tables",
                                *(("draft_page_tables",) if enabled else ()),
                                *commands.buffers(),
                            ),
                            enabled=enabled,
                        )

        torch.cuda.empty_cache()

        growth_scope = tuning_growth_bytes_override(256 << 20) if low_vram_discrete else nullcontext()
        compile_scope = worker_device_bytes_override(256 << 20) if low_vram_discrete else nullcontext()
        with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage), growth_scope:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        workspaces.release_preparation()

        def materialize() -> None:
            pool.clear_for_preparation()

        with compile_scope:
            graphs, compiled = capture_forwards(
                forwards,
                signatures,
                session=session,
                device=device,
                stream=stream,
                pool=graph_pool,
                compile_decoder=config.compile_decoder,
                progress=progress,
                cache_root=config.kernel_cache,
                retain_graphs=config.retain_graphs,
                materialize=materialize,
                warmup_storage=core_storage,
                compile_kinds=_COMPILED_KINDS,
            )
        cleanup.graphs = graphs

        session.freeze()
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        release_unused()

        converted = convert_with_config(snapshot)
        frontend_settings = prepare_frontend_settings(snapshot, converted=converted)
        assets = runtime_assets(snapshot, tokenizer=converted[0])
        model_contract = prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=VOCABULARY,
            draft_lag=1 if config.mtp else None,
            page_tokens=PAGE_TOKENS,
            replicated=True,
        )
        server_config: dict[str, object] = {
            "identity": identity,
            "model_id": snapshot.name,
            "max_sequence_tokens": config.context,
            "prefill_chunk_size": config.prefill_chunk_size,
            "pages": pages,
            "state_rows": state_rows,
            "snapshots": snapshots,
            "page_tokens": PAGE_TOKENS,
            "frontend": frontend_settings,
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "assets": assets,
            "model_contract": model_contract,
        }
        if config.mtp:
            server_config.update(
                speculative_widths=tuple(sorted({width for _, width in config.speculative_shapes})),
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active,
                    max(config.speculative_widths),
                    config.speculative_token_capacity,
                ),
                speculative_fixed_width=config.speculative_fixed_width,
            )

        free, total = torch.cuda.mem_get_info(device)
        memory = {
            "rank": 0,
            "world_size": 1,
            "device": device_ordinal,
            "weights_bytes": weights.allocated_bytes,
            "mapped_host_bytes": weights.mapped_host_bytes,
            "continuation_bytes": pool.backing.nbytes,
            "state_rows": state_rows,
            "state_row_bytes": layout.row_bytes,
            "pages": pages,
            "page_bytes": bytes_per_page,
            "page_tokens": PAGE_TOKENS,
            "kv_bytes": pages * bytes_per_page,
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": workspaces.total_bytes,
            "graphs": len(graphs),
            "prefill_capacities": config.prefill_capacities,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "headroom_bytes": config.headroom_bytes,
            "tuning": tuning,
            "compiled_decoder": config.compile_decoder,
        }

        weight_components: dict[str, str] = {
            "weights.embedding": "embedding",
            "weights.readout_logit": "readout",
            "weights.norm": "norm",
            "weights.lm_head": "lm_head",
        }
        if weights.mtp is not None:
            weight_components["weights.mtp"] = "mtp"
        rebuild_weights = declare_weights(
            {"weights": weights},
            components=weight_components,
            layers=("blocks",),
        )

        zero_tensors: list[torch.Tensor] = [
            workspaces.main.tensor,
            *zero_scratch_tensors,
            *exl3_disposable_tensors(session),
        ]
        if spec_ctx is not None:
            zero_tensors.append(spec_ctx.shared_conv_snapshot)
            zero_tensors.extend(spec_ctx.spec_arena.disposable_tensors())
            zero_tensors.extend(spec_ctx.mtp.disposable_tensors())

        class _SessionCleanup:
            def __init__(self, active_session: RecordedPreparationSession) -> None:
                self._session = active_session

            def close(self) -> None:
                release_exl3_session_state(self._session)

        decoders = tuple(
            dict.fromkeys(
                (
                    *(dec for dec, _, _ in prefill_decoders.values()),
                    *decode_decoders.values(),
                    *(round_op.verify_decoder for round_op in speculative_rounds),
                )
            )
        )
        return PreparedModel(
            rebuild_weights=rebuild_weights,
            device=device_ordinal,
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            max_active=config.max_active,
            session=session,
            server_config=server_config,
            memory_report=memory,
            close_resources=(*decoders, *speculative_rounds, _SessionCleanup(session)),
            export_zero_ranges=(*storage_ranges(zero_tensors), *completion.zero_ranges()),
            resources=(
                weights,
                pool,
                requests,
                inputs,
                admission,
                commands,
                workspaces,
                forwards,
                compiled,
                stream,
                graph_pool,
                session,
                spec_ctx,
                prefill_decoders,
                decode_decoders,
                speculative_rounds,
                resume_heads,
            ),
        )
    except BaseException:
        cleanup.close()
        raise


__all__ = [
    "BatchInputs",
    "PreparationConfig",
    "prepare",
]
