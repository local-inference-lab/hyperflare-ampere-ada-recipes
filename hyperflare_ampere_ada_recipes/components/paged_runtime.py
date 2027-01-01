# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU Helios paged state, batch unpacking, maintenance, and resume runtime.

Provides CUDA-graph-safe runtime orchestration built directly on
``ignition.components`` for capturing prefill, decode, resume, init, restore,
and snapshot graphs on Ampere (SM80/SM86) and Ada (SM89) GPUs. Supports both
plain paged caches and speculative cores that maintain a one-page-shifted
trailing draft page table.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import contextlib
from dataclasses import dataclass

import torch

from ignition.components.completion import CompletionOutputs
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import (
    AdmissionBuffers,
    DeviceRequestState,
    ERROR,
    FINISHED,
    PreparedAdmission,
    PreparedSampling,
    RUNNING,
)
from ignition.components.state import (
    PreparedRequestHistory,
    StateStorage,
    gather_rows,
    save_hidden,
    scatter_rows,
)
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.preparation.persistent import persistent_empty

DEFAULT_PAGE_TOKENS = 128
# Helios request completion error codes.
BATCH_VALIDATION_ERROR = 32
RESUME_VALIDATION_ERROR = 33
MAINTENANCE_TRANSFER_ERROR = 8
MAINTENANCE_ERROR_BASE = 64
MAINTENANCE_ADMISSION_ERROR_SHIFT = 8


class SingleGpuSession:
    """Standalone single-GPU capture session implementing Ignition's session protocol."""

    def __init__(self) -> None:
        self._graph_catalog_reported: bool = False

    def capture(self):
        return contextlib.nullcontext()

    def close(self) -> None:
        return None


def _mark_slot_errors(
    requests: DeviceRequestState,
    slots: torch.Tensor,
    bad_rows: torch.Tensor,
    error_code: int,
) -> None:
    """Transition physical slots referenced by failing active rows to ERROR deterministically.

    Reduces over physical slot indices rather than scattering by row slot IDs
    so duplicate or sentinel ``-1`` slot entries cannot race on slot 0.
    """
    slot_ids = torch.arange(requests.capacity, device=slots.device)
    bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad_rows[None, :]).any(1)
    requests.status.copy_(torch.where(bad_slots, ERROR, requests.status))
    requests.error_code.copy_(torch.where(bad_slots, error_code, requests.error_code))


@dataclass(frozen=True)
class PagedStateStorage(StateStorage):
    """Continuation rows paired with dynamically sized Helios KV page regions."""

    pages: dict[str, torch.Tensor]
    reserved_backing: torch.Tensor

    @classmethod
    def allocate(
        cls,
        layout,
        page_specs: Iterable[tuple[str, tuple[int, ...]]],
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> PagedStateStorage:
        if type(pages) is not int or pages <= 0:
            raise ValueError("cache requires positive logical page capacity")
        maximum = pages if storage is None else maximum_pages
        if type(maximum) is not int or maximum < pages:
            raise ValueError("virtual cache extent must cover prepared physical pages")
        backing = StateStorage.allocate(
            layout,
            slots,
            device,
            storage=storage,
            maximum_slots=maximum_rows,
            backed_slots=backed_slots,
        )
        regions: dict[str, torch.Tensor] = {}
        for name, shape in page_specs:
            if storage is None:
                regions[name] = torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
            else:
                regions[name] = storage.device_allocate(
                    name,
                    (maximum, *shape),
                    torch.uint8,
                    group="KV_PAGES",
                    maximum=maximum,
                    units=pages,
                )
        backing.memory_capacity[1] = pages
        reserved = backing.backing
        if storage is not None:
            from ignition.preparation.storage_views import tensor_from_pointer

            region = next(r for r in storage.dynamic_regions if r.address == backing.backing.data_ptr())
            reserved = tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=backing.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions, reserved)

    def reserved_region(self, name: str) -> torch.Tensor:
        region = self.layout.region(name)
        return (
            self.reserved_backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(self.reserved_backing.shape[0], *region.shape)
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.reserved_region("last_hidden")

    def partial_pages(self):
        return self.pages.items()

    def clear_for_preparation(self) -> None:
        """Zero only the physically backed continuation rows and KV pages.

        Restricts writes to ``memory_capacity`` prefixes so unmapped VMM tails
        in dynamically grown storage remain untouched.
        """
        backed_rows = min(int(self.memory_capacity[0].item()), int(self.backing.shape[0]))
        if backed_rows > 0:
            self.backing[:backed_rows].zero_()
        backed_pages = int(self.memory_capacity[1].item())
        if backed_pages > 0:
            for page_tensor in self.pages.values():
                count = min(backed_pages, int(page_tensor.shape[0]))
                if count > 0:
                    page_tensor[:count].zero_()


@dataclass(frozen=True)
class BatchInputs:
    """Host-uploaded Helios 1D text execution inputs bound into captured graphs.

    Speculative recipes may also bind ``draft_page_tables`` with shape
    ``[capacity, draft_blocks]``; plain recipes leave ``draft_page_tables`` as
    ``None`` and omit it from ``buffers()``.
    """

    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    request_state_rows: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    draft_page_tables: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device: torch.device | str,
        *,
        capacity: int,
        draft_blocks: int | None = None,
    ) -> BatchInputs:
        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            tensor = persistent_empty(shape, dtype=dtype, device=device)
            tensor.zero_()
            return tensor

        if draft_blocks is not None and (type(draft_blocks) is not int or draft_blocks <= 0):
            raise ValueError("draft_blocks must be a positive integer or None")

        return cls(
            row_slot_ids=zeros((capacity,), torch.int32).fill_(-1),
            row_generations=zeros((capacity,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            request_state_rows=zeros((capacity, 8), torch.int64),
            page_tables=zeros((capacity, blocks), torch.int32).fill_(-1),
            sample_enabled=zeros((capacity,), torch.int32),
            query_lengths=zeros((capacity,), torch.int32),
            token_ids=zeros((tokens,), torch.int64),
            draft_page_tables=(
                None
                if draft_blocks is None
                else zeros((capacity, draft_blocks), torch.int32).fill_(-1)
            ),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: value
            for name in self.__dataclass_fields__
            if (value := getattr(self, name)) is not None
        }


@dataclass(frozen=True)
class Metadata:
    """Per-graph unpacked batch metadata consumed by decoder and attention layers."""

    live_counts: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    query_start_loc: torch.Tensor
    token_ids: torch.Tensor
    positions: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    sample_indices: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        rows: int,
        blocks: int,
        device: torch.device | str,
        *,
        buffers=None,
        samples: int | None = None,
    ) -> Metadata:
        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return torch.zeros(shape, dtype=dtype, device=device)

        sample_count = rows if samples is None else int(samples)
        return cls(
            live_counts=zeros((1,), torch.int32),
            starts=zeros((rows,), torch.int32),
            lengths=zeros((rows,), torch.int32),
            query_start_loc=zeros((rows + 1,), torch.int32),
            token_ids=zeros((tokens,), torch.int64),
            positions=zeros((tokens,), torch.int64),
            requests=zeros((tokens,), torch.int64),
            state_rows=zeros((rows,), torch.int64),
            page_table=zeros((rows, blocks), torch.int32),
            token_page_table=zeros((tokens, blocks), torch.int32),
            sample_indices=zeros((sample_count,), torch.int64),
        )


class PreparedBatch:
    """Single-GPU Helios batch validator and metadata unpacker for prefill and decode.

    The optional ``validate_prefill`` hook receives the full
    ``inp.token_ids[: self.tokens]`` slice, which can include padding beyond
    ``nonneg_lengths[0]``, and the clamped query lengths. Callers must use
    ``lengths`` to slice tokens before token-dependent validation.
    """

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: Metadata,
        *,
        mode: str,
        pool: PagedStateStorage,
        page_tokens: int | None = None,
        validate_prefill: Callable | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedBatch requires mode 'prefill' or 'decode', got {mode!r}")
        if validate_prefill is not None and mode != "prefill":
            raise ValueError("PreparedBatch validate_prefill requires mode 'prefill'")
        resolved_page_tokens = (
            getattr(pool, "page_tokens", DEFAULT_PAGE_TOKENS) if page_tokens is None else page_tokens
        )
        if type(resolved_page_tokens) is not int or resolved_page_tokens <= 0:
            raise ValueError("PreparedBatch requires a positive integer page_tokens")
        self.inputs = inputs
        self.requests = requests
        self.metadata = metadata
        self.mode = mode
        self.pool = pool
        self.page_tokens = resolved_page_tokens
        self.validate_prefill = validate_prefill
        self.rows = int(metadata.starts.numel())
        self.tokens = int(metadata.token_ids.numel())
        self.capacity = int(requests.capacity)
        if mode == "prefill" and self.rows != 1:
            raise ValueError("PreparedBatch prefill mode requires rows == 1")
        if mode == "decode" and self.tokens != self.rows:
            raise ValueError("PreparedBatch decode mode requires tokens == rows")

    def begin(self) -> Metadata:
        r = self.requests
        inp = self.inputs
        m = self.metadata
        device = m.starts.device

        slots = inp.row_slot_ids[: self.rows].long()
        gens = inp.row_generations[: self.rows]
        row_ids = torch.arange(self.rows, device=device)
        safe_slots = slots.clamp(0, self.capacity - 1)
        submitted = row_ids < inp.live_rows[0]
        resident = submitted & (slots >= 0) & (slots < self.capacity) & (gens == r.generation[safe_slots])
        present = resident & (r.status[safe_slots] == RUNNING)
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1

        live_rows_valid = (inp.live_rows[0] >= 0) & (inp.live_rows[0] <= self.rows)
        raw_lengths = (
            inp.query_lengths[: self.rows].long()
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int64, device=device)
        )
        nonneg_lengths = raw_lengths.clamp_min(0)
        consumed = r.consumed_tokens[safe_slots]
        end = consumed + raw_lengths
        step_capacity = self.tokens if self.mode == "prefill" else 1

        blocks = int(inp.page_tables.shape[1])
        block_ids = torch.arange(blocks, device=device)
        pages = inp.page_tables[safe_slots]
        required_pages = (end[:, None] + self.page_tokens - 1) // self.page_tokens
        page_bounds_ok = (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids[None, :] >= required_pages)
        ).all(1)

        state_row = inp.request_state_rows[safe_slots, 0]
        state_row_ok = (state_row > 0) & (state_row < self.pool.memory_capacity[0])

        pending = r.pending_token[safe_slots]
        valid = (
            (~duplicate)
            & live_rows_valid
            & (raw_lengths > 0)
            & (raw_lengths <= step_capacity)
            & (consumed >= 0)
            & (end <= blocks * self.page_tokens)
            & page_bounds_ok
            & state_row_ok
        )
        if self.mode == "decode":
            valid = valid & (pending >= 0) & (pending < r.vocab_size)
        else:
            tok_ids = torch.arange(self.tokens, device=device)
            tokens = inp.token_ids[: self.tokens]
            token_invalid = ((tokens < 0) | (tokens >= r.vocab_size)) & (tok_ids < nonneg_lengths[0])
            valid = valid & (pending < 0) & (~token_invalid.any())
            if self.validate_prefill is not None:
                valid = valid & self.validate_prefill(tokens, nonneg_lengths)

        bad = present & (~valid)
        _mark_slot_errors(r, slots, bad, BATCH_VALIDATION_ERROR)
        active = present & valid

        state_rows = torch.where(active, state_row, torch.zeros_like(state_row))
        page_table = torch.where(active[:, None], pages, torch.full_like(pages, -1))
        m.state_rows.copy_(state_rows)
        m.page_table.copy_(page_table)
        m.starts.copy_(torch.where(active, consumed.to(torch.int32), torch.zeros_like(m.starts)))

        if self.mode == "decode":
            lengths = active.to(torch.int32)
            ends = torch.cumsum(lengths, dim=0, dtype=torch.int32)
            m.lengths.copy_(lengths)
            m.query_start_loc[0].zero_()
            m.query_start_loc[1:].copy_(ends)
            m.live_counts[0].copy_(ends[-1])
            offsets = torch.arange(self.tokens, device=device)
            live = offsets < ends[-1]
            # Compact active decode tokens into [0, live_count) so inactive earlier
            # rows do not leave gaps in token_ids, positions, or sample_indices.
            req_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
            m.requests.copy_(req_idx)
            m.token_ids.copy_(torch.where(live, pending[req_idx], torch.zeros_like(req_idx)))
            m.positions.copy_(torch.where(live, consumed[req_idx], torch.full_like(req_idx, -1)))
            m.token_page_table.copy_(page_table[req_idx])
            m.sample_indices.copy_((ends.long() - 1).clamp(0, self.tokens - 1))
        else:
            length = torch.where(active, inp.query_lengths[:1].to(torch.int32), torch.zeros_like(m.lengths))
            m.lengths.copy_(length)
            m.query_start_loc[0].zero_()
            m.query_start_loc[1].copy_(length[0])
            tok_ids = torch.arange(self.tokens, device=device)
            active_tok = tok_ids < length[0]
            m.token_ids.copy_(torch.where(active_tok, inp.token_ids[: self.tokens], torch.zeros_like(tok_ids)))
            m.positions.copy_(
                torch.where(
                    active_tok,
                    m.starts[0].long() + tok_ids,
                    torch.full_like(tok_ids, -1),
                )
            )
            m.requests.zero_()
            m.token_page_table.copy_(page_table[0:1].expand(self.tokens, -1))
            m.sample_indices[0].copy_((length[0].long() - 1).clamp_min(0))
            m.live_counts[0].copy_(length[0])
        return m

    def finish(self, metadata: Metadata) -> None:
        r = self.requests
        inp = self.inputs
        device = metadata.lengths.device
        slots = inp.row_slot_ids[: self.rows].long()
        active = metadata.lengths > 0

        slot_ids = torch.arange(self.capacity, device=device)
        matches = (slot_ids[:, None] == slots[None, :]) & active[None, :]
        slot_active = matches.any(1)
        delta = (matches.to(torch.int64) * metadata.lengths.long()[None, :]).sum(1)
        r.consumed_tokens.copy_(torch.where(slot_active, r.consumed_tokens + delta, r.consumed_tokens))
        r.pending_token.copy_(torch.where(slot_active, -1, r.pending_token))

        safe_slots = slots.clamp(0, self.capacity - 1)
        new_consumed = r.consumed_tokens[safe_slots]
        scatter_rows(
            new_consumed.unsqueeze(-1),
            metadata.state_rows,
            self.pool.reserved_region("consumed_tokens"),
            active,
            memory_capacity=self.pool.memory_capacity,
        )


def stage_windows(
    history: torch.Tensor,
    values: torch.Tensor,
    output: torch.Tensor,
    metadata: Metadata,
) -> None:
    """Linearize circular sliding-window prefixes and append current prefill tokens."""
    m = metadata
    rows, window = m.starts.numel(), history.shape[1]
    capacity = output.shape[0] * output.shape[1] // rows
    offsets = torch.arange(capacity, device=values.device)[None, :]
    first = (m.starts - window).clamp_min(0)[:, None]
    positions = first + offsets
    previous = history[m.state_rows[:, None], positions.remainder(window)].to(values.dtype)
    indices = (m.query_start_loc[:-1, None] + positions - m.starts[:, None]).clamp(0, values.shape[0] - 1)
    current = values[indices]
    valid = (m.lengths[:, None] > 0) & (positions < (m.starts + m.lengths)[:, None])
    staged = torch.where(
        valid[:, :, None, None],
        torch.where((positions < m.starts[:, None])[:, :, None, None], previous, current),
        0,
    )
    if output.dtype == torch.float8_e4m3fn:
        staged = staged.clamp(-448.0, 448.0)
    output.view(rows, capacity, *values.shape[1:]).copy_(staged.to(output.dtype))


def commit_window(
    history: torch.Tensor,
    values: torch.Tensor,
    row: torch.Tensor,
    start: torch.Tensor,
    length: torch.Tensor,
) -> None:
    """Commit the trailing sliding-window tokens into circular continuation slots."""
    offsets = torch.arange(history.shape[1], device=values.device)
    end = start + length
    positions = end - 1 - (end - 1 - offsets).remainder(history.shape[1])
    current = values[(positions - start).clamp(0, values.shape[0] - 1)]
    rows = row.expand_as(offsets)
    previous = history[rows, offsets].to(values.dtype)
    committed = torch.where(((positions >= start) & (positions < end))[:, None, None], current, previous)
    if history.dtype == torch.float8_e4m3fn:
        committed = committed.clamp(-448.0, 448.0)
    history[rows, offsets] = committed.to(history.dtype)


class PreparedGeneration:
    """Single-GPU prefill or decode forward with sampling and state completion."""

    def __init__(
        self,
        decoder,
        batch: PreparedBatch,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        session=None,
    ) -> None:
        self.decoder = decoder
        self.batch = batch
        self.sequence = sequence
        self._rows = batch.rows
        b = batch.inputs
        self.completion = PreparedSampling(
            decoder.scratch.logits,
            batch.requests,
            b.row_slot_ids[: self._rows],
            b.row_generations[: self._rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[: self._rows],
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.compilation_variant = (
            "sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample"
        )

    def __call__(self) -> None:
        metadata = self.batch.begin()
        b = self.batch.inputs
        publish_single_token_grammar_proposals(
            self.batch.requests,
            b.row_slot_ids[: self._rows],
            b.row_generations[: self._rows],
            b.live_rows,
            self.sequence,
        )
        hidden, logits = self.decoder(metadata)
        save_hidden(
            hidden,
            self.decoder.pool.last_hidden,
            metadata.state_rows,
            metadata.lengths > 0,
        )
        self.batch.finish(metadata)
        self.completion.run(logits)


def _stage_and_agree_maintenance(
    *,
    mode: str,
    slots: torch.Tensor,
    epochs: torch.Tensor,
    count: torch.Tensor,
    commands: StateCommands,
    requests: DeviceRequestState,
    request_state_rows: torch.Tensor,
    admission_errors: torch.Tensor | None,
    capacity: int,
) -> None:
    """Validate single-GPU maintenance commands and fold failures into transfer/admission errors."""
    num_slots = int(requests.capacity)
    device = commands.errors.device
    rows = torch.arange(num_slots, device=device)

    cmd_count = count[0]
    state_count = commands.num_ops[0]
    slots_i64 = slots.long()
    safe_slots = slots_i64.clamp(0, num_slots - 1)
    present = (rows < cmd_count) | (rows < state_count)
    valid_slot = (slots_i64 >= 0) & (slots_i64 < num_slots)
    state = torch.where(valid_slot, request_state_rows[safe_slots, 0], torch.zeros_like(slots_i64))

    valid = (
        (cmd_count >= 0)
        & (cmd_count <= capacity)
        & (cmd_count == state_count)
        & valid_slot
        & (epochs > 0)
        & (state > 0)
        & (commands.request_slots == slots_i64)
    )
    if mode == "snapshot":
        gen_at_slot = torch.where(valid_slot, requests.generation[safe_slots], torch.zeros_like(epochs))
        status_at_slot = torch.where(
            valid_slot,
            requests.status[safe_slots],
            torch.zeros_like(commands.operation),
        )
        duplicates = ((rows[None, :] < cmd_count) & (slots_i64[None, :] == slots_i64[:, None])).sum(1)
        valid = (
            valid
            & (commands.operation == 0)
            & (commands.source_slots == state)
            & (commands.destination_slots > 0)
            & (commands.destination_slots != commands.source_slots)
            & (epochs == gen_at_slot)
            & ((status_at_slot == RUNNING) | (status_at_slot == FINISHED))
            & (duplicates == 1)
        )
    else:
        expected_op = 1 if mode == "init" else 0
        source_ok = (
            (commands.source_slots == -1)
            if mode == "init"
            else ((commands.source_slots > 0) & (commands.source_slots != commands.destination_slots))
        )
        valid = (
            valid
            & (commands.destination_slots == state)
            & (commands.operation == expected_op)
            & source_ok
        )
        if admission_errors is not None:
            valid = valid & (admission_errors == 0)

    bad = (commands.errors != 0) | (present & (~valid))
    error = torch.where(bad, MAINTENANCE_TRANSFER_ERROR, 0).to(torch.int32)
    commands.errors.copy_(error)
    if admission_errors is not None:
        admission_errors.copy_(error << MAINTENANCE_ADMISSION_ERROR_SHIFT)


def _write_maintenance_completions(
    records: torch.Tensor,
    frame: torch.Tensor,
    sequence: torch.Tensor,
    slots: torch.Tensor,
    epochs: torch.Tensor,
    count: torch.Tensor,
    errors: torch.Tensor,
    requests: DeviceRequestState,
    *,
    capacity: int,
) -> None:
    """Write Helios completion records for init, restore, and snapshot transitions.

    Matches the int64 field layout produced by ``ignition.components.sampling._write_completion``
    when no token is emitted (``token = -1``, ``emitted_count = 0``).
    """
    device = records.device
    num_slots = int(requests.capacity)
    record_fields = int(records.shape[2])
    slot_ids = torch.arange(num_slots, device=device)
    rows = torch.arange(num_slots, device=device)

    matches = (
        (rows[None, :] < capacity)
        & (rows[None, :] < count[0])
        & (slots.long()[None, :] == slot_ids[:, None])
    )
    active = matches.any(1)
    first_row = torch.where(matches, rows[None, :], num_slots).amin(1).clamp(max=num_slots - 1)

    row_epoch = epochs[first_row]
    row_error = errors[first_row].long()
    epoch = torch.where(active, row_epoch, torch.zeros_like(row_epoch))

    gen_match = active & (row_epoch == requests.generation)
    consumed = torch.where(gen_match, requests.consumed_tokens, torch.zeros_like(requests.consumed_tokens))
    generated = torch.where(gen_match, requests.generated_tokens, torch.zeros_like(requests.generated_tokens))
    status = torch.where(gen_match, requests.status.long(), torch.zeros_like(epoch))
    code = torch.where(gen_match, requests.error_code.long(), torch.zeros_like(epoch))

    failed = active & (row_error != 0)
    status = torch.where(failed, torch.full_like(status, ERROR), status)
    code = torch.where(failed, MAINTENANCE_ERROR_BASE + row_error, code)
    consumed = torch.where(failed, torch.zeros_like(consumed), consumed)
    generated = torch.where(failed, torch.zeros_like(generated), generated)

    out = torch.zeros((num_slots, record_fields), dtype=torch.int64, device=device)
    out[:, 0] = epoch
    out[:, 1] = torch.where(active, sequence[0].expand(num_slots), torch.zeros_like(epoch))
    out[:, 2] = consumed
    out[:, 3] = generated
    out[:, 4] = -1
    out[:, 5] = status
    out[:, 6] = code
    out[:, 12] = -1
    out[:, 13] = torch.where(active, (consumed - 1).clamp_min(0), torch.zeros_like(consumed))
    out[:, 15] = 1
    if record_fields > 16:
        out[:, 16:] = -1

    frame_idx = frame.long().clamp(0, records.shape[0] - 1)
    records.index_copy_(0, frame_idx, out.unsqueeze(0))


class PreparedMaintenance:
    """Single-GPU init, restore, and snapshot state-transfer graph.

    When ``draft_page_tables`` is provided, transfers include the pool's
    trailing draft pages (via ``trailing_pages`` or ``pool.draft_pages()``).
    When ``draft_page_tables`` is ``None``, regions whose names start with
    ``"mtp."`` are excluded from row copies so plain maintenance graphs leave
    uninitialized draft regions untouched.
    """

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: PagedStateStorage,
        commands: StateCommands,
        inputs: BatchInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        capacity: int,
        page_tokens: int,
        admission_buffers: AdmissionBuffers | None = None,
        draft_page_tables: torch.Tensor | None = None,
        trailing_pages: Iterable[tuple[str, torch.Tensor]] | None = None,
        excluded_regions: Iterable[str] | None = None,
    ) -> None:
        if mode not in ("init", "restore", "snapshot"):
            raise ValueError(f"PreparedMaintenance requires init, restore, or snapshot, got {mode!r}")
        if type(capacity) is not int or not 1 <= capacity <= requests.capacity:
            raise ValueError("PreparedMaintenance capacity must fit request storage")
        self.mode = mode
        self.requests = requests
        self.pool = pool
        self.commands = commands
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.capacity = capacity
        self.snapshot = mode == "snapshot"
        self.draft_page_tables = draft_page_tables

        if self.snapshot:
            self.slots = inputs.row_slot_ids
            self.epochs = inputs.row_generations
            self.count = inputs.live_rows
            self.admission = None
        else:
            if admission_buffers is None:
                raise ValueError("init and restore maintenance require admission_buffers")
            self.slots = admission_buffers.admission_slots
            self.epochs = admission_buffers.admission_generations
            self.count = admission_buffers.admission_count
            self.admission = PreparedAdmission(
                requests,
                admission_buffers,
                completion,
                frame,
                sequence,
                capacity=capacity,
            )
            self.admission.prepare()
            self.admission.functional()

        target_pages = (
            tuple(pool.target_partial_pages())
            if hasattr(pool, "target_partial_pages")
            else tuple(pool.partial_pages())
        )
        if trailing_pages is not None:
            resolved_trailing_pages = tuple(trailing_pages)
        elif draft_page_tables is not None and hasattr(pool, "draft_pages"):
            resolved_trailing_pages = tuple(pool.draft_pages())
        else:
            resolved_trailing_pages = ()

        if excluded_regions is not None:
            resolved_excluded = tuple(excluded_regions)
        elif draft_page_tables is None:
            resolved_excluded = tuple(
                region.name
                for region in pool.layout.regions
                if region.name.startswith("mtp.")
            )
        else:
            resolved_excluded = ()

        self.transfer = PreparedStateTransfer(
            pool,
            commands,
            inputs.page_tables,
            pages=target_pages,
            page_tokens=page_tokens,
            state_rows=inputs.request_state_rows,
            requests=requests,
            trailing_pages=resolved_trailing_pages,
            trailing_tables=draft_page_tables,
            excluded_regions=resolved_excluded,
        )
        self.transfer.prepare()
        self.history = PreparedRequestHistory(
            pool,
            requests,
            commands,
            snapshot=self.snapshot,
        )

    def __call__(self) -> None:
        self.transfer.validate()
        admission_errors = self.admission.validate() if self.admission is not None else None
        _stage_and_agree_maintenance(
            mode=self.mode,
            slots=self.slots,
            epochs=self.epochs,
            count=self.count,
            commands=self.commands,
            requests=self.requests,
            request_state_rows=self.inputs.request_state_rows,
            admission_errors=admission_errors,
            capacity=self.capacity,
        )
        if self.snapshot:
            self.history()
        self.transfer.apply()
        if not self.snapshot:
            self.history()
            assert self.admission is not None
            self.admission.apply(admission_errors)
        _write_maintenance_completions(
            self.completion.records,
            self.frame,
            self.sequence,
            self.slots,
            self.epochs,
            self.count,
            self.commands.errors,
            self.requests,
            capacity=self.capacity,
        )


class PreparedResume:
    """Sample from saved hidden vectors on an exact cached prefix without consuming tokens."""

    def __init__(
        self,
        requests: DeviceRequestState,
        pool: PagedStateStorage,
        inputs: BatchInputs,
        projection_fn: Callable[[torch.Tensor], torch.Tensor],
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        rows: int,
        hidden: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        session=None,
    ) -> None:
        self.requests = requests
        self.pool = pool
        self.inputs = inputs
        self.projection_fn = projection_fn
        self.sequence = sequence
        self._rows = rows
        device = pool.backing.device
        expected_hidden = (rows, pool.last_hidden.shape[1])
        expected_logits = (rows, requests.vocab_size)
        if hidden is not None:
            if (
                tuple(hidden.shape) != expected_hidden
                or hidden.dtype != torch.bfloat16
                or hidden.device != device
            ):
                raise ValueError(
                    f"PreparedResume hidden must have shape {expected_hidden}, dtype bfloat16, device {device}"
                )
            self.hidden = hidden
        else:
            self.hidden = torch.zeros(expected_hidden, dtype=torch.bfloat16, device=device)
        if logits is not None:
            if (
                tuple(logits.shape) != expected_logits
                or logits.dtype != torch.bfloat16
                or logits.device != device
            ):
                raise ValueError(
                    f"PreparedResume logits must have shape {expected_logits}, dtype bfloat16, device {device}"
                )
            sampling_logits = logits
        else:
            sampling_logits = torch.zeros(expected_logits, dtype=torch.bfloat16, device=device)
        self.logits = logits
        self.completion = PreparedSampling(
            sampling_logits,
            requests,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            completion,
            frame,
            sequence,
        )
        self.completion.prepare()
        self.completion.functional(session=session)
        self.compilation_variant = (
            "sample.g" if getattr(self.completion, "grammar_delivery", None) is not None else "sample"
        )

    def __call__(self) -> None:
        r = self.requests
        inp = self.inputs
        slots = inp.row_slot_ids[: self._rows].long()
        gens = inp.row_generations[: self._rows]
        device = slots.device
        row_ids = torch.arange(self._rows, device=device)
        safe = slots.clamp(0, r.capacity - 1)
        submitted = row_ids < inp.live_rows[0]
        resident = submitted & (slots >= 0) & (slots < r.capacity) & (gens == r.generation[safe])
        present = resident & (r.status[safe] == RUNNING)
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        live_rows_valid = (inp.live_rows[0] >= 0) & (inp.live_rows[0] <= self._rows)
        state_rows = inp.request_state_rows[safe, 0]
        state_valid = (state_rows > 0) & (state_rows < self.pool.memory_capacity[0])
        valid = (
            present
            & live_rows_valid
            & (~duplicate)
            & state_valid
            & (r.consumed_tokens[safe] > 0)
            & (r.pending_token[safe] < 0)
        )
        bad = present & (~valid)
        _mark_slot_errors(r, slots, bad, RESUME_VALIDATION_ERROR)
        safe_state_rows = torch.where(valid, state_rows, torch.zeros_like(state_rows))
        gather_rows(self.pool.last_hidden, safe_state_rows, self.hidden)
        hidden = torch.where(valid[:, None], self.hidden, self.hidden.new_zeros(()))
        publish_single_token_grammar_proposals(
            self.requests,
            inp.row_slot_ids[: self._rows],
            inp.row_generations[: self._rows],
            inp.live_rows,
            self.sequence,
        )
        logits = self.projection_fn(hidden)
        self.completion.run(logits)


__all__ = [
    "BATCH_VALIDATION_ERROR",
    "BatchInputs",
    "DEFAULT_PAGE_TOKENS",
    "MAINTENANCE_ADMISSION_ERROR_SHIFT",
    "MAINTENANCE_ERROR_BASE",
    "MAINTENANCE_TRANSFER_ERROR",
    "Metadata",
    "PagedStateStorage",
    "PreparedBatch",
    "PreparedGeneration",
    "PreparedMaintenance",
    "PreparedResume",
    "RESUME_VALIDATION_ERROR",
    "SingleGpuSession",
    "commit_window",
    "stage_windows",
]
