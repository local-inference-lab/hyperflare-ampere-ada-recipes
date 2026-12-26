# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 Mistral 5 40-block hybrid decoder for EXL3 checkpoints on Ampere and Ada."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import embedding as b12x_embedding

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3EmbeddingWeight,
    EXL3TrellisWeight,
    PreparedEXL3Embedding,
    TrellisProjection,
)

from .attention import PreparedSparseMQA, SparseMQAMetadata, SparseMQAScratch
from .config import FusedBlockSpec, Mistral5Config
from .gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    GDPScratch,
    PreparedGDP,
    run_gdp_multi_layer_commit,
)
from .mlp import PreparedUngatedMLP, UngatedMLPScratch, UngatedMLPWeights
from .moe import LatentMoEScratch, PreparedLatentMoE
from .pool import PAGE_TOKENS, Mistral5StatePool
from .weights import BlockWeights, LatentMoEWeights, Mistral5Weights
from .wide_residual import (
    PreparedWideWriteDualRead,
    _expand_embedding_kernel,
    _num_warps_for_block,
)


class PreparedEmbedding:
    """Unified CUDA-graph-safe embedding lookup supporting EXL3 4-bit and BF16 tables.

    Dispatches ``EXL3EmbeddingWeight`` to ``PreparedEXL3Embedding`` and BF16
    ``torch.Tensor`` (resident in GPU VRAM or pinned ``mapped_host`` memory) to
    ``b12x.sequence.embedding``.
    """

    def __init__(
        self,
        weight: EXL3EmbeddingWeight | torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        num_rows: torch.Tensor | None = None,
    ) -> None:
        self.weight = weight
        self.ids: torch.Tensor | None = ids
        self.output: torch.Tensor | None = output
        self.num_rows: torch.Tensor | None = num_rows
        self.output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None
        if isinstance(weight, EXL3EmbeddingWeight):
            self._exl3: PreparedEXL3Embedding | None = PreparedEXL3Embedding(
                weight, ids, output, session=session, name=name, num_rows=num_rows
            )
            self.plan = None
            return
        self._exl3 = None
        if not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"{name}: expected EXL3EmbeddingWeight or torch.Tensor, got {type(weight).__name__}"
            )
        query = b12x_embedding.query_from_call(weight, ids, out=output, num_rows=num_rows)
        self.plan = b12x_embedding.plan(query, device=output.device)

        def _prepare(state):
            prime_ids = torch.zeros_like(ids)
            prime_num_rows = None if num_rows is None else torch.zeros_like(num_rows)
            return PreparedCall(
                run=lambda: state.run(weight, prime_ids, out=output, num_rows=prime_num_rows)
            )

        declare(session, (self.plan.request(name=name, prepare_call=_prepare),))

    def functional(
        self, *, session: PreparationSession, dynamic_inputs: bool = False
    ) -> PreparedEmbedding:
        if self._exl3 is not None:
            self._exl3.functional(session=session, dynamic_inputs=dynamic_inputs)
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                tuple(self.output.stride()),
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
    ) -> torch.Tensor:
        if self._exl3 is not None:
            return self._exl3(ids, token_ids=token_ids, num_rows=num_rows)
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        resolved_ids = self.ids if ids is None else ids
        assert resolved_ids is not None
        resolved_num_rows = self.num_rows if num_rows is None else num_rows
        output = self.output
        if output is None:
            assert self.output_layout is not None
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=resolved_ids.device)
        if resolved_num_rows is not None:
            output.zero_()
        assert self.plan is not None
        return b12x_embedding.run(
            self.weight, resolved_ids, out=output, num_rows=resolved_num_rows, plan=self.plan
        )


@triton.jit
def _gather_rows_bf16_kernel(
    src_ptr,
    indices_ptr,
    dst_ptr,
    src_row_stride: tl.constexpr,
    dst_row_stride: tl.constexpr,
    SRC_ROWS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(indices_ptr + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    valid = (idx >= 0) & (idx < SRC_ROWS)
    val = tl.load(src_ptr + idx * src_row_stride + cols, mask=mask & valid, other=0.0)
    tl.store(dst_ptr + row * dst_row_stride + cols, val, mask=mask)


@dataclass(frozen=True)
class DecoderWorkspaces:
    """Single-GPU scratch arena owned across prepared Mistral 5 decoder and MTP graphs."""

    main: ScratchArena

    @classmethod
    def create(cls, device: torch.device | str) -> DecoderWorkspaces:
        return cls(main=ScratchArena(device))

    def finalize(self) -> None:
        self.main.finalize()

    def freeze(self) -> None:
        self.main.freeze()

    def release_preparation(self) -> None:
        self.main.release_preparation()

    @property
    def total_bytes(self) -> int:
        return int(self.main.tensor.nbytes)


@dataclass(frozen=True)
class Mistral5Metadata:
    """Fixed-address device metadata for one TP=1 Mistral 5 decoder pass."""

    token_ids: torch.Tensor
    gdp: GDPMetadata
    sparse_mqa: SparseMQAMetadata
    logit_row_indices: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        max_seqs: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        *,
        shared_page_table: bool = False,
        token_page_table: torch.Tensor | None = None,
        checkpoint_export: bool = False,
        use_active_width: bool = False,
        logit_rows: int | None = None,
    ) -> Mistral5Metadata:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        if logit_rows is not None and (type(logit_rows) is not int or not 0 < logit_rows <= tokens):
            raise ValueError(f"logit_rows must be an integer in (0, {tokens}], got {logit_rows!r}")
        return cls(
            token_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            gdp=GDPMetadata.allocate(max_seqs, device, checkpoint_export=checkpoint_export),
            sparse_mqa=SparseMQAMetadata.allocate(
                tokens,
                max_seqs,
                max_pages_per_seq,
                device,
                shared_page_table=shared_page_table,
                token_page_table=token_page_table,
                use_active_width=use_active_width,
            ),
            logit_row_indices=(
                torch.zeros((logit_rows,), dtype=torch.int64, device=device) if logit_rows is not None else None
            ),
        )

    def clear(self) -> None:
        """Reset metadata buffers to zero live tokens and sequences."""
        self.token_ids.zero_()
        self.gdp.clear()
        self.sparse_mqa.clear()
        if self.logit_row_indices is not None:
            self.logit_row_indices.zero_()

    def populate_single_sequence(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        start_pos: int = 0,
        state_slot: int = 1,
        page_ids: Sequence[int] | torch.Tensor | None = None,
        fresh: bool | None = None,
        accepted_tokens: int = 1,
        initial_state_slot: int | None = None,
        checkpoint_slot: int | None = None,
        checkpoint_offset: int | None = None,
    ) -> int:
        """Populate metadata buffers for one live sequence at ``start_pos``."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            ids = torch.tensor(list(token_ids), dtype=torch.int32, device=self.token_ids.device)
        count = int(ids.numel())
        cap = int(self.token_ids.numel())
        if count <= 0 or count > cap:
            raise ValueError(f"Sequence token count {count} must lie in [1, {cap}]")
        if start_pos < 0:
            raise ValueError(f"start_pos must be nonnegative, got {start_pos}")
        if state_slot <= 0:
            raise ValueError(f"state_slot must be positive, got {state_slot}")

        self.clear()
        self.token_ids[:count].copy_(ids)

        is_fresh = (start_pos == 0) if fresh is None else bool(fresh)
        init_slot = (0 if is_fresh else state_slot) if initial_state_slot is None else int(initial_state_slot)

        self.gdp.query_start_loc[0] = 0
        self.gdp.query_start_loc[1:] = count
        self.gdp.state_slot_ids[0] = state_slot
        self.gdp.state_is_fresh[0] = is_fresh
        self.gdp.num_accepted_tokens[0] = int(accepted_tokens)
        self.gdp.initial_state_indices[0] = init_slot
        self.gdp.final_state_indices[0] = state_slot
        self.gdp.num_seqs[0] = 1
        self.gdp.num_tokens[0] = count
        if self.gdp.checkpoint_state_indices is not None and checkpoint_slot is not None:
            self.gdp.checkpoint_state_indices[0] = int(checkpoint_slot)
        if self.gdp.checkpoint_offsets is not None and checkpoint_offset is not None:
            self.gdp.checkpoint_offsets[0] = int(checkpoint_offset)

        total_len = start_pos + count
        needed_pages = (total_len + PAGE_TOKENS - 1) // PAGE_TOKENS
        table_width = int(self.sparse_mqa.page_table.shape[1])
        if needed_pages > table_width:
            raise ValueError(
                f"Sequence length {total_len} needs {needed_pages} pages, exceeding table width {table_width}"
            )
        if page_ids is None:
            pages_t = torch.arange(needed_pages, dtype=torch.int32, device=self.token_ids.device)
        elif isinstance(page_ids, torch.Tensor):
            pages_t = page_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            pages_t = torch.tensor(list(page_ids), dtype=torch.int32, device=self.token_ids.device)
        if int(pages_t.numel()) < needed_pages:
            raise ValueError(f"Provided {pages_t.numel()} page IDs, but {needed_pages} are needed")

        self.sparse_mqa.page_table[0, :needed_pages].copy_(pages_t[:needed_pages])
        if not self.sparse_mqa.shared_page_table:
            self.sparse_mqa.token_page_table[:count, :needed_pages].copy_(
                pages_t[:needed_pages].unsqueeze(0).expand(count, -1)
            )
        positions = torch.arange(start_pos, total_len, dtype=torch.int64, device=self.token_ids.device)
        self.sparse_mqa.request_ids[:count].zero_()
        self.sparse_mqa.positions[:count].copy_(positions)
        logical_pages = positions // PAGE_TOKENS
        page_offsets = positions % PAGE_TOKENS
        phys_pages = pages_t[logical_pages].to(torch.int64)
        self.sparse_mqa.slots[:count].copy_(phys_pages * PAGE_TOKENS + page_offsets)
        self.sparse_mqa.cache_lengths[:count].copy_((positions + 1).to(torch.int32))
        if self.sparse_mqa.active_width is not None:
            self.sparse_mqa.active_width[0] = total_len
        if self.logit_row_indices is not None:
            self.logit_row_indices.fill_(count - 1)
        return count


@dataclass(frozen=True)
class DecoderScratch:
    """Shared fixed-address TP=1 activation scratch across all Mistral 5 decoder blocks."""

    embed_out: torch.Tensor
    streams: torch.Tensor
    mixer_in: torch.Tensor
    shortcut_in: torch.Tensor
    ffn_in: torch.Tensor
    final_hidden: torch.Tensor
    selected_hidden: torch.Tensor
    logits: torch.Tensor | None
    gdp: GDPScratch
    sparse_mqa: SparseMQAScratch
    dense_ffn: UngatedMLPScratch
    moe: LatentMoEScratch
    overlay_slab: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        logit_rows: int | None = None,
        compute_logits: bool = True,
    ) -> DecoderScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DecoderScratch token capacity must be a positive integer")
        dim = config.dim
        num_streams = config.wide_residual.num_residuals
        final_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
        if logit_rows is None:
            eff_logit_rows = tokens
            selected_hidden = final_hidden
        else:
            eff_logit_rows = int(logit_rows)
            selected_hidden = torch.zeros((eff_logit_rows, dim), dtype=torch.bfloat16, device=device)

        logits: torch.Tensor | None = None
        if compute_logits:
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            logits = torch.zeros((eff_logit_rows, config.vocab_size), dtype=logits_dtype, device=device)

        class _OverlayPool:
            def __init__(self, backing=None):
                self._backing = backing
                self._offset = 0
                self.high_water = 0

            def reset(self, offset: int = 0) -> None:
                self._offset = offset

            def zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                nbytes = 1
                for d in shape:
                    nbytes *= int(d)
                nbytes *= dtype.itemsize
                start = ((self._offset + 255) // 256) * 256
                end = start + nbytes
                self._offset = end
                if end > self.high_water:
                    self.high_water = end
                if self._backing is None:
                    return torch.empty(shape, dtype=dtype, device="meta")
                return self._backing[start:end].view(dtype).view(shape)

        # Overlay mutually-exclusive GDP / SparseMQA / DenseFFN buffers on one byte slab.
        probe = _OverlayPool(None)
        GDPScratch.allocate(tokens, dim, config.gdp, device, buffers=probe)
        probe.reset(0)
        SparseMQAScratch.allocate(tokens, config, device, has_indexer=True, buffers=probe)
        probe.reset(0)
        UngatedMLPScratch.allocate(tokens, dim, config.hidden_dim, device, buffers=probe)

        slab = torch.zeros((max(256, probe.high_water),), dtype=torch.uint8, device=device)
        pool = _OverlayPool(slab)
        gdp = GDPScratch.allocate(tokens, dim, config.gdp, device, buffers=pool)
        pool.reset(0)
        sparse_mqa = SparseMQAScratch.allocate(tokens, config, device, has_indexer=True, buffers=pool)
        pool.reset(0)
        dense_ffn = UngatedMLPScratch.allocate(tokens, dim, config.hidden_dim, device, buffers=pool)

        return cls(
            embed_out=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            streams=torch.zeros((tokens, num_streams, dim), dtype=torch.bfloat16, device=device),
            mixer_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            shortcut_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            ffn_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            final_hidden=final_hidden,
            selected_hidden=selected_hidden,
            logits=logits,
            gdp=gdp,
            sparse_mqa=sparse_mqa,
            dense_ffn=dense_ffn,
            moe=LatentMoEScratch.allocate(tokens, dim, config.moe, device),
            overlay_slab=slab,
        )

    def rows(self, tokens: int, *, logit_rows: int | None = None) -> DecoderScratch:
        """Return an offset-zero prefix view of this scratch for a smaller token capacity."""
        if type(tokens) is not int or not 0 < tokens <= self.embed_out.shape[0]:
            raise ValueError("DecoderScratch rows exceed allocated capacity")
        same_sel = self.selected_hidden is self.final_hidden
        final_h = self.final_hidden[:tokens]
        if logit_rows is None:
            if same_sel:
                sel_h = final_h
                eff_logit_rows: int | None = tokens
            else:
                sel_h = self.selected_hidden
                eff_logit_rows = None
        else:
            if type(logit_rows) is not int or not 0 < logit_rows <= self.selected_hidden.shape[0]:
                raise ValueError("DecoderScratch logit_rows exceed allocated capacity")
            sel_h = final_h[:logit_rows] if same_sel else self.selected_hidden[:logit_rows]
            eff_logit_rows = logit_rows

        logits = (
            None
            if self.logits is None
            else (self.logits if eff_logit_rows is None else self.logits[:eff_logit_rows])
        )
        return DecoderScratch(
            embed_out=self.embed_out[:tokens],
            streams=self.streams[:tokens],
            mixer_in=self.mixer_in[:tokens],
            shortcut_in=self.shortcut_in[:tokens],
            ffn_in=self.ffn_in[:tokens],
            final_hidden=final_h,
            selected_hidden=sel_h,
            logits=logits,
            gdp=self.gdp.rows(tokens),
            sparse_mqa=self.sparse_mqa.rows(tokens),
            dense_ffn=self.dense_ffn.rows(tokens),
            moe=self.moe.rows(tokens),
            overlay_slab=self.overlay_slab,
        )


@dataclass
class _PreparedBlock:
    spec: FusedBlockSpec
    mixer: PreparedGDP | PreparedSparseMQA
    gdp_layer_idx: int | None
    mixer_write_ffn_read: PreparedWideWriteDualRead | None
    dense_ffn: PreparedUngatedMLP | None
    moe: PreparedLatentMoE | None
    end_write_next_read: PreparedWideWriteDualRead
    next_has_shortcut: bool


class PreparedMistral5Decoder:
    """Prepared TP=1 40-block Mistral 5 hybrid EXL3 decoder (32 GDP + 8 Sparse MQA/DSA)."""

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        session: PreparationSession,
        workspace: ScratchArena,
        scratch: DecoderScratch | None = None,
        name: str = "mistral5",
        max_width: int = 1,
        checkpoint_export: bool = False,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool = True,
        activation_mode: str = "auto",
        indexer_supertile_k: int = 0,
    ) -> None:
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"PreparedMistral5Decoder mode must be 'prefill', 'decode', or 'verify', got {mode!r}")
        if not isinstance(workspace, ScratchArena):
            raise TypeError("PreparedMistral5Decoder requires workspace to be a ScratchArena")

        config = weights.config
        self.config = config
        self.weights = weights
        self.pool = pool
        self.metadata = metadata
        self.mode = mode
        self.device = metadata.token_ids.device
        self.tokens = int(metadata.token_ids.numel())
        self.compute_logits = bool(compute_logits)
        self.gdp_records = gdp_records

        logit_rows = None if metadata.logit_row_indices is None else int(metadata.logit_row_indices.numel())
        self.scratch = (
            DecoderScratch.allocate(
                self.tokens,
                config,
                self.device,
                logit_rows=logit_rows,
                compute_logits=compute_logits,
            )
            if scratch is None
            else scratch
        )

        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            self.scratch.embed_out,
            session=session,
            name=f"{name}.embedding",
            num_rows=metadata.gdp.num_tokens,
        )
        expand_block = triton.next_power_of_2(config.dim)
        self._expand_grid = (self.tokens, 1, 1)
        self._expand_options = dict(
            HIDDEN_SIZE=config.dim,
            NUM_STREAMS=config.wide_residual.num_residuals,
            BLOCK_SIZE=expand_block,
            num_warps=_num_warps_for_block(expand_block, self.tokens),
        )
        self._expand_compiled = prepare_triton(
            _expand_embedding_kernel,
            (
                self.scratch.embed_out,
                self.scratch.streams,
                int(self.scratch.embed_out.stride(0)),
                int(self.scratch.streams.stride(0)),
                int(self.scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        ).compiled

        self._gather_compiled = None
        if metadata.logit_row_indices is not None:
            gather_block = triton.next_power_of_2(config.dim)
            self._gather_grid = (int(metadata.logit_row_indices.numel()), 1, 1)
            self._gather_options = dict(
                src_row_stride=int(self.scratch.final_hidden.stride(0)),
                dst_row_stride=int(self.scratch.selected_hidden.stride(0)),
                SRC_ROWS=self.tokens,
                HIDDEN=config.dim,
                BLOCK=gather_block,
                num_warps=_num_warps_for_block(gather_block),
            )
            self._gather_compiled = prepare_triton(
                _gather_rows_bf16_kernel,
                (
                    self.scratch.final_hidden,
                    metadata.logit_row_indices,
                    self.scratch.selected_hidden,
                ),
                self._gather_grid,
                **self._gather_options,
            ).compiled

        def _block_shortcut_read(block_w: BlockWeights) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if block_w.spec.is_moe and block_w.spec.has_shortcut_moe:
                assert isinstance(block_w.ffn, LatentMoEWeights)
                return block_w.ffn.shortcut_read_logit, block_w.ffn.shortcut_norm
            return None, None

        max_forget = config.wide_residual.max_forget
        eps = config.norm_eps
        num_blocks = len(weights.blocks)
        if num_blocks == 0:
            raise ValueError("Mistral5Weights must contain at least one decoder block")

        first_block = weights.blocks[0]
        first_sc_logit, first_sc_norm = _block_shortcut_read(first_block)
        self._first_has_shortcut = first_sc_logit is not None
        self.entry_read = PreparedWideWriteDualRead(
            self.scratch.streams,
            first_block.attention_connection.read_logit,
            first_block.attention_norm,
            max_forget=max_forget,
            eps_1=eps,
            read_logit_2=first_sc_logit,
            norm_weight_2=first_sc_norm,
            eps_2=eps,
        )

        mqa_mode = "prefill" if mode == "prefill" else "decode"
        prepared_blocks: list[_PreparedBlock] = []
        gdp_block_indices: list[int] = []
        gdp_verify_plan = None
        gdp_counter = 0

        for idx, block_w in enumerate(weights.blocks):
            spec = block_w.spec
            block_prefix = f"{name}.block{idx}"

            if spec.is_gdp:
                gdp_layer_idx = gdp_counter
                gdp_counter += 1
                gdp_block_indices.append(spec.block_idx)
                layer_rec = None if gdp_records is None else gdp_records.layer(gdp_layer_idx)
                mixer: PreparedGDP | PreparedSparseMQA = PreparedGDP(
                    block_w.mixer,
                    config.gdp,
                    self.scratch.mixer_in,
                    self.scratch.gdp,
                    pool.gdp(spec.block_idx),
                    metadata.gdp,
                    mode=mode,
                    session=session,
                    name=f"{block_prefix}.gdp",
                    norm_eps=eps,
                    max_width=max_width,
                    checkpoint_export=checkpoint_export,
                    records=layer_rec,
                    workspace=workspace,
                    activation_mode=activation_mode,
                )
                if mode == "verify" and gdp_verify_plan is None:
                    gdp_verify_plan = mixer.recurrent_plan
            else:
                gdp_layer_idx = None
                mixer = PreparedSparseMQA(
                    block_w.mixer,
                    config,
                    self.scratch.mixer_in,
                    self.scratch.sparse_mqa,
                    pool.sparse_mqa(spec.block_idx),
                    metadata.sparse_mqa,
                    mode=mqa_mode,
                    session=session,
                    name=f"{block_prefix}.sparse_mqa",
                    workspace=workspace,
                    dsa=config.dsa,
                    activation_mode=activation_mode,
                    indexer_supertile_k=indexer_supertile_k,
                )

            mixer_write_ffn_read: PreparedWideWriteDualRead | None = None
            dense_ffn: PreparedUngatedMLP | None = None
            moe_layer: PreparedLatentMoE | None = None

            if spec.has_ffn:
                assert block_w.ffn_norm is not None and block_w.ffn_connection is not None
                mixer_out_buf = self.scratch.gdp.output if spec.is_gdp else self.scratch.sparse_mqa.output
                mixer_write_ffn_read = PreparedWideWriteDualRead(
                    self.scratch.streams,
                    block_w.ffn_connection.read_logit,
                    block_w.ffn_norm,
                    update=mixer_out_buf,
                    write_logit=block_w.attention_connection.write_logit,
                    retention_logit=block_w.attention_connection.retention_logit,
                    max_forget=max_forget,
                    eps_1=eps,
                )
                if spec.is_dense_ffn:
                    assert isinstance(block_w.ffn, UngatedMLPWeights)
                    dense_ffn = PreparedUngatedMLP(
                        self.scratch.ffn_in,
                        block_w.ffn.w1,
                        block_w.ffn.w2,
                        self.scratch.dense_ffn.projected,
                        self.scratch.dense_ffn.intermediate,
                        self.scratch.dense_ffn.output,
                        session=session,
                        name=f"{block_prefix}.dense_ffn",
                        workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        activation_mode=activation_mode,
                    )
                else:
                    assert isinstance(block_w.ffn, LatentMoEWeights)
                    moe_layer = PreparedLatentMoE(
                        block_w.ffn,
                        config.moe,
                        self.scratch.shortcut_in,
                        self.scratch.ffn_in,
                        self.scratch.moe,
                        session=session,
                        name=f"{block_prefix}.moe",
                        routed_workspace=workspace,
                        shared_workspace=workspace,
                        clamp_scale=config.squared_relu_tanh_clamp_scale,
                        norm_eps=eps,
                        num_valid_tokens=metadata.gdp.num_tokens,
                        activation_mode=activation_mode,
                    )

            if idx + 1 < num_blocks:
                next_w = weights.blocks[idx + 1]
                next_read_logit_1 = next_w.attention_connection.read_logit
                next_norm_1 = next_w.attention_norm
                next_sc_logit, next_sc_norm = _block_shortcut_read(next_w)
            else:
                next_read_logit_1 = weights.readout_logit
                next_norm_1 = weights.norm
                next_sc_logit, next_sc_norm = None, None

            if spec.is_moe:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.moe.routed_output
                end_extra: torch.Tensor | None = self.scratch.moe.shared.output
            elif spec.is_dense_ffn:
                assert block_w.ffn_connection is not None
                end_conn = block_w.ffn_connection
                end_update = self.scratch.dense_ffn.output
                end_extra = None
            else:
                end_conn = block_w.attention_connection
                end_update = self.scratch.gdp.output if spec.is_gdp else self.scratch.sparse_mqa.output
                end_extra = None

            end_write_next_read = PreparedWideWriteDualRead(
                self.scratch.streams,
                next_read_logit_1,
                next_norm_1,
                update=end_update,
                extra_update=end_extra,
                write_logit=end_conn.write_logit,
                retention_logit=end_conn.retention_logit,
                max_forget=max_forget,
                eps_1=eps,
                read_logit_2=next_sc_logit,
                norm_weight_2=next_sc_norm,
                eps_2=eps,
            )
            prepared_blocks.append(
                _PreparedBlock(
                    spec=spec,
                    mixer=mixer,
                    gdp_layer_idx=gdp_layer_idx,
                    mixer_write_ffn_read=mixer_write_ffn_read,
                    dense_ffn=dense_ffn,
                    moe=moe_layer,
                    end_write_next_read=end_write_next_read,
                    next_has_shortcut=next_sc_logit is not None,
                )
            )

        self.blocks: tuple[_PreparedBlock, ...] = tuple(prepared_blocks)
        self.gdp_block_indices = tuple(gdp_block_indices)
        self.gdp_verify_plan = gdp_verify_plan
        if gdp_block_indices:
            self.gdp_state_base_addrs, self.gdp_state_slot_strides = pool.gdp_recurrent_address_tables(
                block_indices=gdp_block_indices,
                device=self.device,
            )
        else:
            self.gdp_state_base_addrs = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.gdp_state_slot_strides = torch.empty((0,), dtype=torch.int64, device=self.device)
        self._gdp_commit_scratch = torch.empty((1,), dtype=torch.uint8, device=self.device)

        self.lm_head: TrellisProjection | None = None
        if compute_logits:
            assert self.scratch.logits is not None
            if not isinstance(weights.lm_head, EXL3TrellisWeight):
                raise TypeError(
                    f"PreparedMistral5Decoder requires EXL3TrellisWeight lm_head, got {type(weights.lm_head).__name__}"
                )
            self.lm_head = TrellisProjection(
                self.scratch.selected_hidden,
                weights.lm_head,
                self.scratch.logits,
                session=session,
                name=f"{name}.lm_head",
                workspace=workspace,
            )

    def commit_gdp_speculation(
        self,
        *,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        records: GDPMultiLayerRecords | None = None,
        final_state_indices: torch.Tensor | None = None,
        boundary_state_indices: torch.Tensor | None = None,
        boundary_lens: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted speculative verification steps across all GDP layers in one launch."""
        if self.gdp_verify_plan is None:
            raise RuntimeError("commit_gdp_speculation requires a decoder prepared for speculative verification")
        rec = self.gdp_records if records is None else records
        if rec is None:
            raise ValueError("commit_gdp_speculation requires GDPMultiLayerRecords")
        run_gdp_multi_layer_commit(
            self.gdp_verify_plan,
            pool=self.pool,
            records=rec,
            source_state_indices=source_state_indices,
            accepted_lens=accepted_lens,
            num_seqs=num_seqs,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            final_state_indices=final_state_indices,
            boundary_state_indices=boundary_state_indices,
            boundary_lens=boundary_lens,
            scratch=self._gdp_commit_scratch,
        )

    def forward_embeddings(
        self,
        embeddings: torch.Tensor,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run the decoder backbone starting from continuous ``[tokens, dim]`` BF16 embeddings."""
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if gdp_records is not None and gdp_records is not self.gdp_records:
            raise ValueError("Bound PreparedMistral5Decoder uses the GDPMultiLayerRecords bound at preparation")

        scratch = self.scratch
        launch_triton(
            _expand_embedding_kernel,
            self._expand_compiled,
            (
                embeddings,
                scratch.streams,
                int(embeddings.stride(0)),
                int(scratch.streams.stride(0)),
                int(scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        )

        streams = scratch.streams
        _, mixer_in, shortcut_in = self.entry_read(
            streams,
            out_1=scratch.mixer_in,
            out_2=scratch.shortcut_in if self._first_has_shortcut else None,
        )
        last_idx = len(self.blocks) - 1

        for idx, block in enumerate(self.blocks):
            spec = block.spec
            mixer_out = block.mixer(mixer_in)

            if spec.has_ffn:
                assert block.mixer_write_ffn_read is not None
                streams, ffn_in, _ = block.mixer_write_ffn_read(
                    streams,
                    mixer_out,
                    out_streams=streams,
                    out_1=scratch.ffn_in,
                )
                if spec.is_dense_ffn:
                    assert block.dense_ffn is not None
                    end_update = block.dense_ffn(ffn_in)
                    end_extra: torch.Tensor | None = None
                else:
                    assert block.moe is not None and shortcut_in is not None
                    routed_out, shared_out = block.moe(shortcut_in, ffn_in)
                    end_update = routed_out
                    end_extra = shared_out
            else:
                end_update = mixer_out
                end_extra = None

            out_1_dst = scratch.final_hidden if idx == last_idx else scratch.mixer_in
            streams, next_in, next_shortcut = block.end_write_next_read(
                streams,
                end_update,
                extra_update=end_extra,
                out_streams=streams,
                out_1=out_1_dst,
                out_2=scratch.shortcut_in if block.next_has_shortcut else None,
            )
            mixer_in = next_in
            shortcut_in = next_shortcut

        final_hidden = mixer_in
        if meta.logit_row_indices is not None:
            assert self._gather_compiled is not None
            launch_triton(
                _gather_rows_bf16_kernel,
                self._gather_compiled,
                (final_hidden, meta.logit_row_indices, scratch.selected_hidden),
                self._gather_grid,
                **self._gather_options,
            )
        emit_logits = (self.lm_head is not None) if compute_logits is None else bool(compute_logits)
        if not emit_logits:
            return None, final_hidden
        if self.lm_head is None:
            raise ValueError("PreparedMistral5Decoder cannot compute logits without an lm_head projection")
        if meta.logit_row_indices is not None:
            logits = self.lm_head(scratch.selected_hidden)
        else:
            logits = self.lm_head(final_hidden)
        return logits, final_hidden

    def close(self) -> None:
        return None

    def __call__(
        self,
        token_ids: torch.Tensor | None = None,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run embedding lookup followed by the 40-block backbone and optional EXL3 ``lm_head``."""
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if token_ids is not None and token_ids is not meta.token_ids:
            meta.token_ids.copy_(token_ids)
        embed_out = self.embedding()
        return self.forward_embeddings(
            embed_out,
            metadata=meta,
            gdp_records=gdp_records,
            compute_logits=compute_logits,
        )


__all__ = [
    "DecoderScratch",
    "DecoderWorkspaces",
    "Mistral5Metadata",
    "PreparedEmbedding",
    "PreparedMistral5Decoder",
]
