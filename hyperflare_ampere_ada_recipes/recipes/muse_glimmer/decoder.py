# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse Glimmer 1.5 30B dense decoder for Ampere (SM80/SM86) and Ada (SM89)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation.persistent import persistent_copy

from hyperflare_ampere_ada_recipes.components.collectives import PreparedAllGather, PreparedAllReduce
from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3TrellisWeight,
    PairedTrellisProjection,
    TrellisProjection,
)
from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
    FlashInferFA2PagedAttention,
    FlashInferFA2Workspace,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    HummingLinearWeight,
    PreparedHummingLinear,
)
from .attention import AttentionScratch, PreparedAttention, StepAttentionContext, resolve_linear
from .config import PAGE_TOKENS
from .kernels import (
    fused_postnorm_add_prenorm,
    fused_silu_mul,
    fused_softcap_slice,
    rmsnorm,
)


@dataclass(frozen=True)
class Scratch:
    """Shared per-graph activation scratch for Muse Glimmer decoding."""

    embedding: torch.Tensor
    normed: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor | None
    mlp_gate: torch.Tensor | None
    mlp_up: torch.Tensor | None
    mlp_act: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    logits_padded: torch.Tensor | None = None
    embedding_local: torch.Tensor | None = None
    mlp_partial: torch.Tensor | None = None
    logits_local: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config,
        tokens: int,
        samples: int,
        device: torch.device | str,
        *,
        requests: int | None = None,
        max_row_tokens: int = 0,
        kv_dtype: torch.dtype | str = torch.bfloat16,
        buffers=None,
        fused: bool = True,
        include_window: bool = True,
        exl3: bool = False,
        shard=None,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        world_size = 1 if shard is None else shard.world_size
        local_hidden = config.hidden if world_size == 1 else config.hidden // world_size
        local_intermediate = config.intermediate if world_size == 1 else config.intermediate // world_size
        if world_size == 1:
            local_vocab = config.vocabulary
            padded_vocab = ((config.vocabulary + 127) // 128) * 128
        else:
            _, _, local_vocab = config.vocabulary_partition(shard)
            padded_vocab = local_vocab * world_size
        embedding_local = zeros((tokens, local_hidden)) if world_size > 1 else None
        embedding = zeros((tokens, config.hidden))
        normed = zeros((tokens, config.hidden))
        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            tokens,
            device,
            requests=samples if requests is None else requests,
            max_row_tokens=max_row_tokens,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
            fused=fused,
            include_window=include_window,
            shard=shard,
        )
        feedforward_cursor = buffers.fork()
        if fused:
            mlp_gate_up = feedforward_cursor.zeros((tokens, 2 * local_intermediate), torch.bfloat16)
            mlp_gate = None
            mlp_up = None
        else:
            mlp_gate_up = None
            mlp_gate = feedforward_cursor.zeros((tokens, local_intermediate), torch.bfloat16)
            mlp_up = feedforward_cursor.zeros((tokens, local_intermediate), torch.bfloat16)
        mlp_act = feedforward_cursor.zeros((tokens, local_intermediate), torch.bfloat16)
        mlp_output = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        mlp_partial = (
            feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
            if world_size > 1
            else None
        )
        root_buffers.join(attention_cursor, feedforward_cursor)

        hidden = root_buffers.zeros((samples, config.hidden), torch.bfloat16)
        logits = root_buffers.zeros((samples, config.vocabulary), torch.bfloat16)
        if world_size == 1:
            logits_padded = (
                root_buffers.zeros((samples, padded_vocab), torch.bfloat16)
                if (exl3 and padded_vocab != config.vocabulary)
                else None
            )
            logits_local = None
        else:
            logits_padded = (
                root_buffers.zeros((samples, padded_vocab), torch.bfloat16) if exl3 else None
            )
            logits_local = (
                root_buffers.zeros((samples, local_vocab), torch.bfloat16) if exl3 else None
            )

        return cls(
            embedding=embedding,
            normed=normed,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_gate=mlp_gate,
            mlp_up=mlp_up,
            mlp_act=mlp_act,
            mlp_output=mlp_output,
            hidden=hidden,
            logits=logits,
            logits_padded=logits_padded,
            embedding_local=embedding_local,
            mlp_partial=mlp_partial,
            logits_local=logits_local,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            normed=self.normed[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=None if self.mlp_gate_up is None else self.mlp_gate_up[:tokens],
            mlp_gate=None if self.mlp_gate is None else self.mlp_gate[:tokens],
            mlp_up=None if self.mlp_up is None else self.mlp_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            logits=self.logits[:samples],
            logits_padded=None if self.logits_padded is None else self.logits_padded[:samples],
            embedding_local=None if self.embedding_local is None else self.embedding_local[:tokens],
            mlp_partial=None if self.mlp_partial is None else self.mlp_partial[:tokens],
            logits_local=None if self.logits_local is None else self.logits_local[:samples],
        )


class PreparedFeedForward(torch.nn.Module):
    """SwiGLU MLP backed by Humming W4A16 or EXL3 MUL1 projections on SM80/SM86/SM89."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        locks: torch.Tensor | None = None,
        session=None,
        name_prefix: str = "",
        shard=None,
        runtime=None,
        coordinator=None,
        prefill_runtime=None,
        mode: str = "decode",
    ) -> None:
        super().__init__()
        self.scratch = scratch
        self.shard = shard
        self.down_target = scratch.mlp_output
        self.reduction = None
        world_size = 1 if shard is None else shard.world_size
        if world_size > 1:
            if scratch.mlp_partial is None:
                raise ValueError("TP2 feedforward requires partial down-projection storage")
            self.down_target = scratch.mlp_partial
            reduction_runtime = (
                prefill_runtime if mode == "prefill" and prefill_runtime is not None else runtime
            )
            if reduction_runtime is None:
                raise ValueError("TP2 feedforward requires a local all-reduce runtime")
            self.reduction = PreparedAllReduce(
                self.down_target,
                scratch.mlp_output,
                runtime=reduction_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name_prefix}mlp.down_reduce",
            ).functional(session=session)
        device = scratch.embedding.device
        warmup_tokens = int(scratch.embedding.shape[0])
        if isinstance(
            weights.mlp_gate_up,
            (PreparedHummingLinear, HummingLinearWeight, EXL3TrellisWeight, TrellisProjection),
        ):
            assert scratch.mlp_gate_up is not None
            self.gate_up_fused = resolve_linear(
                weights.mlp_gate_up,
                source=scratch.normed,
                output=scratch.mlp_gate_up,
                device=device,
                locks=locks,
                warmup_tokens=warmup_tokens,
                session=session,
                name=f"{name_prefix}mlp.gate_up_proj",
            )
            self.gate_up_paired = None
            self.gate_proj = None
            self.up_proj = None
        else:
            gate_w, up_w = weights.mlp_gate_up
            assert scratch.mlp_gate is not None and scratch.mlp_up is not None
            self.gate_up_fused = None
            if (
                session is not None
                and isinstance(gate_w, EXL3TrellisWeight)
                and isinstance(up_w, EXL3TrellisWeight)
            ):
                self.gate_up_paired = PairedTrellisProjection(
                    scratch.normed,
                    gate_w,
                    up_w,
                    scratch.mlp_gate,
                    scratch.mlp_up,
                    session=session,
                    name=f"{name_prefix}mlp.gate_up_proj",
                )
                self.gate_proj = None
                self.up_proj = None
            else:
                self.gate_up_paired = None
                self.gate_proj = resolve_linear(
                    gate_w,
                    source=scratch.normed,
                    output=scratch.mlp_gate,
                    device=device,
                    locks=locks,
                    warmup_tokens=warmup_tokens,
                    session=session,
                    name=f"{name_prefix}mlp.gate_proj",
                )
                self.up_proj = resolve_linear(
                    up_w,
                    source=scratch.normed,
                    output=scratch.mlp_up,
                    device=device,
                    locks=locks,
                    warmup_tokens=warmup_tokens,
                    session=session,
                    name=f"{name_prefix}mlp.up_proj",
                )
        self.down_proj = resolve_linear(
            weights.mlp_down,
            source=scratch.mlp_act,
            output=self.down_target,
            device=device,
            locks=locks,
            warmup_tokens=warmup_tokens,
            session=session,
            name=f"{name_prefix}mlp.down_proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        if not flat.is_contiguous():
            flat = flat.contiguous()
        tokens = flat.shape[0]
        if self.gate_up_fused is not None:
            projected = self.gate_up_fused(flat, output=self.scratch.mlp_gate_up[:tokens])
            gate, up = projected.chunk(2, dim=-1)
        elif self.gate_up_paired is not None:
            gate, up = self.gate_up_paired(
                flat,
                output_a=self.scratch.mlp_gate[:tokens],
                output_b=self.scratch.mlp_up[:tokens],
            )
        else:
            gate = self.gate_proj(flat, output=self.scratch.mlp_gate[:tokens])
            up = self.up_proj(flat, output=self.scratch.mlp_up[:tokens])
        act = fused_silu_mul(gate, up, self.scratch.mlp_act[:tokens])
        out = self.down_proj(act, output=self.down_target[:tokens])
        if self.reduction is not None:
            out = self.reduction(self.down_target[:tokens], output=self.scratch.mlp_output[:tokens])
        return out.view_as(hidden_states)


class SoftcappedHeadProjection:
    """Apply Humming or EXL3 lm_head projection followed by Muse Glimmer output multiplier and softcap."""

    def __init__(
        self,
        head,
        output_buffer: torch.Tensor,
        *,
        output_multiplier: float,
        softcap: float,
        hidden_buffer: torch.Tensor | None = None,
        padded_buffer: torch.Tensor | None = None,
        locks: torch.Tensor | None = None,
        session=None,
        name: str = "lm_head",
        local_buffer: torch.Tensor | None = None,
        shard=None,
        runtime=None,
        coordinator=None,
    ) -> None:
        self.output_buffer = output_buffer
        self.output_multiplier = float(output_multiplier)
        self.softcap = float(softcap)
        self.padded_buffer = padded_buffer
        self.gather = None
        world_size = 1 if shard is None else shard.world_size
        if world_size > 1:
            if local_buffer is None or padded_buffer is None:
                raise ValueError(f"{name}: TP2 SoftcappedHeadProjection requires local and gathered buffers")
            if isinstance(head, EXL3TrellisWeight):
                if hidden_buffer is None:
                    raise ValueError(f"{name}: EXL3 SoftcappedHeadProjection requires hidden_buffer")
                self.head = resolve_linear(
                    head,
                    source=hidden_buffer,
                    output=local_buffer,
                    device=output_buffer.device,
                    locks=locks,
                    warmup_tokens=int(hidden_buffer.shape[0]),
                    session=session,
                    name=name,
                )
            else:
                self.head = head
            self.raw_target = local_buffer
            self.gather = PreparedAllGather(
                local_buffer,
                padded_buffer,
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.vocabulary_gather",
            ).functional(session=session)
            return
        if isinstance(head, EXL3TrellisWeight):
            if hidden_buffer is None:
                raise ValueError(f"{name}: EXL3 SoftcappedHeadProjection requires hidden_buffer")
            raw_target = (
                padded_buffer
                if (padded_buffer is not None and head.out_features == padded_buffer.shape[1])
                else output_buffer
            )
            self.raw_target = raw_target
            self.head = resolve_linear(
                head,
                source=hidden_buffer,
                output=raw_target,
                device=output_buffer.device,
                locks=locks,
                warmup_tokens=int(hidden_buffer.shape[0]),
                session=session,
                name=name,
            )
        else:
            self.raw_target = (
                padded_buffer
                if (
                    padded_buffer is not None
                    and getattr(head, "out_features", output_buffer.shape[1]) == padded_buffer.shape[1]
                )
                else output_buffer
            )
            self.head = head

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        rows = hidden.shape[0]
        raw = self.head(hidden.contiguous(), output=self.raw_target[:rows])
        if self.gather is not None:
            raw = self.gather(self.raw_target[:rows], output=self.padded_buffer[:rows])
        return fused_softcap_slice(
            raw,
            self.output_buffer[:rows],
            output_multiplier=self.output_multiplier,
            softcap=self.softcap,
        )


class PreparedDecoder:
    """Prepared 52-layer Muse Glimmer 1.5 30B decoder for one prefill or decode capacity."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        fa2_workspace: FlashInferFA2Workspace,
        *,
        mode: str,
        locks: torch.Tensor | None = None,
        swa_attention: FlashInferFA2PagedAttention | None = None,
        global_attention: FlashInferFA2PagedAttention | None = None,
        shared_head=None,
        verify_kv_records: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        session=None,
        name_prefix: str = "",
        target_layers: tuple[int, ...] = (),
        dflash_context=None,
        shard=None,
        runtime=None,
        coordinator=None,
        prefill_runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
    ) -> None:
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.target_layers = tuple(int(i) for i in target_layers)
        self._tap_slot_by_layer = {layer_idx: slot for slot, layer_idx in enumerate(self.target_layers)}
        self.dflash_context = dflash_context
        self.shard = shard
        self.embedding_gather = None
        world_size = 1 if shard is None else shard.world_size
        if world_size > 1:
            if scratch.embedding_local is None or embedding_runtime is None:
                raise ValueError("TP2 decoder requires local embedding storage and a gather runtime")
            self.embedding_gather = PreparedAllGather(
                scratch.embedding_local,
                scratch.embedding,
                runtime=embedding_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name_prefix}embedding_gather",
            ).functional(session=session)
        c = weights.config.text
        device = scratch.embedding.device
        self.rms_norm_eps = float(c["rms_norm_eps"])
        self.post_norm_eps = float(c["post_norm_eps"])

        self.attentions: list[PreparedAttention] = []
        self.feedforwards: list[PreparedFeedForward] = []
        for index, layer_weights in enumerate(weights.layers):
            geometry = weights.config.attention(index)
            layer_attention = swa_attention if geometry.window > 0 else global_attention
            attention = PreparedAttention(
                index,
                layer_weights,
                weights.config,
                scratch.attention,
                metadata,
                pool,
                fa2_workspace,
                mode=mode,
                locks=locks,
                attention=layer_attention,
                verify_kv_record=None if verify_kv_records is None else verify_kv_records.get(index),
                session=session,
                name_prefix=name_prefix,
                shard=shard,
                runtime=runtime,
                coordinator=coordinator,
                prefill_runtime=prefill_runtime,
            )
            feedforward = PreparedFeedForward(
                layer_weights,
                scratch,
                locks=locks,
                session=session,
                name_prefix=f"{name_prefix}layer{index}.",
                shard=shard,
                runtime=runtime,
                coordinator=coordinator,
                prefill_runtime=prefill_runtime,
                mode=mode,
            )
            self.attentions.append(attention)
            self.feedforwards.append(feedforward)

        # Hoist shared RoPE inverse frequencies and SWA decode geometry once per decoder.
        first_swa = next(i for i in range(weights.config.layers) if weights.config.attention(i).window > 0)
        swa_geom = weights.config.attention(first_swa)
        self.swa_window = int(swa_geom.window)
        self.rope_inverse = persistent_copy(
            1.0
            / (
                swa_geom.theta
                ** (
                    torch.arange(0, swa_geom.rotary_dim, 2, dtype=torch.float32, device=device)
                    / swa_geom.rotary_dim
                )
            )
        )
        self.swa_row_stride = pool.window_page_stride(first_swa) if mode == "decode" else 0
        self.swa_columns = (
            persistent_copy(torch.arange(swa_geom.window // PAGE_TOKENS, dtype=torch.int32, device=device))
            if mode == "decode"
            else None
        )
        self.token_arange = persistent_copy(torch.arange(int(scratch.embedding.shape[0]), device=device))

        head_source = weights.head if shared_head is None else shared_head
        if isinstance(head_source, (HummingLinearWeight,)):
            head_source = resolve_linear(
                head_source,
                source=scratch.hidden,
                output=scratch.logits,
                device=device,
                locks=locks,
                warmup_tokens=int(scratch.hidden.shape[0]),
                session=session,
                name=f"{name_prefix}lm_head",
            )
        self.head = SoftcappedHeadProjection(
            head_source,
            scratch.logits,
            output_multiplier=float(c["output_multiplier"]),
            softcap=float(c["final_logit_softcapping"]),
            hidden_buffer=scratch.hidden,
            padded_buffer=scratch.logits_padded,
            local_buffer=scratch.logits_local,
            shard=shard,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            locks=locks,
            session=session,
            name=f"{name_prefix}lm_head",
        )
        self.head_linear = self.head.head

    def _build_step_context(
        self,
        m,
        tokens: int,
        *,
        token_req_ids: torch.Tensor | None = None,
        token_offsets: torch.Tensor | None = None,
    ) -> StepAttentionContext:
        pos_clamped = m.positions.clamp_min(0)
        freq = pos_clamped.float()[:, None] * self.rope_inverse[None]
        cos = freq.cos().bfloat16()
        sin = freq.sin().bfloat16()

        columns = (pos_clamped // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
        pages_tok = m.token_page_table[self.token_arange[:tokens], columns]
        global_slots = torch.where(
            m.positions >= 0,
            pages_tok.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS).long(),
            -1,
        )
        global_lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()

        if self.mode == "decode":
            assert self.swa_columns is not None
            swa_pages = (m.state_rows[:, None] * self.swa_row_stride + self.swa_columns[None]).int()
            swa_lengths = global_lengths.clamp(max=self.swa_window)
            swa_slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests].long() * (self.swa_row_stride * PAGE_TOKENS)
                + m.positions.remainder(self.swa_window).long(),
                -1,
            )
        else:
            swa_pages = None
            swa_slots = None
            swa_lengths = torch.where(
                m.lengths > 0,
                m.starts.clamp(max=self.swa_window) + m.lengths,
                0,
            ).int()

        return StepAttentionContext(
            cos=cos,
            sin=sin,
            global_slots=global_slots,
            global_lengths=global_lengths,
            swa_slots=swa_slots,
            swa_pages=swa_pages,
            swa_lengths=swa_lengths,
            token_req_ids=token_req_ids,
            token_offsets=token_offsets,
        )

    def _run_layers(
        self,
        m,
        *,
        token_req_ids: torch.Tensor | None = None,
        token_offsets: torch.Tensor | None = None,
        auxiliary_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = m.token_ids.shape[0]
        safe_ids = m.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
        residual = self.scratch.embedding[:tokens]
        if self.embedding_gather is not None:
            local = self.scratch.embedding_local[:tokens]
            local.copy_(self.weights.embedding.index_select(0, safe_ids))
            gathered = self.embedding_gather(local, output=residual)
        else:
            gathered = self.weights.embedding.index_select(0, safe_ids)
        active = self.token_arange[:tokens] < m.live_counts[0]
        normed = self.scratch.normed[:tokens]
        residual.copy_(torch.where(active[:, None], gathered, gathered.new_zeros(())))
        rmsnorm(residual, None, self.rms_norm_eps, residual, centered=False)
        rmsnorm(residual, self.weights.layers[0].input_norm, self.rms_norm_eps, normed, centered=True)

        step_ctx = self._build_step_context(
            m, tokens, token_req_ids=token_req_ids, token_offsets=token_offsets
        )
        num_layers = len(self.weights.layers)
        hidden_dim = int(residual.shape[1])
        for index in range(num_layers):
            layer_w = self.weights.layers[index]
            attn = self.attentions[index]
            ffn = self.feedforwards[index]

            attn._active_metadata = m
            attn._active_step_ctx = step_ctx
            try:
                attn_out, _ = attn(normed)
            finally:
                attn._active_metadata = None
                attn._active_step_ctx = None

            fused_postnorm_add_prenorm(
                attn_out,
                residual,
                layer_w.post_attention_norm,
                layer_w.pre_feedforward_norm,
                post_eps=self.post_norm_eps,
                pre_eps=self.rms_norm_eps,
                residual_out=residual,
                normed_out=normed,
                pre_centered=True,
            )

            mlp_out = ffn(normed)
            next_pre_w = self.weights.layers[index + 1].input_norm if (index + 1 < num_layers) else None
            fused_postnorm_add_prenorm(
                mlp_out,
                residual,
                layer_w.post_feedforward_norm,
                next_pre_w,
                post_eps=self.post_norm_eps,
                pre_eps=self.rms_norm_eps,
                residual_out=residual,
                normed_out=normed if next_pre_w is not None else None,
                pre_centered=True,
            )
            if auxiliary_out is not None and index in self._tap_slot_by_layer:
                slot = self._tap_slot_by_layer[index]
                auxiliary_out[:tokens, slot * hidden_dim : (slot + 1) * hidden_dim].copy_(residual)

        samples = int(m.sample_indices.shape[0])
        sampled = rmsnorm(
            residual[m.sample_indices],
            self.weights.norm,
            self.rms_norm_eps,
            self.scratch.hidden[:samples],
            centered=False,
        )
        logits = self.head(sampled)
        return sampled, logits

    def __call__(self, metadata=None) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.metadata if metadata is None else metadata
        tokens = m.token_ids.shape[0]
        aux_out = None
        if self.dflash_context is not None and self.target_layers:
            aux_out = self.dflash_context.aux_buf[:tokens]
        sampled, logits = self._run_layers(m, auxiliary_out=aux_out)
        if self.dflash_context is not None and aux_out is not None:
            live = m.live_counts[0]
            window_start = (live - self.dflash_context.config.window).clamp_min(0)
            tok_idx = self.token_arange[:tokens]
            active = (tok_idx >= window_start) & (tok_idx < live)
            self.dflash_context.absorb(aux_out, m.positions, m.state_rows[m.requests], active)
        return sampled, logits

    def verify_forward(
        self,
        metadata,
        *,
        token_req_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        auxiliary_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._run_layers(
            metadata,
            token_req_ids=token_req_ids,
            token_offsets=token_offsets,
            auxiliary_out=auxiliary_out,
        )

    def commit_verify_swa(
        self,
        *,
        state_rows: torch.Tensor,
        base_positions: torch.Tensor,
        accepted_counts: torch.Tensor,
        token_req_ids: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> None:
        for attn in self.attentions:
            if attn.geometry.window > 0:
                attn.commit_verify(
                    state_rows=state_rows,
                    base_positions=base_positions,
                    accepted_counts=accepted_counts,
                    token_req_ids=token_req_ids,
                    token_offsets=token_offsets,
                )
