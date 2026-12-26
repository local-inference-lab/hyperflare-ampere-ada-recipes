# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse Glimmer 1.5 30B dense decoder for Ampere (SM80/SM86) and Ada (SM89)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3LinearWeight,
    Exl3Scratch,
    PreparedExl3Linear,
)
from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
    FlashInferFA2PagedAttention,
    FlashInferFA2Workspace,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    HummingLinearWeight,
    PreparedHummingLinear,
    prepare_linear,
)
from .attention import AttentionScratch, PreparedAttention, _run_linear
from .model import decoder_layer, norm


def _resolve_linear(
    weight: PreparedHummingLinear | HummingLinearWeight | PreparedExl3Linear | EXL3LinearWeight,
    *,
    device: torch.device,
    locks: torch.Tensor | None,
    warmup_tokens: int,
    exl3_scratch: Exl3Scratch | None = None,
) -> PreparedHummingLinear | PreparedExl3Linear:
    if isinstance(weight, (PreparedHummingLinear, PreparedExl3Linear)):
        return weight
    if isinstance(weight, EXL3LinearWeight):
        return PreparedExl3Linear(
            weight,
            device=device,
            scratch=exl3_scratch,
            warmup_tokens=warmup_tokens,
        )
    return prepare_linear(weight, device=device, locks=locks, warmup_tokens=warmup_tokens)


@dataclass(frozen=True)
class Scratch:
    """Shared per-graph activation scratch for Muse Glimmer decoding."""

    embedding: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor | None
    mlp_gate: torch.Tensor | None
    mlp_up: torch.Tensor | None
    mlp_act: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    exl3_scratch: Exl3Scratch | None = None

    @classmethod
    def allocate(
        cls,
        config,
        tokens: int,
        samples: int,
        device: torch.device | str,
        *,
        kv_dtype: torch.dtype | str = torch.bfloat16,
        buffers=None,
        fused: bool = True,
        include_window: bool = True,
        exl3: bool = False,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        embedding = zeros((tokens, config.hidden))
        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            tokens,
            device,
            requests=samples,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
            fused=fused,
            include_window=include_window,
        )
        feedforward_cursor = buffers.fork()
        if fused:
            mlp_gate_up = feedforward_cursor.zeros((tokens, 2 * config.intermediate), torch.bfloat16)
            mlp_gate = None
            mlp_up = None
        else:
            mlp_gate_up = None
            mlp_gate = feedforward_cursor.zeros((tokens, config.intermediate), torch.bfloat16)
            mlp_up = feedforward_cursor.zeros((tokens, config.intermediate), torch.bfloat16)
        mlp_act = feedforward_cursor.zeros((tokens, config.intermediate), torch.bfloat16)
        mlp_output = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        root_buffers.join(attention_cursor, feedforward_cursor)

        hidden = root_buffers.zeros((samples, config.hidden), torch.bfloat16)
        logits = root_buffers.zeros((samples, config.vocabulary), torch.bfloat16)
        if exl3:
            max_k = max(config.hidden, config.intermediate)
            padded_vocab = ((config.vocabulary + 127) // 128) * 128
            max_input_elems = max(tokens * max_k, samples * config.hidden)
            max_output_elems = max(tokens * max_k, samples * padded_vocab)
            exl3_scratch = Exl3Scratch.allocate(
                max_input_elems=max_input_elems,
                max_output_elems=max_output_elems,
                device=device,
                buffers=root_buffers,
            )
        else:
            exl3_scratch = None

        return cls(
            embedding=embedding,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_gate=mlp_gate,
            mlp_up=mlp_up,
            mlp_act=mlp_act,
            mlp_output=mlp_output,
            hidden=hidden,
            logits=logits,
            exl3_scratch=exl3_scratch,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=None if self.mlp_gate_up is None else self.mlp_gate_up[:tokens],
            mlp_gate=None if self.mlp_gate is None else self.mlp_gate[:tokens],
            mlp_up=None if self.mlp_up is None else self.mlp_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            logits=self.logits[:samples],
            exl3_scratch=self.exl3_scratch,
        )


class PreparedFeedForward(torch.nn.Module):
    """SwiGLU MLP backed by Humming W4A16 or EXL3 MUL1 projections on SM80/SM86/SM89."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        locks: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.scratch = scratch
        device = scratch.embedding.device
        warmup_tokens = int(scratch.embedding.shape[0])
        exl3_scratch = scratch.exl3_scratch
        if isinstance(weights.mlp_gate_up, (PreparedHummingLinear, HummingLinearWeight, PreparedExl3Linear, EXL3LinearWeight)):
            self.gate_up_fused = _resolve_linear(
                weights.mlp_gate_up,
                device=device,
                locks=locks,
                warmup_tokens=warmup_tokens,
                exl3_scratch=exl3_scratch,
            )
            self.gate_proj = None
            self.up_proj = None
        else:
            gate_w, up_w = weights.mlp_gate_up
            self.gate_up_fused = None
            self.gate_proj = _resolve_linear(
                gate_w, device=device, locks=locks, warmup_tokens=warmup_tokens, exl3_scratch=exl3_scratch
            )
            self.up_proj = _resolve_linear(
                up_w, device=device, locks=locks, warmup_tokens=warmup_tokens, exl3_scratch=exl3_scratch
            )
        self.down_proj = _resolve_linear(
            weights.mlp_down,
            device=device,
            locks=locks,
            warmup_tokens=warmup_tokens,
            exl3_scratch=exl3_scratch,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        tokens = flat.shape[0]
        exl3_scratch = self.scratch.exl3_scratch
        if self.gate_up_fused is not None:
            projected = _run_linear(self.gate_up_fused, flat, self.scratch.mlp_gate_up[:tokens], exl3_scratch)
            gate, up = projected.chunk(2, dim=-1)
        else:
            gate = _run_linear(self.gate_proj, flat, self.scratch.mlp_gate[:tokens], exl3_scratch)
            up = _run_linear(self.up_proj, flat, self.scratch.mlp_up[:tokens], exl3_scratch)
        act = self.scratch.mlp_act[:tokens]
        act.copy_(F.silu(gate) * up)
        out = _run_linear(self.down_proj, act, self.scratch.mlp_output[:tokens], exl3_scratch)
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
        exl3_scratch: Exl3Scratch | None = None,
    ) -> None:
        self.head = head
        self.output_buffer = output_buffer
        self.output_multiplier = float(output_multiplier)
        self.softcap = float(softcap)
        self.exl3_scratch = exl3_scratch

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        rows = hidden.shape[0]
        logits = _run_linear(self.head, hidden.contiguous(), self.output_buffer[:rows], self.exl3_scratch)
        return torch.tanh(logits * (self.output_multiplier / self.softcap)) * self.softcap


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
    ) -> None:
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        c = weights.config.text
        device = scratch.embedding.device

        self.embedding_norm = norm("rms", dimension=c["hidden_size"], eps=c["rms_norm_eps"], with_scale=False)
        self.layers = []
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
                exl3_scratch=scratch.exl3_scratch,
            )
            feedforward = PreparedFeedForward(layer_weights, scratch, locks=locks)
            self.layers.append(decoder_layer(weights.config, layer_weights, attention, feedforward))
        self.norm = norm("rms", weights.norm, dimension=c["hidden_size"], eps=c["rms_norm_eps"])
        self.head_linear = (
            shared_head
            if shared_head is not None
            else _resolve_linear(
                weights.head,
                device=device,
                locks=locks,
                warmup_tokens=int(scratch.hidden.shape[0]),
                exl3_scratch=scratch.exl3_scratch,
            )
        )
        self.head = SoftcappedHeadProjection(
            self.head_linear,
            scratch.logits,
            output_multiplier=float(c["output_multiplier"]),
            softcap=float(c["final_logit_softcapping"]),
            exl3_scratch=scratch.exl3_scratch,
        )

    def __call__(self, metadata=None) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.metadata if metadata is None else metadata
        tokens = m.token_ids.shape[0]
        safe_ids = m.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
        gathered = self.weights.embedding.index_select(0, safe_ids)
        active = torch.arange(tokens, device=m.token_ids.device) < m.live_counts[0]
        self.scratch.embedding[:tokens].copy_(torch.where(active[:, None], gathered, gathered.new_zeros(())))
        hidden = self.embedding_norm(self.scratch.embedding[:tokens])

        for layer in self.layers:
            layer.self_attn._active_metadata = m
            try:
                hidden = layer(hidden)
            finally:
                layer.self_attn._active_metadata = None

        sampled = self.norm(hidden[m.sample_indices]).contiguous()
        self.scratch.hidden[: sampled.shape[0]].copy_(sampled)
        logits = self.head(self.scratch.hidden[: sampled.shape[0]])
        return sampled, logits
