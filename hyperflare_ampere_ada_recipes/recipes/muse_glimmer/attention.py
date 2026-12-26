# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer gated GQA-16:1 attention backed by FlashInfer FA2 and Humming/EXL3 linear ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation.persistent import persistent_copy

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3LinearWeight,
    Exl3Scratch,
    PreparedExl3Linear,
)
from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
    FlashInferFA2PagedAttention,
    FlashInferFA2Workspace,
    paged_kv_write,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    HummingLinearWeight,
    PreparedHummingLinear,
    prepare_linear,
)
from hyperflare_ampere_ada_recipes.components.paged_runtime import commit_window, stage_windows
from .config import PAGE_TOKENS
from .model import norm
from .pool import resolve_kv_dtype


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


def _run_linear(
    linear: PreparedHummingLinear | PreparedExl3Linear,
    source: torch.Tensor,
    output: torch.Tensor,
    exl3_scratch: Exl3Scratch | None,
) -> torch.Tensor:
    if isinstance(linear, PreparedExl3Linear):
        return linear(source, output=output, scratch=exl3_scratch)
    return linear(source, output=output)


@dataclass(frozen=True)
class AttentionScratch:
    """Scratch storage shared across Muse Glimmer attention layers within one graph."""

    projected: torch.Tensor | None
    q_slice: torch.Tensor | None
    k_slice: torch.Tensor | None
    v_slice: torch.Tensor | None
    gate_slice: torch.Tensor | None
    attended: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor | None
    window_value: torch.Tensor | None

    @classmethod
    def allocate(
        cls,
        config,
        tokens: int,
        device: torch.device | str,
        *,
        requests: int = 1,
        kv_dtype: torch.dtype | str = torch.bfloat16,
        buffers=None,
        fused: bool = True,
        include_window: bool = True,
    ) -> AttentionScratch:
        resolved_kv = resolve_kv_dtype(kv_dtype)
        geometries = [config.attention(i) for i in range(config.layers)]
        geometry = geometries[0]
        q_width = geometry.heads * geometry.key_dim
        kv_width = geometry.kv_heads * geometry.key_dim
        v_width = geometry.kv_heads * geometry.value_dim
        g_width = geometry.heads * geometry.value_dim

        def zeros(*shape, dtype=torch.bfloat16):
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return torch.zeros(shape, dtype=dtype, device=device)

        if fused:
            projected = zeros(tokens, q_width + kv_width + v_width + g_width)
            q_slice = k_slice = v_slice = gate_slice = None
        else:
            projected = None
            q_slice = zeros(tokens, q_width)
            k_slice = zeros(tokens, kv_width)
            v_slice = zeros(tokens, v_width)
            gate_slice = zeros(tokens, g_width)

        if include_window:
            window = max(a.window for a in geometries)
            pages = max(
                (tokens + max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS,
                requests * ((max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS),
            )
            window_key = zeros(pages, PAGE_TOKENS, geometry.kv_heads, geometry.key_dim, dtype=resolved_kv)
            window_value = zeros(pages, PAGE_TOKENS, geometry.kv_heads, geometry.value_dim, dtype=resolved_kv)
        else:
            window_key = None
            window_value = None

        return cls(
            projected=projected,
            q_slice=q_slice,
            k_slice=k_slice,
            v_slice=v_slice,
            gate_slice=gate_slice,
            attended=zeros(tokens, geometry.heads, geometry.value_dim),
            gated=zeros(tokens, geometry.heads * geometry.value_dim),
            output=zeros(tokens, config.hidden),
            window_key=window_key,
            window_value=window_value,
        )

    def rows(self, tokens: int) -> AttentionScratch:
        def slice_field(name: str):
            value = getattr(self, name)
            if value is None or name.startswith("window_"):
                return value
            return value[:tokens]

        return type(self)(*(slice_field(name) for name in self.__dataclass_fields__))


class PreparedAttention(torch.nn.Module):
    """Muse Glimmer gated GQA attention (39 SWA-2048 RoPE + 13 Global NoPE) on SM80/SM86/SM89."""

    def __init__(
        self,
        layer: int,
        weights,
        config,
        scratch: AttentionScratch,
        metadata,
        pool,
        fa2_workspace: FlashInferFA2Workspace,
        *,
        mode: str,
        locks: torch.Tensor | None = None,
        attention: FlashInferFA2PagedAttention | None = None,
        exl3_scratch: Exl3Scratch | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("prefill", "decode"):
            raise ValueError(f"unsupported Muse-Glimmer attention mode: {mode!r}")
        self.layer = layer
        self.mode = mode
        self.geometry = config.attention(layer)
        self.scratch = scratch
        self.exl3_scratch = exl3_scratch
        self.kv_dtype = pool.kv_dtype
        self._active_metadata = None
        device = scratch.output.device

        warmup_tokens = int(scratch.output.shape[0])
        if isinstance(weights.qkv, (PreparedHummingLinear, HummingLinearWeight, PreparedExl3Linear, EXL3LinearWeight)):
            self.qkv_fused = _resolve_linear(
                weights.qkv,
                device=device,
                locks=locks,
                warmup_tokens=warmup_tokens,
                exl3_scratch=exl3_scratch,
            )
            self.qkv_split = None
        else:
            self.qkv_fused = None
            self.qkv_split = tuple(
                _resolve_linear(
                    part,
                    device=device,
                    locks=locks,
                    warmup_tokens=warmup_tokens,
                    exl3_scratch=exl3_scratch,
                )
                for part in weights.qkv
            )
        self.o_proj = _resolve_linear(
            weights.output,
            device=device,
            locks=locks,
            warmup_tokens=warmup_tokens,
            exl3_scratch=exl3_scratch,
        )

        geometry = self.geometry
        self.inverse = persistent_copy(
            1.0
            / (
                geometry.theta
                ** (
                    torch.arange(0, geometry.rotary_dim, 2, dtype=torch.float32, device=device)
                    / geometry.rotary_dim
                )
            )
            if geometry.rotary_dim
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        self.qk_norm = norm("rms", dimension=geometry.key_dim, eps=config.text["rms_norm_eps"], with_scale=False)
        self.query_factor = float(config.text["qk_scale_factor"])

        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        self.staged_pages = None
        self.window_row_stride = 0
        self.window_columns = None
        window_left = -1

        if geometry.window > 0:
            window_left = geometry.window - 1
            if mode == "prefill":
                if scratch.window_key is None or scratch.window_value is None:
                    raise ValueError("prefill sliding-window attention requires allocated window scratch")
                k_sample, v_sample = scratch.window_key, scratch.window_value
                rows = int(metadata.lengths.numel())
                self.staged_pages = persistent_copy(
                    torch.arange(k_sample.shape[0], dtype=torch.int32, device=device).view(rows, -1)
                )
                max_pages = int(self.staged_pages.shape[1])
            else:
                k_sample = pool.window_pages(layer, "key")
                v_sample = pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(geometry.window // PAGE_TOKENS, dtype=torch.int32, device=device)
                )
                max_pages = int(self.window_columns.numel())
        else:
            k_sample, v_sample = self.key_cache, self.value_cache
            max_pages = int(metadata.page_table.shape[1])

        self.k_pages = k_sample
        self.v_pages = v_sample
        self.attention = (
            attention
            if attention is not None
            else FlashInferFA2PagedAttention(
                num_qo_heads=geometry.heads,
                num_kv_heads=geometry.kv_heads,
                head_dim_qk=geometry.key_dim,
                head_dim_vo=geometry.value_dim,
                page_size=PAGE_TOKENS,
                max_tokens=warmup_tokens,
                batch_size=int(metadata.lengths.numel()),
                max_pages=max_pages,
                workspace=fa2_workspace,
                k_cache_sample=k_sample,
                v_cache_sample=v_sample,
                q_dtype=torch.bfloat16,
                kv_dtype=self.kv_dtype,
                causal=True,
                window_left=window_left,
            )
        )

    def _rotary(self, values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        left, right = values.chunk(2, -1)
        rotated = torch.cat((-right, left), -1)
        return values * cos[:, None] + rotated * sin[:, None]

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        del kwargs
        m = self._active_metadata
        if m is None:
            raise RuntimeError("Muse-Glimmer PreparedAttention requires active metadata during forward")
        a = self.geometry
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        tokens = flat.shape[0]

        if self.qkv_fused is not None:
            projected = _run_linear(self.qkv_fused, flat, self.scratch.projected[:tokens], self.exl3_scratch)
            q, k, v, gate = projected.split(
                (
                    a.heads * a.key_dim,
                    a.kv_heads * a.key_dim,
                    a.kv_heads * a.value_dim,
                    a.heads * a.value_dim,
                ),
                dim=-1,
            )
        else:
            q_proj, k_proj, v_proj, gate_proj = self.qkv_split
            q = _run_linear(q_proj, flat, self.scratch.q_slice[:tokens], self.exl3_scratch)
            k = _run_linear(k_proj, flat, self.scratch.k_slice[:tokens], self.exl3_scratch)
            v = _run_linear(v_proj, flat, self.scratch.v_slice[:tokens], self.exl3_scratch)
            gate = _run_linear(gate_proj, flat, self.scratch.gate_slice[:tokens], self.exl3_scratch)

        q = self.qk_norm(q.view(tokens, a.heads, a.key_dim)) * self.query_factor
        k = self.qk_norm(k.view(tokens, a.kv_heads, a.key_dim))
        v = v.view(tokens, a.kv_heads, a.value_dim).contiguous()
        if a.rotary_dim:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
            angles = torch.cat((frequencies, frequencies), -1)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            q, k = self._rotary(q, cos, sin), self._rotary(k, cos, sin)
        q = q.contiguous()
        k = k.contiguous()

        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages_tok = m.token_page_table[rows, columns]
            slots = torch.where(
                m.positions >= 0,
                pages_tok.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS).long(),
                torch.full_like(m.positions, -1, dtype=torch.int64),
            )
            paged_kv_write(k, v, self.k_pages, self.v_pages, slots)
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            pages = m.page_table
            k_cache, v_cache = self.k_pages, self.v_pages
        elif self.mode == "decode":
            pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).clamp(max=a.window).int()
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests].long() * (self.window_row_stride * PAGE_TOKENS)
                + m.positions.remainder(a.window).long(),
                torch.full_like(m.positions, -1, dtype=torch.int64),
            )
            paged_kv_write(k, v, self.k_pages, self.v_pages, slots)
            k_cache, v_cache = self.k_pages, self.v_pages
        else:
            stage_windows(self.key_cache, k, self.scratch.window_key, m)
            stage_windows(self.value_cache, v, self.scratch.window_value, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
            k_cache, v_cache = self.scratch.window_key, self.scratch.window_value

        attended = self.attention(
            q,
            k_cache,
            v_cache,
            pages,
            lengths,
            m.query_start_loc,
            self.scratch.attended[:tokens],
        )
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])

        gated = (attended * torch.sigmoid(gate.view_as(attended))).flatten(1).contiguous()
        out = _run_linear(self.o_proj, gated, self.scratch.output[:tokens], self.exl3_scratch)
        return out.view_as(hidden_states), None
