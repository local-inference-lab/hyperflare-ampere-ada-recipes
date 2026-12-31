# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer gated GQA-16:1 attention backed by FlashInfer FA2 and Humming/EXL3 linear ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation.persistent import persistent_copy

from hyperflare_ampere_ada_recipes.components.collectives import PreparedAllReduce
from hyperflare_ampere_ada_recipes.components.dflash2_kernels import (
    triton_commit_swa_verify,
    triton_stage_windows_fp8,
)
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
    prepare_linear,
)
from hyperflare_ampere_ada_recipes.components.paged_runtime import commit_window, stage_windows
from .config import PAGE_TOKENS
from .kernels import fused_qk_norm_rope_kv_write, fused_sigmoid_gate
from .pool import resolve_kv_dtype


@dataclass(frozen=True)
class StepAttentionContext:
    """Step-level attention metadata hoisted once per forward across all 52 layers."""

    cos: torch.Tensor
    sin: torch.Tensor
    global_slots: torch.Tensor
    global_lengths: torch.Tensor
    swa_slots: torch.Tensor | None
    swa_pages: torch.Tensor | None
    swa_lengths: torch.Tensor
    token_req_ids: torch.Tensor | None = None
    token_offsets: torch.Tensor | None = None


def resolve_linear(
    weight: PreparedHummingLinear | HummingLinearWeight | EXL3TrellisWeight | TrellisProjection,
    *,
    source: torch.Tensor,
    output: torch.Tensor,
    device: torch.device,
    locks: torch.Tensor | None,
    warmup_tokens: int,
    session=None,
    name: str = "linear",
) -> PreparedHummingLinear | TrellisProjection:
    """Resolve a Humming or EXL3 dense weight into a prepared callable linear operator."""
    if isinstance(weight, (PreparedHummingLinear, TrellisProjection)):
        return weight
    if isinstance(weight, EXL3TrellisWeight):
        if session is None:
            raise ValueError(f"{name}: EXL3 TrellisProjection requires an active preparation session")
        return TrellisProjection(source, weight, output, session=session, name=name)
    return prepare_linear(weight, device=device, locks=locks, warmup_tokens=warmup_tokens)


@dataclass(frozen=True)
class AttentionScratch:
    """Scratch storage shared across Muse Glimmer attention layers within one graph."""

    projected: torch.Tensor | None
    q_slice: torch.Tensor | None
    k_slice: torch.Tensor | None
    v_slice: torch.Tensor | None
    gate_slice: torch.Tensor | None
    q_normed: torch.Tensor
    k_normed: torch.Tensor | None
    attended: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor | None
    window_value: torch.Tensor | None
    partial: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config,
        tokens: int,
        device: torch.device | str,
        *,
        requests: int = 1,
        max_row_tokens: int = 0,
        kv_dtype: torch.dtype | str = torch.bfloat16,
        buffers=None,
        fused: bool = True,
        include_window: bool = True,
        shard=None,
    ) -> AttentionScratch:
        resolved_kv = resolve_kv_dtype(kv_dtype)
        geometries = [config.attention(i) for i in range(config.layers)]
        geometry = geometries[0]
        heads, kv_heads = geometry.local(shard)
        q_width = heads * geometry.key_dim
        kv_width = kv_heads * geometry.key_dim
        v_width = kv_heads * geometry.value_dim
        g_width = heads * geometry.value_dim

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

        q_normed = zeros(tokens, heads, geometry.key_dim)
        if include_window:
            k_normed = zeros(tokens, kv_heads, geometry.key_dim)
            window = max(a.window for a in geometries)
            pages = max(
                (tokens + max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS,
                requests * ((max(window, 0) + max(max_row_tokens, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS),
            )
            window_key = zeros(pages, PAGE_TOKENS, kv_heads, geometry.key_dim, dtype=resolved_kv)
            window_value = zeros(pages, PAGE_TOKENS, kv_heads, geometry.value_dim, dtype=resolved_kv)
        else:
            k_normed = None
            window_key = None
            window_value = None

        return cls(
            projected=projected,
            q_slice=q_slice,
            k_slice=k_slice,
            v_slice=v_slice,
            gate_slice=gate_slice,
            q_normed=q_normed,
            k_normed=k_normed,
            attended=zeros(tokens, heads, geometry.value_dim),
            gated=zeros(tokens, heads * geometry.value_dim),
            output=zeros(tokens, config.hidden),
            window_key=window_key,
            window_value=window_value,
            partial=(
                zeros(tokens, config.hidden)
                if shard is not None and shard.world_size > 1
                else None
            ),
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
        verify_kv_record: tuple[torch.Tensor, torch.Tensor] | None = None,
        session=None,
        name_prefix: str = "",
        shard=None,
        runtime=None,
        coordinator=None,
        prefill_runtime=None,
    ) -> None:
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Muse-Glimmer attention mode: {mode!r}")
        self.layer = layer
        self.mode = mode
        self.geometry = config.attention(layer)
        self.heads, self.kv_heads = self.geometry.local(shard)
        self.shard = shard
        self.scratch = scratch
        self.kv_dtype = pool.kv_dtype
        self._active_metadata = None
        self._active_step_ctx: StepAttentionContext | None = None
        device = scratch.output.device
        prefix = f"{name_prefix}layer{layer}.self_attn"

        warmup_tokens = int(scratch.output.shape[0])
        if isinstance(weights.qkv, (PreparedHummingLinear, HummingLinearWeight, EXL3TrellisWeight, TrellisProjection)):
            assert scratch.projected is not None
            self.qkv_fused = resolve_linear(
                weights.qkv,
                source=scratch.output,
                output=scratch.projected,
                device=device,
                locks=locks,
                warmup_tokens=warmup_tokens,
                session=session,
                name=f"{prefix}.qkv_proj",
            )
            self.qkv_split = None
            self.q_gate_paired = None
            self.k_v_paired = None
        else:
            self.qkv_fused = None
            q_w, k_w, v_w, gate_w = weights.qkv
            if (
                session is not None
                and isinstance(q_w, EXL3TrellisWeight)
                and isinstance(k_w, EXL3TrellisWeight)
                and isinstance(v_w, EXL3TrellisWeight)
                and isinstance(gate_w, EXL3TrellisWeight)
            ):
                assert (
                    scratch.q_slice is not None
                    and scratch.k_slice is not None
                    and scratch.v_slice is not None
                    and scratch.gate_slice is not None
                )
                self.q_gate_paired = PairedTrellisProjection(
                    scratch.output,
                    q_w,
                    gate_w,
                    scratch.q_slice,
                    scratch.gate_slice,
                    session=session,
                    name=f"{prefix}.q_gate_proj",
                )
                self.k_v_paired = PairedTrellisProjection(
                    scratch.output,
                    k_w,
                    v_w,
                    scratch.k_slice,
                    scratch.v_slice,
                    session=session,
                    name=f"{prefix}.k_v_proj",
                )
                self.qkv_split = None
            else:
                self.q_gate_paired = None
                self.k_v_paired = None
                slices = (
                    ("q_proj", scratch.q_slice),
                    ("k_proj", scratch.k_slice),
                    ("v_proj", scratch.v_slice),
                    ("gate_proj", scratch.gate_slice),
                )
                self.qkv_split = tuple(
                    resolve_linear(
                        part,
                        source=scratch.output,
                        output=dst,
                        device=device,
                        locks=locks,
                        warmup_tokens=warmup_tokens,
                        session=session,
                        name=f"{prefix}.{proj_name}",
                    )
                    for part, (proj_name, dst) in zip(weights.qkv, slices, strict=True)
                )
        self.output_target = scratch.output
        self.reduction = None
        world_size = 1 if shard is None else shard.world_size
        if world_size > 1:
            if scratch.partial is None:
                raise ValueError("TP2 attention requires partial output-projection storage")
            self.output_target = scratch.partial
            reduction_runtime = (
                prefill_runtime if mode == "prefill" and prefill_runtime is not None else runtime
            )
            if reduction_runtime is None:
                raise ValueError("TP2 attention requires a local all-reduce runtime")
            self.reduction = PreparedAllReduce(
                self.output_target,
                scratch.output,
                runtime=reduction_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{prefix}.output_reduce",
            ).functional(session=session)
        self.o_proj = resolve_linear(
            weights.output,
            source=scratch.gated,
            output=self.output_target,
            device=device,
            locks=locks,
            warmup_tokens=warmup_tokens,
            session=session,
            name=f"{prefix}.o_proj",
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
        self.qk_norm_eps = float(config.text["rms_norm_eps"])
        self.query_factor = float(config.text["qk_scale_factor"])

        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        self.staged_pages = None
        self.verify_pages_per_row = 0
        self._verify_k_rec: torch.Tensor | None = None
        self._verify_v_rec: torch.Tensor | None = None
        self.window_row_stride = 0
        self.window_columns = None
        window_left = -1

        if geometry.window > 0:
            window_left = geometry.window - 1
            if mode in ("prefill", "verify"):
                if scratch.window_key is None or scratch.window_value is None:
                    raise ValueError(f"{mode} sliding-window attention requires allocated window scratch")
                k_sample, v_sample = scratch.window_key, scratch.window_value
                rows = int(metadata.lengths.numel())
                max_pages = int(k_sample.shape[0]) // rows
                self.verify_pages_per_row = max_pages
                self.staged_pages = persistent_copy(
                    torch.arange(rows * max_pages, dtype=torch.int32, device=device).view(rows, max_pages)
                )
                if mode == "verify":
                    if verify_kv_record is not None:
                        self._verify_k_rec, self._verify_v_rec = verify_kv_record
                    else:
                        self._verify_k_rec = torch.zeros(
                            (warmup_tokens, self.kv_heads, geometry.key_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        self._verify_v_rec = torch.zeros(
                            (warmup_tokens, self.kv_heads, geometry.value_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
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
                num_qo_heads=self.heads,
                num_kv_heads=self.kv_heads,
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

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        del kwargs
        m = self._active_metadata
        if m is None:
            raise RuntimeError("Muse-Glimmer PreparedAttention requires active metadata during forward")
        step_ctx = self._active_step_ctx
        a = self.geometry
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        if not flat.is_contiguous():
            flat = flat.contiguous()
        tokens = flat.shape[0]

        if self.qkv_fused is not None:
            projected = self.qkv_fused(flat, output=self.scratch.projected[:tokens])
            q_in, k_in, v_in, gate = projected.split(
                (
                    self.heads * a.key_dim,
                    self.kv_heads * a.key_dim,
                    self.kv_heads * a.value_dim,
                    self.heads * a.value_dim,
                ),
                dim=-1,
            )
        elif self.q_gate_paired is not None and self.k_v_paired is not None:
            q_in, gate = self.q_gate_paired(
                flat,
                output_a=self.scratch.q_slice[:tokens],
                output_b=self.scratch.gate_slice[:tokens],
            )
            k_in, v_in = self.k_v_paired(
                flat,
                output_a=self.scratch.k_slice[:tokens],
                output_b=self.scratch.v_slice[:tokens],
            )
        else:
            q_proj, k_proj, v_proj, gate_proj = self.qkv_split
            q_in = q_proj(flat, output=self.scratch.q_slice[:tokens])
            k_in = k_proj(flat, output=self.scratch.k_slice[:tokens])
            v_in = v_proj(flat, output=self.scratch.v_slice[:tokens])
            gate = gate_proj(flat, output=self.scratch.gate_slice[:tokens])

        if a.rotary_dim:
            if step_ctx is not None:
                cos, sin = step_ctx.cos, step_ctx.sin
            else:
                freq = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
                cos, sin = freq.cos().bfloat16(), freq.sin().bfloat16()
        else:
            cos = sin = None

        q_out = self.scratch.q_normed[:tokens]

        if a.window < 0:
            if step_ctx is not None:
                slots = step_ctx.global_slots
                lengths = step_ctx.global_lengths
            else:
                columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
                rows = torch.arange(m.positions.numel(), device=m.positions.device)
                pages_tok = m.token_page_table[rows, columns]
                slots = torch.where(
                    m.positions >= 0,
                    pages_tok.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS).long(),
                    torch.full_like(m.positions, -1, dtype=torch.int64),
                )
                lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
            fused_qk_norm_rope_kv_write(
                q_in,
                k_in,
                v_in,
                q_out,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.qk_norm_eps,
                q_scale=self.query_factor,
                cos=cos,
                sin=sin,
                k_cache=self.k_pages,
                v_cache=self.v_pages,
                slots=slots,
                page_size=PAGE_TOKENS,
            )
            pages = m.page_table
            k_cache, v_cache = self.k_pages, self.v_pages
        elif self.mode == "decode":
            if step_ctx is not None and step_ctx.swa_slots is not None and step_ctx.swa_pages is not None:
                slots = step_ctx.swa_slots
                pages = step_ctx.swa_pages
                lengths = step_ctx.swa_lengths
            else:
                pages = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).int()
                lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).clamp(max=a.window).int()
                slots = torch.where(
                    m.positions >= 0,
                    m.state_rows[m.requests].long() * (self.window_row_stride * PAGE_TOKENS)
                    + m.positions.remainder(a.window).long(),
                    torch.full_like(m.positions, -1, dtype=torch.int64),
                )
            fused_qk_norm_rope_kv_write(
                q_in,
                k_in,
                v_in,
                q_out,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.qk_norm_eps,
                q_scale=self.query_factor,
                cos=cos,
                sin=sin,
                k_cache=self.k_pages,
                v_cache=self.v_pages,
                slots=slots,
                page_size=PAGE_TOKENS,
            )
            k_cache, v_cache = self.k_pages, self.v_pages
        else:
            assert self.scratch.k_normed is not None
            k_out = self.scratch.k_normed[:tokens]
            fused_qk_norm_rope_kv_write(
                q_in,
                k_in,
                v_in,
                q_out,
                num_q_heads=self.heads,
                num_kv_heads=self.kv_heads,
                head_dim=a.key_dim,
                eps=self.qk_norm_eps,
                q_scale=self.query_factor,
                cos=cos,
                sin=sin,
                k_out=k_out,
            )
            v_view = v_in.reshape(tokens, self.kv_heads, a.value_dim).contiguous()
            if self.mode == "verify":
                assert (
                    self._verify_k_rec is not None
                    and self._verify_v_rec is not None
                    and step_ctx is not None
                    and step_ctx.token_req_ids is not None
                    and step_ctx.token_offsets is not None
                )
                self._verify_k_rec[:tokens].copy_(k_out)
                self._verify_v_rec[:tokens].copy_(v_view)
                triton_stage_windows_fp8(
                    self.key_cache,
                    self.value_cache,
                    k_out,
                    v_view,
                    m.state_rows,
                    m.starts,
                    step_ctx.token_req_ids,
                    step_ctx.token_offsets,
                    self.scratch.window_key,
                    self.scratch.window_value,
                    ring_size=a.window,
                    page_size=PAGE_TOKENS,
                    pages_per_row=self.verify_pages_per_row,
                )
            else:
                stage_windows(self.key_cache, k_out, self.scratch.window_key, m)
                stage_windows(self.value_cache, v_view, self.scratch.window_value, m)
            pages = self.staged_pages
            lengths = (
                step_ctx.swa_lengths
                if step_ctx is not None
                else torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            )
            k_cache, v_cache = self.scratch.window_key, self.scratch.window_value

        attended = self.attention(
            q_out,
            k_cache,
            v_cache,
            pages,
            lengths,
            m.query_start_loc,
            self.scratch.attended[:tokens],
        )
        if a.window > 0 and self.mode == "prefill":
            commit_window(self.key_cache, k_out, m.state_rows[0], m.starts[0], m.lengths[0])
            commit_window(self.value_cache, v_view, m.state_rows[0], m.starts[0], m.lengths[0])

        gated = fused_sigmoid_gate(attended, gate, self.scratch.gated[:tokens])
        out = self.o_proj(gated, output=self.output_target[:tokens])
        if self.reduction is not None:
            out = self.reduction(self.output_target[:tokens], output=self.scratch.output[:tokens])
        return out.view_as(hidden_states), None

    def commit_verify(
        self,
        *,
        state_rows: torch.Tensor,
        base_positions: torch.Tensor,
        accepted_counts: torch.Tensor,
        token_req_ids: torch.Tensor,
        token_offsets: torch.Tensor,
    ) -> None:
        """Commit accepted verify SWA K/V tokens into this layer's circular ring."""
        if self.geometry.window <= 0 or self.mode != "verify":
            return
        assert self._verify_k_rec is not None and self._verify_v_rec is not None
        tokens = int(token_req_ids.shape[0])
        triton_commit_swa_verify(
            self._verify_k_rec[:tokens],
            self._verify_v_rec[:tokens],
            self.key_cache,
            self.value_cache,
            state_rows,
            base_positions,
            accepted_counts,
            token_req_ids,
            token_offsets,
            ring_size=self.geometry.window,
        )
