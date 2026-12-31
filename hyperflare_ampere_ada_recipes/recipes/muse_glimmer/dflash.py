# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 DFlash2 context projection, parallel block proposal, and verify round."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.grammar_delivery import publish_grammar_proposals
from ignition.components.sampling import RUNNING
from ignition.components.state import save_hidden, scatter_rows
from ignition.preparation.persistent import persistent_copy

from hyperflare_ampere_ada_recipes.components.collectives import PreparedAllGather, PreparedAllReduce
from hyperflare_ampere_ada_recipes.components.dflash2_kernels import (
    fused_context_kv_norm_rope_scatter,
    fused_draft_qk_norm_rope,
    grouped_conv_2d,
    grouped_conv_residual_norm,
    qwen3_rmsnorm,
    shortlist_topk,
    triton_stage_windows_fp8,
)
from hyperflare_ampere_ada_recipes.components.draft_sampling import (
    draft_block_layout,
    fused_selector_draft_walk,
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
    DenseLinearWeight,
    PreparedDenseLinear,
    PreparedHummingLinear,
    prepare_linear,
)
from hyperflare_ampere_ada_recipes.components.paged_runtime import (
    BATCH_VALIDATION_ERROR,
    Metadata,
    _mark_slot_errors,
)
from hyperflare_ampere_ada_recipes.components.sparse_verification import (
    PreparedSparseDraftVerification,
)
from hyperflare_ampere_ada_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
)
from .config import PAGE_TOKENS
from .draft_config import DraftConfig
from .draft_weights import DraftWeights
from .kernels import fused_silu_mul


def _alloc_zeros(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, buffers=None) -> torch.Tensor:
    if buffers is not None:
        return buffers.zeros(shape, dtype)
    return torch.zeros(shape, dtype=dtype, device=device)


def _resolve_draft_linear(
    weight,
    *,
    source: torch.Tensor,
    output: torch.Tensor,
    device: torch.device,
    locks: torch.Tensor | None,
    warmup_tokens: int,
    session=None,
    name: str = "draft_linear",
):
    if isinstance(weight, (PreparedHummingLinear, PreparedDenseLinear, TrellisProjection)):
        return weight
    if isinstance(weight, EXL3TrellisWeight):
        if session is None:
            raise ValueError(f"{name}: EXL3 draft projection requires an active preparation session")
        return TrellisProjection(source, weight, output, session=session, name=name)
    if isinstance(weight, DenseLinearWeight):
        return PreparedDenseLinear(weight)
    return prepare_linear(weight, device=device, locks=locks, warmup_tokens=warmup_tokens)


def _resolve_draft_dense(weight) -> PreparedDenseLinear:
    if isinstance(weight, PreparedDenseLinear):
        return weight
    return PreparedDenseLinear(weight)


class PreparedContext:
    """Projects captured 5-layer target hidden taps into all 5 circular DFlash2 KV rings."""

    def __init__(
        self,
        draft_weights: DraftWeights,
        pool,
        *,
        max_tokens: int,
        device: torch.device,
        locks: torch.Tensor | None = None,
        buffers=None,
        shared_buffers: dict[str, torch.Tensor | None] | None = None,
        session=None,
        name_prefix: str = "dflash.context.",
        shard=None,
        coordinator=None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
    ) -> None:
        self.weights = draft_weights
        self.config = draft_weights.config
        self.pool = pool
        self.device = device
        self.max_tokens = int(max_tokens)
        self.shard = shard
        self.coordinator = coordinator
        self.runtime = runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.embedding_runtime = embedding_runtime
        cfg = self.config
        h = cfg.hidden
        world_size = getattr(shard, "world_size", 1) if shard is not None else 1
        if world_size not in (1, 2):
            raise ValueError("DFlash context supports world size 1 or 2")
        self._context_tp2 = world_size == 2 and embedding_runtime is not None
        if world_size == 2 and not self._context_tp2:
            raise ValueError("TP2 context requires a hidden all-gather runtime")
        if self._context_tp2 and (h % world_size or cfg.kv_heads % world_size):
            raise ValueError("TP2 context requires divisible hidden and KV head counts")
        self.local_kv_heads = (
            cfg.kv_heads // world_size if self._context_tp2 else cfg.kv_heads
        )
        self.local_kv_dim = self.local_kv_heads * cfg.head_dim
        kv_dim = self.local_kv_dim
        aux_dim = len(cfg.target_layer_ids) * h
        local_hidden = h // world_size if self._context_tp2 else h
        self.local_projected = None
        self.hidden_gather = None

        if shared_buffers is not None:
            self.aux_buf = shared_buffers["aux_buf"]
            self.projected = shared_buffers["projected"]
            self.normed = shared_buffers["normed"]
            self.local_projected = shared_buffers.get("local_projected")
            self._owns_buffers = False
        else:
            self.aux_buf = _alloc_zeros((self.max_tokens, aux_dim), torch.bfloat16, device, buffers)
            self.projected = _alloc_zeros((self.max_tokens, h), torch.bfloat16, device, buffers)
            self.normed = _alloc_zeros((self.max_tokens, h), torch.bfloat16, device, buffers)
            if self._context_tp2:
                self.local_projected = _alloc_zeros(
                    (self.max_tokens, local_hidden), torch.bfloat16, device, buffers
                )
            self._owns_buffers = True

        fc_output = self.local_projected if self._context_tp2 else self.projected
        if fc_output is None:
            raise ValueError("TP2 context requires local fc projection storage")
        self.fc = _resolve_draft_linear(
            draft_weights.fc,
            source=self.aux_buf,
            output=fc_output,
            device=device,
            locks=locks,
            warmup_tokens=self.max_tokens,
            session=session,
            name=f"{name_prefix}fc",
        )
        if self._context_tp2:
            self.hidden_gather = PreparedAllGather(
                self.local_projected,
                self.projected,
                runtime=embedding_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name_prefix}hidden_gather",
            ).functional(session=session)

        context_kv = draft_weights.context_kv
        if isinstance(context_kv, tuple):
            if len(context_kv) != cfg.layers * 2:
                raise ValueError("EXL3 context K/V tuple must contain two projections per layer")
            self.kv_all_buf = None
            self.context_kv = None
            if shared_buffers is not None:
                self.layer_k_buf = shared_buffers["layer_k_buf"]
                self.layer_v_buf = shared_buffers["layer_v_buf"]
            else:
                self.layer_k_buf = _alloc_zeros(
                    (self.max_tokens, kv_dim), torch.bfloat16, device, buffers
                )
                self.layer_v_buf = _alloc_zeros(
                    (self.max_tokens, kv_dim), torch.bfloat16, device, buffers
                )
            pairs = []
            for i in range(cfg.layers):
                kp = _resolve_draft_linear(
                    context_kv[2 * i],
                    source=self.normed,
                    output=self.layer_k_buf,
                    device=device,
                    locks=locks,
                    warmup_tokens=self.max_tokens,
                    session=session,
                    name=f"{name_prefix}layer{i}.k_proj",
                )
                vp = _resolve_draft_linear(
                    context_kv[2 * i + 1],
                    source=self.normed,
                    output=self.layer_v_buf,
                    device=device,
                    locks=locks,
                    warmup_tokens=self.max_tokens,
                    session=session,
                    name=f"{name_prefix}layer{i}.v_proj",
                )
                pairs.append((kp, vp))
            self.layer_kv_projs = tuple(pairs)
        elif context_kv is not None:
            self.kv_all_buf = (
                shared_buffers["kv_all_buf"]
                if shared_buffers is not None
                else _alloc_zeros(
                    (self.max_tokens, cfg.layers * 2 * kv_dim), torch.bfloat16, device, buffers
                )
            )
            self.context_kv = _resolve_draft_linear(
                context_kv,
                source=self.normed,
                output=self.kv_all_buf,
                device=device,
                locks=locks,
                warmup_tokens=self.max_tokens,
                session=session,
                name=f"{name_prefix}kv_all",
            )
            self.layer_kv_projs = None
            self.layer_k_buf = None
            self.layer_v_buf = None
        else:
            self.kv_all_buf = None
            self.context_kv = None
            if shared_buffers is not None:
                self.layer_k_buf = shared_buffers["layer_k_buf"]
                self.layer_v_buf = shared_buffers["layer_v_buf"]
            else:
                self.layer_k_buf = _alloc_zeros(
                    (self.max_tokens, kv_dim), torch.bfloat16, device, buffers
                )
                self.layer_v_buf = _alloc_zeros(
                    (self.max_tokens, kv_dim), torch.bfloat16, device, buffers
                )
            pairs = []
            for i, lw in enumerate(draft_weights.layers):
                assert lw.k_proj is not None and lw.v_proj is not None
                if (
                    session is not None
                    and isinstance(lw.k_proj, EXL3TrellisWeight)
                    and isinstance(lw.v_proj, EXL3TrellisWeight)
                ):
                    pairs.append(
                        PairedTrellisProjection(
                            self.normed,
                            lw.k_proj,
                            lw.v_proj,
                            self.layer_k_buf,
                            self.layer_v_buf,
                            session=session,
                            name=f"{name_prefix}layer{i}.kv",
                        )
                    )
                else:
                    kp = _resolve_draft_linear(
                        lw.k_proj,
                        source=self.normed,
                        output=self.layer_k_buf,
                        device=device,
                        locks=locks,
                        warmup_tokens=self.max_tokens,
                        session=session,
                        name=f"{name_prefix}layer{i}.k_proj",
                    )
                    vp = _resolve_draft_linear(
                        lw.v_proj,
                        source=self.normed,
                        output=self.layer_v_buf,
                        device=device,
                        locks=locks,
                        warmup_tokens=self.max_tokens,
                        session=session,
                        name=f"{name_prefix}layer{i}.v_proj",
                    )
                    pairs.append((kp, vp))
            self.layer_kv_projs = tuple(pairs)

        self.rope_inverse = persistent_copy(
            1.0
            / (
                cfg.rope_theta
                ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device) / cfg.head_dim)
            )
        )
        self.k_rings = tuple(pool.draft_cache(i, "key") for i in range(cfg.layers))
        self.v_rings = tuple(pool.draft_cache(i, "value") for i in range(cfg.layers))

    def shared_buffers_for(self, tokens: int) -> dict[str, torch.Tensor | None]:
        """Return contiguous row-sliced views of this context's scratch for a smaller capacity."""
        if not 1 <= tokens <= self.max_tokens:
            raise ValueError(f"PreparedContext slice tokens={tokens} out of range [1, {self.max_tokens}]")
        buffers = {
            "aux_buf": self.aux_buf[:tokens],
            "projected": self.projected[:tokens],
            "normed": self.normed[:tokens],
            "kv_all_buf": None if self.kv_all_buf is None else self.kv_all_buf[:tokens],
            "layer_k_buf": None if self.layer_k_buf is None else self.layer_k_buf[:tokens],
            "layer_v_buf": None if self.layer_v_buf is None else self.layer_v_buf[:tokens],
        }
        if self.local_projected is not None:
            buffers["local_projected"] = self.local_projected[:tokens]
        return buffers

    def disposable_tensors(self) -> list[torch.Tensor]:
        if not self._owns_buffers:
            return []
        return [
            t
            for t in (
                self.aux_buf,
                self.projected,
                self.local_projected,
                self.normed,
                self.kv_all_buf,
                self.layer_k_buf,
                self.layer_v_buf,
            )
            if t is not None
        ]

    def absorb(
        self,
        auxiliary: torch.Tensor,
        positions: torch.Tensor,
        state_rows: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        """Project ``auxiliary [T, 5*H]`` and scatter valid tokens into circular draft KV rings."""
        tokens = int(auxiliary.shape[0])
        if tokens == 0:
            return
        cfg = self.config
        kv_dim = self.local_kv_dim
        ring = cfg.window

        fc_buffer = self.local_projected if self._context_tp2 else self.projected
        proj = self.fc(auxiliary, output=fc_buffer[:tokens])
        if self.hidden_gather is not None:
            proj = self.hidden_gather(fc_buffer[:tokens], output=self.projected[:tokens])
        normed = qwen3_rmsnorm(proj, self.weights.hidden_norm, cfg.eps, out=self.normed[:tokens])

        safe_pos = positions.clamp_min(0)
        freq = safe_pos.float()[:, None] * self.rope_inverse[None]
        cos = freq.cos().bfloat16()
        sin = freq.sin().bfloat16()

        slots = torch.where(
            valid_mask & (positions >= 0) & (state_rows > 0),
            state_rows.long() * ring + (safe_pos.long() % ring),
            -1,
        )

        if self.context_kv is not None:
            assert self.kv_all_buf is not None
            kv_all = self.context_kv(normed, output=self.kv_all_buf[:tokens])
            for i, lw in enumerate(self.weights.layers):
                off = i * 2 * kv_dim
                k_in = kv_all[:, off : off + kv_dim]
                v_in = kv_all[:, off + kv_dim : off + 2 * kv_dim]
                fused_context_kv_norm_rope_scatter(
                    k_in,
                    v_in,
                    lw.k_norm,
                    cos,
                    sin,
                    self.k_rings[i],
                    self.v_rings[i],
                    slots,
                    num_kv_heads=self.local_kv_heads,
                    head_dim=cfg.head_dim,
                    eps=cfg.eps,
                    ring_size=ring,
                )
        else:
            assert self.layer_kv_projs is not None
            assert self.layer_k_buf is not None and self.layer_v_buf is not None
            for i, (lw, proj_pair) in enumerate(zip(self.weights.layers, self.layer_kv_projs, strict=True)):
                if isinstance(proj_pair, PairedTrellisProjection):
                    k_in, v_in = proj_pair(
                        normed,
                        output_a=self.layer_k_buf[:tokens],
                        output_b=self.layer_v_buf[:tokens],
                    )
                else:
                    kp, vp = proj_pair
                    k_in = kp(normed, output=self.layer_k_buf[:tokens])
                    v_in = vp(normed, output=self.layer_v_buf[:tokens])
                fused_context_kv_norm_rope_scatter(
                    k_in,
                    v_in,
                    lw.k_norm,
                    cos,
                    sin,
                    self.k_rings[i],
                    self.v_rings[i],
                    slots,
                    num_kv_heads=self.local_kv_heads,
                    head_dim=cfg.head_dim,
                    eps=cfg.eps,
                    ring_size=ring,
                )


class PreparedDraft:
    """5-layer non-causal SWA-2048 DFlash2 block-diffusion drafter + fused selector walk."""

    def __init__(
        self,
        draft_weights: DraftWeights,
        embedding: torch.Tensor,
        head_linear,
        pool,
        fa2_workspace: FlashInferFA2Workspace,
        *,
        batch: int,
        width: int,
        valid_vocabulary: int,
        device: torch.device,
        locks: torch.Tensor | None = None,
        buffers=None,
        block_state: dict[str, torch.Tensor] | None = None,
        session=None,
        name_prefix: str = "dflash.draft.",
        shard=None,
        coordinator=None,
        runtime=None,
        vocabulary_runtime=None,
        embedding_runtime=None,
    ) -> None:
        if batch < 1 or not (2 <= width <= draft_weights.config.block_size):
            raise ValueError(
                f"PreparedDraft requires batch>=1 and 2 <= width <= {draft_weights.config.block_size}, got {(batch, width)}"
            )
        self.weights = draft_weights
        self.config: DraftConfig = draft_weights.config
        self.embedding = embedding
        self.pool = pool
        self.batch = int(batch)
        self.width = int(width)
        self.depth = self.width - 1
        self.valid_vocabulary = int(valid_vocabulary)
        self.device = device
        self.shard = shard
        self.coordinator = coordinator
        self.runtime = runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.embedding_runtime = embedding_runtime
        cfg = self.config
        blk = cfg.block_size
        n_blk = self.batch * blk
        n_head = self.batch * self.depth
        h = cfg.hidden
        world_size = getattr(shard, "world_size", 1) if shard is not None else 1
        if world_size not in (1, 2):
            raise ValueError("DFlash draft layers support world size 1 or 2")
        self._draft_tp2 = world_size == 2 and runtime is not None
        if world_size == 2 and not self._draft_tp2:
            raise ValueError("TP2 draft layers require a local all-reduce runtime")
        self._draft_io_tp2 = (
            self._draft_tp2 and embedding_runtime is not None and vocabulary_runtime is not None
        )
        if self._draft_tp2 and not self._draft_io_tp2:
            raise ValueError("TP2 draft requires hidden and vocabulary gather runtimes")
        if self._draft_tp2:
            if (
                h % world_size
                or cfg.intermediate % world_size
                or cfg.heads % world_size
                or cfg.kv_heads % world_size
            ):
                raise ValueError("TP2 draft layers require divisible hidden, intermediate, and head counts")
            if (cfg.heads // world_size) % (cfg.kv_heads // world_size):
                raise ValueError("TP2 draft layers require a valid local query/key-value GQA ratio")
        self.local_hidden = h // world_size if self._draft_tp2 else h
        self.local_intermediate = (
            cfg.intermediate // world_size if self._draft_tp2 else cfg.intermediate
        )
        self.local_query_heads = cfg.heads // world_size if self._draft_tp2 else cfg.heads
        self.local_kv_heads = cfg.kv_heads // world_size if self._draft_tp2 else cfg.kv_heads
        self.local_query_dim = self.local_query_heads * cfg.head_dim
        self.local_kv_dim = self.local_kv_heads * cfg.head_dim
        inter = self.local_intermediate
        q_dim = self.local_query_dim
        kv_dim = self.local_kv_dim
        conv_delta_dim = 2 * cfg.conv_taps * (h // cfg.conv_group)
        self.pages_per_row = (cfg.window + blk + PAGE_TOKENS - 1) // PAGE_TOKENS
        self._mutable_buffers: list[torch.Tensor] = []

        def z(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            tensor = _alloc_zeros(shape, dtype, device, buffers)
            self._mutable_buffers.append(tensor)
            return tensor

        # Mutable per-step scratch tensors (pooled via GraphBufferPool cursor when provided)
        self.draft_tokens_in = z((self.batch, blk), torch.int64)
        self.block_positions = z((n_blk,), torch.int64)
        self.hidden = z((n_blk, h))
        self.normed = z((n_blk, h))
        self.embedding_local = (
            z((n_blk, self.local_hidden)) if self._draft_tp2 else None
        )
        self.embedding_gather = None
        if self._draft_io_tp2:
            assert self.embedding_local is not None
            self.embedding_gather = PreparedAllGather(
                self.embedding_local,
                self.hidden,
                runtime=embedding_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name_prefix}embedding_gather",
            ).functional(session=session)
        self.conv_delta = z((n_blk, conv_delta_dim))
        self.conv_before = z((n_blk, h))
        self.qkv_buf = (
            z((n_blk, q_dim + 2 * kv_dim))
            if not isinstance(draft_weights.layers[0].qkv, tuple)
            else None
        )
        self.q_buf = z((n_blk, q_dim)) if self.qkv_buf is None else None
        self.k_buf = z((n_blk, kv_dim)) if self.qkv_buf is None else None
        self.v_buf = z((n_blk, kv_dim)) if self.qkv_buf is None else None
        self.q_normed = z((n_blk, self.local_query_heads, cfg.head_dim))
        self.k_normed = z((n_blk, self.local_kv_heads, cfg.head_dim))
        self.staged_k = z(
            (self.batch * self.pages_per_row, PAGE_TOKENS, self.local_kv_heads, cfg.head_dim),
            pool.draft_kv_dtype,
        )
        self.staged_v = z(
            (self.batch * self.pages_per_row, PAGE_TOKENS, self.local_kv_heads, cfg.head_dim),
            pool.draft_kv_dtype,
        )
        self.attended = z((n_blk, self.local_query_heads, cfg.head_dim))
        self.attn_out = z((n_blk, h))
        self.attn_partial = z((n_blk, h)) if self._draft_tp2 else None
        self.mlp_gate_up_buf = (
            z((n_blk, 2 * inter))
            if not isinstance(draft_weights.layers[0].mlp_gate_up, tuple)
            else None
        )
        self.mlp_gate_buf = z((n_blk, inter)) if self.mlp_gate_up_buf is None else None
        self.mlp_up_buf = z((n_blk, inter)) if self.mlp_gate_up_buf is None else None
        self.mlp_act = z((n_blk, inter))
        self.mlp_out = z((n_blk, h))
        self.mlp_partial = z((n_blk, h)) if self._draft_tp2 else None

        self.head_hidden = z((n_head, h))
        head_out_cols = getattr(head_linear, "out_features", self.valid_vocabulary)
        gathered_head_cols = head_out_cols * world_size if self._draft_io_tp2 else head_out_cols
        self.draft_logits_local = z((n_head, head_out_cols)) if self._draft_io_tp2 else None
        self.draft_logits = z((n_head, gathered_head_cols))
        self.vocabulary_gather = None
        if self._draft_io_tp2:
            assert self.draft_logits_local is not None
            max_rows = getattr(vocabulary_runtime, "max_batch_size", None)
            if max_rows is not None and n_head > int(max_rows):
                raise ValueError(
                    f"TP2 draft vocabulary gather rows={n_head} exceed runtime capacity={int(max_rows)}"
                )
            self.vocabulary_gather = PreparedAllGather(
                self.draft_logits_local,
                self.draft_logits,
                runtime=vocabulary_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name_prefix}lm_head.vocabulary_gather",
            ).functional(session=session)
        self.shortlist_vals = z((self.batch, self.depth, cfg.selector_top_k), torch.float32)
        self.shortlist_ids = z((self.batch, self.depth, cfg.selector_top_k), torch.int64)
        self.selector_feat = z((n_head, cfg.selector_rank))

        layout = draft_block_layout(self.batch, self.depth, support_width=cfg.selector_top_k, compact=True)
        if block_state is not None:
            self.block_state = block_state
        else:
            self.block_state = {k: z(shape, dt) for k, (shape, dt) in layout.items()}

        # Constant index tables (persistent, never pooled or zeroed on export)
        self.logit_indices = persistent_copy(
            torch.cat(
                [torch.arange(b * blk + 1, b * blk + self.width, dtype=torch.int32, device=device) for b in range(self.batch)]
            )
        )
        self.block_req_ids = persistent_copy(
            torch.arange(self.batch, dtype=torch.int64, device=device).repeat_interleave(blk)
        )
        self.block_offsets = persistent_copy(
            torch.arange(blk, dtype=torch.int64, device=device).repeat(self.batch)
        )
        self.blk_arange = persistent_copy(torch.arange(blk, dtype=torch.int64, device=device))
        self.qo_indptr = persistent_copy(
            torch.arange(0, self.batch + 1, dtype=torch.int32, device=device) * blk
        )
        self.staged_pages = persistent_copy(
            torch.arange(self.batch * self.pages_per_row, dtype=torch.int32, device=device).view(
                self.batch, self.pages_per_row
            )
        )
        self.rope_inverse = persistent_copy(
            1.0
            / (
                cfg.rope_theta
                ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device) / cfg.head_dim)
            )
        )
        self.k_rings = tuple(pool.draft_cache(i, "key") for i in range(cfg.layers))
        self.v_rings = tuple(pool.draft_cache(i, "value") for i in range(cfg.layers))

        # Shared non-causal SWA-2048 FlashInfer FA2 operator across all 5 draft layers
        self.fa2 = FlashInferFA2PagedAttention(
            num_qo_heads=self.local_query_heads,
            num_kv_heads=self.local_kv_heads,
            head_dim_qk=cfg.head_dim,
            head_dim_vo=cfg.head_dim,
            page_size=PAGE_TOKENS,
            max_tokens=n_blk,
            batch_size=self.batch,
            max_pages=self.pages_per_row,
            workspace=fa2_workspace,
            k_cache_sample=self.staged_k,
            v_cache_sample=self.staged_v,
            q_dtype=torch.bfloat16,
            kv_dtype=pool.draft_kv_dtype,
            causal=False,
            window_left=cfg.window - 1,
        )

        # Prepare per-layer projections and their fixed-shape reductions.
        self.layer_ops = []
        self.attention_reductions = []
        self.mlp_reductions = []
        for i, lw in enumerate(draft_weights.layers):
            att_conv_proj = _resolve_draft_dense(lw.attention_conv.kernel_projection)
            mlp_conv_proj = _resolve_draft_dense(lw.mlp_conv.kernel_projection)
            if not isinstance(lw.qkv, tuple):
                assert self.qkv_buf is not None
                qkv_op = _resolve_draft_linear(
                    lw.qkv,
                    source=self.conv_before,
                    output=self.qkv_buf,
                    device=device,
                    locks=locks,
                    warmup_tokens=n_blk,
                    session=session,
                    name=f"{name_prefix}layer{i}.qkv",
                )
            else:
                assert self.q_buf is not None and self.k_buf is not None and self.v_buf is not None
                qw, kw, vw = lw.qkv
                qkv_op = (
                    _resolve_draft_linear(
                        qw, source=self.conv_before, output=self.q_buf, device=device, locks=locks,
                        warmup_tokens=n_blk, session=session, name=f"{name_prefix}layer{i}.q_proj",
                    ),
                    _resolve_draft_linear(
                        kw, source=self.conv_before, output=self.k_buf, device=device, locks=locks,
                        warmup_tokens=n_blk, session=session, name=f"{name_prefix}layer{i}.k_proj",
                    ),
                    _resolve_draft_linear(
                        vw, source=self.conv_before, output=self.v_buf, device=device, locks=locks,
                        warmup_tokens=n_blk, session=session, name=f"{name_prefix}layer{i}.v_proj",
                    ),
                )
            attn_output_target = self.attn_partial if self._draft_tp2 else self.attn_out
            attention_reduction = None
            if self._draft_tp2:
                assert self.attn_partial is not None
                attention_reduction = PreparedAllReduce(
                    self.attn_partial,
                    self.attn_out,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name_prefix}layer{i}.self_attn.output_reduce",
                ).functional(session=session)
            o_op = _resolve_draft_linear(
                lw.o_proj,
                source=self.attended.view(n_blk, q_dim),
                output=attn_output_target,
                device=device,
                locks=locks,
                warmup_tokens=n_blk,
                session=session,
                name=f"{name_prefix}layer{i}.o_proj",
            )
            if not isinstance(lw.mlp_gate_up, tuple):
                assert self.mlp_gate_up_buf is not None
                gu_op = _resolve_draft_linear(
                    lw.mlp_gate_up,
                    source=self.normed,
                    output=self.mlp_gate_up_buf,
                    device=device,
                    locks=locks,
                    warmup_tokens=n_blk,
                    session=session,
                    name=f"{name_prefix}layer{i}.gate_up",
                )
            else:
                assert self.mlp_gate_buf is not None and self.mlp_up_buf is not None
                gw, uw = lw.mlp_gate_up
                gu_op = (
                    _resolve_draft_linear(
                        gw, source=self.normed, output=self.mlp_gate_buf, device=device, locks=locks,
                        warmup_tokens=n_blk, session=session, name=f"{name_prefix}layer{i}.gate_proj",
                    ),
                    _resolve_draft_linear(
                        uw, source=self.normed, output=self.mlp_up_buf, device=device, locks=locks,
                        warmup_tokens=n_blk, session=session, name=f"{name_prefix}layer{i}.up_proj",
                    ),
                )
            mlp_output_target = self.mlp_partial if self._draft_tp2 else self.mlp_out
            mlp_reduction = None
            if self._draft_tp2:
                assert self.mlp_partial is not None
                mlp_reduction = PreparedAllReduce(
                    self.mlp_partial,
                    self.mlp_out,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=f"{name_prefix}layer{i}.mlp.down_reduce",
                ).functional(session=session)
            down_op = _resolve_draft_linear(
                lw.mlp_down,
                source=self.mlp_act,
                output=mlp_output_target,
                device=device,
                locks=locks,
                warmup_tokens=n_blk,
                session=session,
                name=f"{name_prefix}layer{i}.down_proj",
            )
            self.layer_ops.append((att_conv_proj, qkv_op, o_op, mlp_conv_proj, gu_op, down_op))
            self.attention_reductions.append(attention_reduction)
            self.mlp_reductions.append(mlp_reduction)

        self.head_op = _resolve_draft_linear(
            head_linear,
            source=self.head_hidden,
            output=self.draft_logits_local if self._draft_io_tp2 else self.draft_logits,
            device=device,
            locks=locks,
            warmup_tokens=n_head,
            session=session,
            name=f"{name_prefix}lm_head",
        )
        self.selector_proj = _resolve_draft_dense(draft_weights.selector.hidden_projection)
        self.selector_weights_dict = {
            "predecessor": draft_weights.selector.predecessor_codebook,
            "successor": draft_weights.selector.successor_codebook,
        }

    def disposable_tensors(self) -> list[torch.Tensor]:
        """Return every mutable draft buffer allocated by this prepared draft."""
        return list(self._mutable_buffers)

    def _select_shortlist(self, raw_logits: torch.Tensor) -> torch.Tensor:
        """Gather raw rank logits when needed and apply the public valid-vocabulary top-k."""
        if self.vocabulary_gather is not None:
            assert self.draft_logits_local is not None
            # Shortlist the raw padded logits by valid vocabulary, without target softcapping.
            raw_logits = self.vocabulary_gather(
                self.draft_logits_local, output=self.draft_logits
            )
        shortlist_topk(
            raw_logits,
            k=self.config.selector_top_k,
            valid_vocab=self.valid_vocabulary,
            out_values=self.shortlist_vals.view(-1, self.config.selector_top_k),
            out_indices=self.shortlist_ids.view(-1, self.config.selector_top_k),
        )
        return raw_logits

    def propose(
        self,
        *,
        pending_tokens: torch.Tensor,
        history_starts: torch.Tensor,
        state_rows: torch.Tensor,
        active: torch.Tensor,
        limits: torch.Tensor,
        requests,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        seed: torch.Tensor,
        base_offset: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run 5-layer DFlash2 block forward + fused selector walk, returning compact ``block_state``."""
        cfg = self.config
        blk = cfg.block_size
        b = self.batch
        n_blk = b * blk
        q_dim = self.local_query_dim
        kv_dim = self.local_kv_dim

        # 1. Build 16-token block inputs: [pending_token, mask_token_id, ..., mask_token_id]
        self.draft_tokens_in.fill_(cfg.mask_token_id)
        safe_pending = torch.where(
            active & (pending_tokens >= 0) & (pending_tokens < self.valid_vocabulary),
            pending_tokens,
            0,
        )
        self.draft_tokens_in[:, 0].copy_(safe_pending)
        flat_ids = self.draft_tokens_in.view(-1)
        if self.embedding_gather is not None:
            # Gather hidden-column shards before replicated norm and convolution layers.
            assert self.embedding_local is not None
            torch.index_select(self.embedding, 0, flat_ids, out=self.embedding_local)
            self.embedding_gather(self.embedding_local, output=self.hidden)
        else:
            torch.index_select(self.embedding, 0, flat_ids, out=self.hidden)

        # Block positions: safe_history_starts[req] + (0 .. 15); inactive rows clamp to 0 so FA2 reads valid page-0 slots.
        safe_history_starts = torch.where(active, history_starts.clamp_min(0), 0)
        pos_2d = safe_history_starts[:, None] + self.blk_arange[None, :]
        self.block_positions.copy_(pos_2d.view(-1))
        freq = self.block_positions.float()[:, None] * self.rope_inverse[None]
        cos = freq.cos().bfloat16()
        sin = freq.sin().bfloat16()

        # Effective KV cache lengths for non-causal FA2: min(safe_history_start, 2048) + 16
        hist_len = safe_history_starts.clamp(0, cfg.window).to(torch.int32)
        kv_lengths = torch.where(active, hist_len + blk, blk).to(torch.int32)
        safe_state_rows = torch.where(active, state_rows, -1)

        # 2. 5 DFlash2 layers
        qwen3_rmsnorm(self.hidden, self.weights.layers[0].input_layernorm, cfg.eps, out=self.normed)
        for i, (lw, ops) in enumerate(zip(self.weights.layers, self.layer_ops, strict=True)):
            att_conv_proj, qkv_op, o_op, mlp_conv_proj, gu_op, down_op = ops

            delta = att_conv_proj(self.normed, output=self.conv_delta)
            grouped_conv_2d(
                self.normed,
                delta,
                lw.attention_conv.base_kernel,
                group=cfg.conv_group,
                width=blk,
                taps=cfg.conv_taps,
                side=0,
                out=self.conv_before,
            )

            if not isinstance(qkv_op, tuple):
                assert self.qkv_buf is not None
                proj = qkv_op(self.conv_before, output=self.qkv_buf)
                q_in, k_in, v_in = proj.split((q_dim, kv_dim, kv_dim), dim=-1)
            else:
                assert self.q_buf is not None and self.k_buf is not None and self.v_buf is not None
                q_in = qkv_op[0](self.conv_before, output=self.q_buf)
                k_in = qkv_op[1](self.conv_before, output=self.k_buf)
                v_in = qkv_op[2](self.conv_before, output=self.v_buf)

            fused_draft_qk_norm_rope(
                q_in,
                k_in,
                lw.q_norm,
                lw.k_norm,
                cos,
                sin,
                self.q_normed,
                self.k_normed,
                num_q_heads=self.local_query_heads,
                num_kv_heads=self.local_kv_heads,
                head_dim=cfg.head_dim,
                eps=cfg.eps,
            )

            triton_stage_windows_fp8(
                self.k_rings[i],
                self.v_rings[i],
                self.k_normed,
                v_in.reshape(n_blk, self.local_kv_heads, cfg.head_dim),
                safe_state_rows,
                safe_history_starts,
                self.block_req_ids,
                self.block_offsets,
                self.staged_k,
                self.staged_v,
                ring_size=cfg.window,
                page_size=PAGE_TOKENS,
                pages_per_row=self.pages_per_row,
            )

            self.fa2(
                self.q_normed,
                self.staged_k,
                self.staged_v,
                self.staged_pages,
                kv_lengths,
                self.qo_indptr,
                self.attended,
                already_planned=(i > 0),
            )
            attn_out = o_op(
                self.attended.view(n_blk, q_dim),
                output=self.attn_partial if self._draft_tp2 else self.attn_out,
            )
            if self.attention_reductions[i] is not None:
                assert self.attn_partial is not None
                attn_out = self.attention_reductions[i](
                    self.attn_partial, output=self.attn_out
                )

            grouped_conv_residual_norm(
                attn_out,
                delta,
                lw.attention_conv.base_kernel,
                self.hidden,
                lw.post_attention_layernorm,
                group=cfg.conv_group,
                width=blk,
                taps=cfg.conv_taps,
                side=1,
                eps=cfg.eps,
                out_residual=self.hidden,
                out_norm=self.normed,
            )

            mlp_delta = mlp_conv_proj(self.normed, output=self.conv_delta)
            grouped_conv_2d(
                self.normed,
                mlp_delta,
                lw.mlp_conv.base_kernel,
                group=cfg.conv_group,
                width=blk,
                taps=cfg.conv_taps,
                side=0,
                out=self.conv_before,
            )
            if not isinstance(gu_op, tuple):
                assert self.mlp_gate_up_buf is not None
                gu = gu_op(self.conv_before, output=self.mlp_gate_up_buf)
                gate, up = gu.chunk(2, dim=-1)
            else:
                assert self.mlp_gate_buf is not None and self.mlp_up_buf is not None
                gate = gu_op[0](self.conv_before, output=self.mlp_gate_buf)
                up = gu_op[1](self.conv_before, output=self.mlp_up_buf)
            fused_silu_mul(gate, up, self.mlp_act)
            mlp_out = down_op(
                self.mlp_act,
                output=self.mlp_partial if self._draft_tp2 else self.mlp_out,
            )
            if self.mlp_reductions[i] is not None:
                assert self.mlp_partial is not None
                mlp_out = self.mlp_reductions[i](self.mlp_partial, output=self.mlp_out)

            if i + 1 < cfg.layers:
                grouped_conv_residual_norm(
                    mlp_out,
                    mlp_delta,
                    lw.mlp_conv.base_kernel,
                    self.hidden,
                    self.weights.layers[i + 1].input_layernorm,
                    group=cfg.conv_group,
                    width=blk,
                    taps=cfg.conv_taps,
                    side=1,
                    eps=cfg.eps,
                    out_residual=self.hidden,
                    out_norm=self.normed,
                )
            else:
                grouped_conv_residual_norm(
                    mlp_out,
                    mlp_delta,
                    lw.mlp_conv.base_kernel,
                    self.hidden,
                    self.weights.norm,
                    group=cfg.conv_group,
                    width=blk,
                    taps=cfg.conv_taps,
                    side=1,
                    eps=cfg.eps,
                    out_norm=self.head_hidden,
                    indices=self.logit_indices,
                )

        # 3. Unsoftcapped raw target lm_head + top-16 shortlist + selector projection + fused walk
        raw_logits = self.head_op(
            self.head_hidden,
            output=self.draft_logits_local if self._draft_io_tp2 else self.draft_logits,
        )
        self._select_shortlist(raw_logits)
        feat = self.selector_proj(self.head_hidden, output=self.selector_feat).view(b, self.depth, cfg.selector_rank)
        fused_selector_draft_walk(
            self.selector_weights_dict,
            feat,
            self.shortlist_vals,
            self.shortlist_ids,
            safe_pending,
            requests,
            slots,
            generations,
            live_rows,
            seed,
            base_offset,
            self.block_state,
            active=active,
            limits=limits,
            compact=True,
            valid_vocabulary=self.valid_vocabulary,
        )
        return self.block_state


@dataclass
class DFlashRoundContext:
    """Shared device-resident runtime handles for DFlash2 speculative rounds."""

    weights: object
    draft_weights: DraftWeights
    pool: object
    requests: object
    inputs: object
    completion: object
    frame: torch.Tensor
    sequence: torch.Tensor
    rng: object
    draft_offset: torch.Tensor
    draft_generation: torch.Tensor
    fa2_workspace: FlashInferFA2Workspace
    locks: torch.Tensor | None
    session: object | None
    grammar_delivery: object | None = None
    shard: object | None = None
    coordinator: object | None = None
    runtime: object | None = None
    vocabulary_runtime: object | None = None
    embedding_runtime: object | None = None


class PreparedDFlashRound:
    """Complete CUDA-graph-safe DFlash2 round: propose -> verify -> commit -> SWA/context absorb."""

    def __init__(
        self,
        ctx: DFlashRoundContext,
        target_decoder,
        verify_metadata: Metadata,
        context_absorber: PreparedContext,
        *,
        batch: int,
        width: int,
        packed_tokens: int,
        head_linear,
        buffers=None,
        name_prefix: str = "",
    ) -> None:
        self.ctx = ctx
        self.target_decoder = target_decoder
        self.verify_metadata = verify_metadata
        self.context_absorber = context_absorber
        self.batch = int(batch)
        self.width = int(width)
        self.packed_tokens = int(packed_tokens)
        if isinstance(context_absorber, PreparedContext):
            for field in ("shard", "coordinator", "runtime", "vocabulary_runtime", "embedding_runtime"):
                if getattr(context_absorber, field, None) is not getattr(ctx, field, None):
                    raise ValueError("DFlash round context and absorber runtime handles must match")
            if context_absorber.max_tokens < self.packed_tokens:
                raise ValueError("DFlash context capacity is smaller than packed verify rows")
        device = ctx.inputs.row_slot_ids.device
        vocab = int(ctx.requests.vocab_size)
        blocks = int(ctx.inputs.page_tables.shape[1])
        self.device = device
        self.vocab = vocab
        self.blocks = blocks
        self._mutable_buffers: list[torch.Tensor] = []

        def z(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            tensor = _alloc_zeros(shape, dtype, device, buffers)
            self._mutable_buffers.append(tensor)
            return tensor

        self.candidates = z((self.batch, self.width), torch.int64)
        self.packed_ids = z((self.packed_tokens,), torch.int64)
        self.packed_positions = z((self.packed_tokens,), torch.int64).fill_(-1)
        self.packed_req_ids = z((self.packed_tokens,), torch.int64).fill_(-1)
        self.packed_offsets = z((self.packed_tokens,), torch.int64).fill_(-1)
        self.packed_state_rows = z((self.packed_tokens,), torch.int64).fill_(-1)
        self.packed_valid = z((self.packed_tokens,), torch.bool)
        self.sample_indices = z((self.batch * self.width,), torch.int64)
        self.row_offsets = z((self.batch,), torch.int32)
        self._p_ext_ids = z((self.packed_tokens + 1,), torch.int64)
        self._p_ext_pos = z((self.packed_tokens + 1,), torch.int64).fill_(-1)
        self._p_ext_req = z((self.packed_tokens + 1,), torch.int64).fill_(-1)
        self._p_ext_off = z((self.packed_tokens + 1,), torch.int64).fill_(-1)
        self._p_ext_sr = z((self.packed_tokens + 1,), torch.int64).fill_(-1)
        self._p_ext_val = z((self.packed_tokens + 1,), torch.bool)

        # Constant index helpers (persistent, never pooled or zeroed)
        self.row_arange = persistent_copy(torch.arange(self.batch, dtype=torch.int64, device=device))
        self.pack_arange = persistent_copy(torch.arange(self.packed_tokens, dtype=torch.int64, device=device))
        self.width_arange = persistent_copy(torch.arange(self.width, dtype=torch.int64, device=device))
        self.block_ids = persistent_copy(torch.arange(blocks, dtype=torch.int64, device=device))
        self.slot_ids = persistent_copy(torch.arange(ctx.requests.capacity, dtype=torch.int64, device=device))

        row_args = (
            ctx.requests,
            ctx.inputs.row_slot_ids[: self.batch],
            ctx.inputs.row_generations[: self.batch],
            ctx.inputs.live_rows,
        )
        limits = ctx.inputs.query_lengths[: self.batch]

        # Allocate block_state BEFORE forking draft_cursor/verify_cursor so draft supports stay disjoint across steps 1..4.
        block_state: dict[str, torch.Tensor] | None = None
        if self.width > 1:
            block_layout = draft_block_layout(
                self.batch,
                self.width - 1,
                support_width=ctx.draft_weights.config.selector_top_k,
                compact=True,
            )
            block_state = {k: z(shape, dt) for k, (shape, dt) in block_layout.items()}
            self.draft_prefix_ids = block_state["sampled"]
        else:
            self.draft_prefix_ids = z((self.batch, 0), torch.int64)

        # Draft intermediates finish before target_dist/verify_op/commit_op; share forked cursors when pooled
        draft_cursor = buffers.fork() if buffers is not None else None
        verify_cursor = buffers.fork() if buffers is not None else None

        if self.width > 1:
            self.draft = PreparedDraft(
                ctx.draft_weights,
                ctx.weights.embedding,
                head_linear,
                ctx.pool,
                ctx.fa2_workspace,
                batch=self.batch,
                width=self.width,
                valid_vocabulary=vocab,
                device=device,
                locks=ctx.locks,
                buffers=draft_cursor,
                block_state=block_state,
                session=ctx.session,
                name_prefix=f"{name_prefix}draft.",
                shard=ctx.shard,
                coordinator=ctx.coordinator,
                runtime=ctx.runtime,
                vocabulary_runtime=ctx.vocabulary_runtime,
                embedding_runtime=ctx.embedding_runtime,
            )
        else:
            self.draft = None

        logits_2d = target_decoder.scratch.logits[: self.packed_tokens]
        dist_layout = PreparedSpeculativeDistributions.scratch_layout(self.batch, self.width, vocab)
        dist_workspace = (
            {k: verify_cursor.zeros(shape, dt) for k, (shape, dt) in dist_layout.items()}
            if verify_cursor is not None
            else None
        )
        self.target_dist = PreparedSpeculativeDistributions(
            logits_2d,
            *row_args,
            self.draft_prefix_ids,
            token_limits=limits,
            row_offsets=self.row_offsets,
            workspace=dist_workspace,
            sample_indices=self.sample_indices,
            batch=self.batch,
            width=self.width,
            grammar_delivery=ctx.grammar_delivery,
        )
        self.target_dist.prepare()

        self.verify_op = PreparedSparseDraftVerification(
            batch=self.batch,
            width=self.width,
            support_width=ctx.draft_weights.config.selector_top_k,
            vocab_size=vocab,
            requests=ctx.requests,
            rng=ctx.rng,
            device=device,
            buffers=verify_cursor,
        )
        self.commit_op = PreparedSpeculativeCommit(
            ctx.requests,
            self.verify_op.output,
            self.candidates,
            ctx.inputs.row_slot_ids[: self.batch],
            ctx.inputs.row_generations[: self.batch],
            ctx.inputs.live_rows,
            ctx.completion,
            ctx.frame,
            ctx.sequence,
            logits=logits_2d,
            compact_logits=True,
            rng=ctx.rng,
            token_limits=limits,
            draft_context_lag=0,
            buffers=verify_cursor,
            grammar_delivery=ctx.grammar_delivery,
        )
        self.verify_op.prepare()
        self.commit_op.prepare()
        if buffers is not None and draft_cursor is not None and verify_cursor is not None:
            buffers.join(draft_cursor, verify_cursor)

    def disposable_tensors(self) -> list[torch.Tensor]:
        tensors: list[torch.Tensor] = list(self._mutable_buffers)
        if self.draft is not None:
            disposable = getattr(self.draft, "disposable_tensors", None)
            if disposable is not None:
                tensors.extend(disposable())
        if self.target_dist.library_scratch is not None:
            tensors.extend(self.target_dist.library_scratch)
        norm = getattr(self.target_dist, "normalization", None)
        if norm is not None:
            for attr in ("maxima", "masses", "totals"):
                buf = getattr(norm, attr, None)
                if buf is not None:
                    tensors.append(buf)
        if self.draft is not None:
            buf = getattr(self.draft.fa2.wrapper, "_kv_lens_buffer", None)
            if buf is not None:
                tensors.append(buf)
        return tensors

    def _validate_and_begin(
        self,
        slots: torch.Tensor,
        safe: torch.Tensor,
        limits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = self.ctx
        r = ctx.requests
        inp = ctx.inputs
        b, w, p_cap = self.batch, self.width, self.packed_tokens

        gens = inp.row_generations[:b]
        submitted = self.row_arange < inp.live_rows[0]
        resident = submitted & (slots >= 0) & (slots < r.capacity) & (gens == r.generation[safe])
        present = resident & (r.status[safe] == RUNNING)
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        live_rows_valid = (inp.live_rows[0] >= 0) & (inp.live_rows[0] <= b)

        lim_i64 = limits.long()
        before = r.consumed_tokens[safe]
        end = before + lim_i64.clamp_min(0)
        pages = inp.page_tables[safe]
        required_pages = (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        page_bounds_ok = (
            ((pages >= 0) & (pages < ctx.pool.memory_capacity[1]))
            | (self.block_ids[None, :] >= required_pages)
        ).all(1)
        state_row = inp.request_state_rows[safe, 0]
        state_row_ok = (state_row > 0) & (state_row < ctx.pool.memory_capacity[0])
        pending = r.pending_token[safe]
        pending_ok = (pending >= 0) & (pending < self.vocab)

        # Fail closed on packed capacity overflow rather than silently dropping tokens
        prelim = (
            present
            & (~duplicate)
            & live_rows_valid
            & (lim_i64 >= 1)
            & (lim_i64 <= w)
            & (before >= 0)
            & (end <= self.blocks * PAGE_TOKENS)
            & page_bounds_ok
            & state_row_ok
            & pending_ok
        )
        prelim_lens = torch.where(prelim, lim_i64, 0)
        prelim_ends = prelim_lens.cumsum(0)
        fits_packed = prelim_ends <= p_cap

        active = prelim & fits_packed
        bad = present & (~active)
        _mark_slot_errors(r, slots, bad, BATCH_VALIDATION_ERROR)

        max_sr = (ctx.pool.memory_capacity[0] - 1).clamp_min(0)
        safe_sr = torch.where(active, torch.minimum(state_row.clamp_min(0), max_sr), 0)
        return active, before, pending, safe_sr

    def __call__(self) -> None:
        ctx = self.ctx
        b, w, p_cap = self.batch, self.width, self.packed_tokens
        slots = ctx.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, ctx.requests.capacity - 1)
        limits = ctx.inputs.query_lengths[:b]

        active, before, pending, safe_sr = self._validate_and_begin(slots, safe, limits)

        # 1. Propose draft tokens when width > 1
        self.candidates.zero_()
        self.candidates[:, 0].copy_(torch.where(active, pending, 0))
        block_state: dict[str, torch.Tensor] | None = None
        if self.width > 1:
            assert self.draft is not None
            base_offset = torch.where(
                ctx.draft_generation[safe] == ctx.requests.generation[safe],
                ctx.draft_offset[safe],
                0,
            )
            seed = ctx.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
            block_state = self.draft.propose(
                pending_tokens=pending,
                history_starts=before,
                state_rows=safe_sr,
                active=active,
                limits=limits,
                requests=ctx.requests,
                slots=ctx.inputs.row_slot_ids[:b],
                generations=ctx.inputs.row_generations[:b],
                live_rows=ctx.inputs.live_rows,
                seed=seed,
                base_offset=base_offset,
            )
            self.candidates[:, 1:].copy_(block_state["sampled"])
            match = active[None, :] & (slots[None, :] == self.slot_ids[:, None])
            matched = match.any(1)
            base_by_slot = torch.where(match, base_offset[None, :], 0).sum(1)
            ctx.draft_offset.copy_(torch.where(matched, base_by_slot + 4 * (w - 1), ctx.draft_offset))
            ctx.draft_generation.copy_(torch.where(matched, ctx.requests.generation, ctx.draft_generation))

        # 2. Pack active request tokens into [packed_tokens] and populate verify_metadata
        eff_lens = torch.where(active, limits.clamp(0, w), 0).to(torch.int32)
        ends = eff_lens.cumsum(0, dtype=torch.int32)
        starts = ends - eff_lens
        self.row_offsets.copy_(starts)

        clamped_ends = ends.clamp(max=p_cap)
        clamped_starts = starts.clamp(max=p_cap)
        clamped_lens = (clamped_ends - clamped_starts).clamp_min(0)

        slot_2d = (clamped_starts[:, None].long() + self.width_arange[None, :]).clamp(0, p_cap - 1)
        valid_2d = active[:, None] & (self.width_arange[None, :] < clamped_lens[:, None].long())
        self.sample_indices.copy_(torch.where(valid_2d, slot_2d, -1).view(-1))

        flat_slots = slot_2d.view(-1)
        flat_valid = valid_2d.view(-1)
        flat_ids = self.candidates.view(-1)
        flat_pos = (before[:, None] + self.width_arange[None, :]).view(-1)
        flat_req = self.row_arange[:, None].expand(b, w).reshape(-1)
        flat_off = self.width_arange[None, :].expand(b, w).reshape(-1)
        flat_sr = safe_sr[:, None].expand(b, w).reshape(-1)

        self._p_ext_ids.zero_()
        self._p_ext_pos.fill_(-1)
        self._p_ext_req.fill_(-1)
        self._p_ext_off.fill_(-1)
        self._p_ext_sr.fill_(-1)
        self._p_ext_val.zero_()
        dst_idx = torch.where(flat_valid, flat_slots, p_cap)
        self._p_ext_ids.scatter_(0, dst_idx, flat_ids)
        self._p_ext_pos.scatter_(0, dst_idx, flat_pos)
        self._p_ext_req.scatter_(0, dst_idx, flat_req)
        self._p_ext_off.scatter_(0, dst_idx, flat_off)
        self._p_ext_sr.scatter_(0, dst_idx, flat_sr)
        self._p_ext_val.scatter_(0, dst_idx, flat_valid)
        self.packed_ids.copy_(self._p_ext_ids[:p_cap])
        self.packed_positions.copy_(self._p_ext_pos[:p_cap])
        self.packed_req_ids.copy_(self._p_ext_req[:p_cap])
        self.packed_offsets.copy_(self._p_ext_off[:p_cap])
        self.packed_state_rows.copy_(self._p_ext_sr[:p_cap])
        self.packed_valid.copy_(self._p_ext_val[:p_cap])

        meta = self.verify_metadata
        meta.live_counts[0].copy_(clamped_ends[-1])
        meta.query_start_loc[0].zero_()
        meta.query_start_loc[1:].copy_(clamped_ends)
        meta.token_ids.copy_(self.packed_ids)
        meta.positions.copy_(self.packed_positions)
        safe_req_tok = self.packed_req_ids.clamp(0, b - 1)
        meta.requests.copy_(safe_req_tok)
        meta.starts.copy_(before.to(torch.int32))
        meta.lengths.copy_(clamped_lens.to(torch.int32))
        meta.state_rows.copy_(torch.where(active, safe_sr, -1))
        meta.page_table.copy_(ctx.inputs.page_tables[safe])
        meta.token_page_table.copy_(ctx.inputs.page_tables[safe[safe_req_tok]])
        meta.sample_indices.copy_(self.pack_arange)

        gd = getattr(self.target_dist, "grammar_delivery", None)
        if gd is not None:
            publish_grammar_proposals(
                ctx.inputs.row_slot_ids[:b],
                ctx.inputs.row_generations[:b],
                self.row_offsets,
                clamped_lens,
                ctx.inputs.live_rows,
                meta.live_counts,
                self.draft_prefix_ids,
                ctx.requests.generation,
                ctx.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                ctx.sequence,
            )

        # 3. Target verify forward (records SWA K/V + captures 5 target hidden taps into aux_buf)
        aux_view = self.context_absorber.aux_buf[:p_cap]
        verify_hidden, verify_logits = self.target_decoder.verify_forward(
            meta,
            token_req_ids=self.packed_req_ids,
            token_offsets=self.packed_offsets,
            auxiliary_out=aux_view,
        )

        # 4. Target distributions -> Sparse exact chain verification -> Speculative state commit
        self.target_dist()
        acceptance = self.verify_op.run(
            draft_support_ids=None if block_state is None else block_state["support_ids"],
            draft_support_probs=None if block_state is None else block_state["support_probabilities"],
            draft_tokens=None if block_state is None else block_state["sampled"],
            draft_valid=None if block_state is None else block_state["valid"],
            target_probs=self.target_dist.probabilities,
            target_valid=self.target_dist.valid,
            slots=ctx.inputs.row_slot_ids[:b],
            generations=ctx.inputs.row_generations[:b],
            live_rows=ctx.inputs.live_rows,
            token_limits=clamped_lens,
        )
        committed = self.commit_op(verify_logits, sample_indices=self.sample_indices)
        emitted = torch.where(active & acceptance.valid, committed.emitted_count, 0).to(torch.int64)

        # 5. Persist committed last_hidden + consumed_tokens into continuation pool
        packed_commit_idx = (clamped_starts.long() + (emitted - 1).clamp_min(0)).clamp(0, p_cap - 1)
        last_hidden = verify_hidden.index_select(0, packed_commit_idx)
        emitted_mask = emitted > 0
        emitted_sr = torch.where(emitted_mask, safe_sr, 0)
        save_hidden(last_hidden, ctx.pool.last_hidden, emitted_sr, emitted_mask.to(torch.int32))
        scatter_rows(
            ctx.requests.consumed_tokens[safe].unsqueeze(-1),
            emitted_sr,
            ctx.pool.reserved_region("consumed_tokens"),
            emitted_mask,
            memory_capacity=ctx.pool.memory_capacity,
        )

        # 6. Commit ONLY accepted tokens to target's 39 circular SWA rings + draft's 5 circular rings
        self.target_decoder.commit_verify_swa(
            state_rows=torch.where(emitted_mask, safe_sr, -1),
            base_positions=before,
            accepted_counts=emitted,
            token_req_ids=self.packed_req_ids,
            token_offsets=self.packed_offsets,
        )
        accepted_tok_mask = (
            self.packed_valid
            & (self.packed_req_ids >= 0)
            & (self.packed_offsets >= 0)
            & (self.packed_offsets < emitted[safe_req_tok])
        )
        self.context_absorber.absorb(
            aux_view,
            self.packed_positions,
            self.packed_state_rows,
            accepted_tok_mask,
        )


__all__ = [
    "DFlashRoundContext",
    "PreparedContext",
    "PreparedDFlashRound",
    "PreparedDraft",
]
