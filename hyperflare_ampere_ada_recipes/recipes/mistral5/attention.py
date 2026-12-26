# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 Sparse MQA, FP8 block-128 KV cache, and DSA lightning indexer for Mistral 5 on SM8x."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import (
    CompileJob,
    MemoryRequirements,
    PreparationSession,
    PreparedCall,
    compile_only_launches,
    custom_plan,
    make_fixed_contract,
    program_cache,
)

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare

from hyperflare_ampere_ada_recipes.components.dsa_indexer_sm8x import (
    PreparedSparseIndexer,
    norm_and_write_dsa_index_keys_kernel,
    quantize_dsa_queries_and_weights_kernel,
)
from hyperflare_ampere_ada_recipes.components.fp8_sw import uses_software_fp8
from hyperflare_ampere_ada_recipes.components.selected_attention_sm8x import (
    PreparedSelectedAttention,
    metadata_tensor,
    tensor_facts,
    write_fp8_block128_kv,
)

from .config import DSAConfig, Mistral5Config
from .mlp import prepare_projection
from .pool import PAGE_TOKENS, SparseMQACacheView
from .weights import DSAIndexerWeights, SparseMQAWeights

_DSA_AMAX_FLOOR = 1e-10


@dataclass(frozen=True)
class _IndexerCaps:
    """Minimal capabilities carrier accepted by ``PreparedSparseIndexer``."""

    page_size: int = PAGE_TOKENS
    output_index_space: str = "logical"
    supertile_k: int = 0


@dataclass(frozen=True)
class _FP8KVWriteQuery:
    """Normalized operand facts retaining the SM8x FP8 block-128 KV writer across freeze."""

    operands: tuple


_FP8_KV_WRITE_CONTRACT = make_fixed_contract(
    component_id="mistral5.sm8x_fp8_block128_kv_write",
    query_type=_FP8KVWriteQuery,
    backend="triton",
)


class _FP8KVWriteState:
    def __init__(self, programs) -> None:
        self.__b12x_programs__ = tuple(sorted(programs, key=lambda p: (p.dialect, p.key)))


def _unit_leading_facts(tensor: torch.Tensor):
    shape, stride, dtype = tensor_facts(tensor)
    return (1, *shape[1:]), stride, dtype


@program_cache(scope="preparation")
def compile_fp8_block128_kv_write(operands: tuple, ordinal: int) -> _FP8KVWriteState:
    """Compile the SM8x FP8 block-128 KV writer from metadata tensors."""
    tensors = tuple(metadata_tensor(facts) for facts in operands)
    with torch.cuda.device(ordinal), compile_only_launches() as programs:
        write_fp8_block128_kv(*tensors)
    return _FP8KVWriteState(programs)


def _fp8_kv_write_plan(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    cache: SparseMQACacheView,
    slots: torch.Tensor,
    *,
    device: torch.device,
):
    """Build the session-managed plan retaining the SM8x FP8 block-128 KV writer."""
    assert cache.key_scales is not None and cache.value_scales is not None
    fp8_query = _FP8KVWriteQuery(
        operands=tuple(
            _unit_leading_facts(t)
            for t in (
                k_view,
                v_view,
                cache.key_cache,
                cache.value_cache,
                cache.key_scales,
                cache.value_scales,
                slots,
            )
        )
    )

    def _materialize_fp8_kv(_sel, dev) -> _FP8KVWriteState:
        state = compile_fp8_block128_kv_write(fp8_query.operands, dev.ordinal)
        inactive_slots = torch.full((1,), -1, dtype=slots.dtype, device=device)
        write_fp8_block128_kv(
            k_view[:1],
            v_view[:1],
            cache.key_cache,
            cache.value_cache,
            cache.key_scales,
            cache.value_scales,
            inactive_slots,
        )
        return state

    return custom_plan(
        contract=_FP8_KV_WRITE_CONTRACT,
        query=fp8_query,
        compile_jobs=lambda _config, dev: (
            CompileJob.create(
                "hyperflare_ampere_ada_recipes.recipes.mistral5.attention:compile_fp8_block128_kv_write",
                fp8_query.operands,
                dev.ordinal,
            ),
        ),
        memory_requirements=lambda _t, _d: MemoryRequirements(),
        materialize=_materialize_fp8_kv,
        device=device,
    )


@triton.jit
def _layer_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    x_row_stride: tl.constexpr,
    out_row_stride: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / DIM
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / DIM
    inv_std = tl.rsqrt(var + EPS)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (centered * inv_std * w + b).to(tl.bfloat16)
    tl.store(out_ptr + row * out_row_stride + cols, y, mask=mask)


@triton.jit(do_not_specialize=["total_slots"])
def _write_bf16_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    total_slots,
    key_tok_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    value_tok_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    kc_page_stride: tl.constexpr,
    kc_tok_stride: tl.constexpr,
    kc_head_stride: tl.constexpr,
    vc_page_stride: tl.constexpr,
    vc_tok_stride: tl.constexpr,
    vc_head_stride: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0 or slot >= total_slots.to(tl.int64):
        return
    page = slot // PAGE_SIZE
    off = slot - page * PAGE_SIZE
    cols = tl.arange(0, HEAD_DIM)
    k_val = tl.load(key_ptr + row * key_tok_stride + kv_head * key_head_stride + cols)
    v_val = tl.load(value_ptr + row * value_tok_stride + kv_head * value_head_stride + cols)
    tl.store(
        key_cache_ptr + page * kc_page_stride + off * kc_tok_stride + kv_head * kc_head_stride + cols,
        k_val,
    )
    tl.store(
        value_cache_ptr + page * vc_page_stride + off * vc_tok_stride + kv_head * vc_head_stride + cols,
        v_val,
    )


@dataclass(frozen=True)
class SparseMQAMetadata:
    """Fixed-address paged metadata for Sparse MQA KV updates, DSA indexing, and attention."""

    page_table: torch.Tensor
    token_page_table: torch.Tensor
    request_ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    cache_lengths: torch.Tensor
    active_width: torch.Tensor | None = None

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
        use_active_width: bool = False,
    ) -> SparseMQAMetadata:
        if any(type(v) is not int or v <= 0 for v in (tokens, max_seqs, max_pages_per_seq)):
            raise ValueError("SparseMQAMetadata capacities must be positive integers")
        page_table = torch.zeros((max_seqs, max_pages_per_seq), dtype=torch.int32, device=device)
        if shared_page_table:
            if max_seqs != 1:
                raise ValueError("shared_page_table=True requires max_seqs=1")
            if token_page_table is not None:
                raise ValueError("shared_page_table=True cannot be combined with explicit token_page_table")
            resolved_token_page_table = page_table[:1].expand(tokens, max_pages_per_seq)
        elif token_page_table is not None:
            if (
                tuple(token_page_table.shape) != (tokens, max_pages_per_seq)
                or token_page_table.dtype != torch.int32
                or token_page_table.device != page_table.device
                or not token_page_table.is_contiguous()
            ):
                raise ValueError(
                    "token_page_table must be a contiguous int32 tensor of shape "
                    f"{(tokens, max_pages_per_seq)} on {page_table.device}"
                )
            resolved_token_page_table = token_page_table
        else:
            resolved_token_page_table = torch.zeros((tokens, max_pages_per_seq), dtype=torch.int32, device=device)
        return cls(
            page_table=page_table,
            token_page_table=resolved_token_page_table,
            request_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            positions=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            cache_lengths=torch.zeros((tokens,), dtype=torch.int32, device=device),
            active_width=(
                torch.zeros((1,), dtype=torch.int32, device=device) if use_active_width else None
            ),
        )

    @property
    def shared_page_table(self) -> bool:
        return self.token_page_table.stride(0) == 0

    def clear(self) -> None:
        self.page_table.zero_()
        if not self.shared_page_table:
            self.token_page_table.zero_()
        self.request_ids.zero_()
        self.positions.fill_(-1)
        self.slots.fill_(-1)
        self.cache_lengths.zero_()
        if self.active_width is not None:
            self.active_width.zero_()


@dataclass(frozen=True)
class DSAIndexerScratch:
    """Caller-owned scratch buffers for one ``PreparedDSAIndexer`` invocation."""

    q_normed: torch.Tensor
    q_raw: torch.Tensor
    kw_raw: torch.Tensor
    q_fp8: torch.Tensor
    query_weights: torch.Tensor
    selected_positions: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        dsa: DSAConfig,
        device: torch.device | str,
        *,
        buffers=None,
    ) -> DSAIndexerScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DSAIndexerScratch tokens must be a positive integer")

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        return cls(
            q_normed=make((tokens, hidden), torch.bfloat16),
            q_raw=make((tokens, dsa.n_heads * dsa.head_dim), torch.bfloat16),
            kw_raw=make((tokens, dsa.head_dim + dsa.n_heads), torch.bfloat16),
            q_fp8=make((tokens, dsa.n_heads, dsa.head_dim), torch.float8_e4m3fn),
            query_weights=make((tokens, dsa.n_heads), torch.float32),
            selected_positions=make((tokens, dsa.topk), torch.int32),
        )

    def rows(self, tokens: int) -> DSAIndexerScratch:
        if type(tokens) is not int or not 0 < tokens <= self.q_normed.shape[0]:
            raise ValueError("DSAIndexerScratch rows exceed allocated capacity")
        return DSAIndexerScratch(
            q_normed=self.q_normed[:tokens],
            q_raw=self.q_raw[:tokens],
            kw_raw=self.kw_raw[:tokens],
            q_fp8=self.q_fp8[:tokens],
            query_weights=self.query_weights[:tokens],
            selected_positions=self.selected_positions[:tokens],
        )


class PreparedDSAIndexer:
    """Prepared TP=1 Mistral 5 NoPE FP8 DSA lightning indexer on SM80/SM86/SM89."""

    def __init__(
        self,
        weights: DSAIndexerWeights,
        dsa: DSAConfig,
        source: torch.Tensor,
        scratch: DSAIndexerScratch,
        index_k_cache: torch.Tensor,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        supertile_k: int = 0,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedDSAIndexer mode must be 'prefill' or 'decode', got {mode!r}")
        if not dsa.fp8_indexer:
            raise ValueError("PreparedDSAIndexer requires dsa.fp8_indexer=True")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedDSAIndexer source must be contiguous BF16 [tokens, dim]")
        if index_k_cache.ndim != 2 or index_k_cache.dtype != torch.uint8:
            raise ValueError("index_k_cache must be uint8 [pages, page_tokens * (head_dim + 4)]")

        self.name = name
        self.weights = weights
        self.dsa = dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.n_heads = dsa.n_heads
        self.head_dim = dsa.head_dim
        self.weights_scale = float(dsa.weights_scale)
        self.norm_eps = float(dsa.norm_eps)
        self.index_k_cache = index_k_cache
        self.metadata = metadata
        self.scratch: DSAIndexerScratch | None = scratch

        for tensor in (
            weights.q_input_norm_weight,
            weights.q_input_norm_bias,
            weights.k_norm_weight,
            weights.k_norm_bias,
        ):
            record_numeric_tensor(tensor)

        self.proj_q = prepare_projection(
            scratch.q_normed,
            weights.wq_b,
            scratch.q_raw,
            session=session,
            name=f"{name}.wq_b",
            workspace=workspace,
        )
        self.proj_kw = prepare_projection(
            source,
            weights.wk_weights_proj,
            scratch.kw_raw,
            session=session,
            name=f"{name}.wk_weights_proj",
        )

        self._ln_block = triton.next_power_of_2(self.hidden)
        self._ln_grid = (self.tokens, 1, 1)
        self._ln_options = dict(
            x_row_stride=int(source.stride(0)),
            out_row_stride=int(scratch.q_normed.stride(0)),
            DIM=self.hidden,
            EPS=self.norm_eps,
            BLOCK=self._ln_block,
            num_warps=4 if self._ln_block <= 4096 else 8,
        )
        self._ln_compiled = prepare_triton(
            _layer_norm_kernel,
            (
                source,
                weights.q_input_norm_weight,
                weights.q_input_norm_bias,
                scratch.q_normed,
            ),
            self._ln_grid,
            **self._ln_options,
        ).compiled

        software_fp8 = uses_software_fp8(self.device)
        self._qw_grid = (self.tokens, self.n_heads, 1)
        self._qw_options = dict(
            q_row_stride=int(scratch.q_raw.stride(0)),
            raw_w_row_stride=int(scratch.kw_raw.stride(0)),
            WEIGHTS_SCALE=self.weights_scale,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEADS=self.n_heads,
            HEAD_DIM=self.head_dim,
            SOFTWARE_FP8=software_fp8,
            num_warps=2,
        )
        self._qw_compiled = prepare_triton(
            quantize_dsa_queries_and_weights_kernel,
            (
                scratch.q_raw,
                scratch.kw_raw[:, self.head_dim :],
                scratch.q_fp8.view(torch.uint8),
                scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        ).compiled

        self._kw_grid = (self.tokens, 1, 1)
        self._kw_options = dict(
            k_row_stride=int(scratch.kw_raw.stride(0)),
            cache_page_stride=int(index_k_cache.stride(0)),
            EPS=self.norm_eps,
            AMAX_FLOOR=_DSA_AMAX_FLOOR,
            HEAD_DIM=self.head_dim,
            PAGE_TOKENS=PAGE_TOKENS,
            APPLY_NORM=True,
            SOFTWARE_FP8=software_fp8,
            num_warps=2,
        )
        self._kw_compiled = prepare_triton(
            norm_and_write_dsa_index_keys_kernel,
            (
                scratch.kw_raw,
                weights.k_norm_weight,
                weights.k_norm_bias,
                metadata.slots,
                index_k_cache,
                int(index_k_cache.shape[0] * PAGE_TOKENS),
            ),
            self._kw_grid,
            **self._kw_options,
        ).compiled

        max_kv_tokens = int(metadata.token_page_table.shape[1]) * PAGE_TOKENS
        effective_supertile_k = (
            min(int(supertile_k), max_kv_tokens)
            if (mode == "prefill" and metadata.shared_page_table and int(supertile_k) > 0)
            else 0
        )
        caps = _IndexerCaps(
            page_size=PAGE_TOKENS,
            output_index_space="logical",
            supertile_k=effective_supertile_k,
        )
        self.selection = PreparedSparseIndexer(
            scratch.q_fp8,
            scratch.query_weights,
            index_k_cache,
            metadata.token_page_table,
            metadata.cache_lengths,
            metadata.active_width,
            scratch.selected_positions,
            caps=caps,
            session=session,
            name=f"{name}.select",
            workspace=workspace,
        )
        self._functional_mode = False

    def functional(self, *, session: PreparationSession) -> PreparedDSAIndexer:
        if not self._functional_mode:
            self._functional_mode = True
            self.proj_q.functional(session=session)
            self.proj_kw.functional(session=session)
            self.selection.functional(session=session)
            self.scratch = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        metadata: SparseMQAMetadata | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        total_slots = int(self.index_k_cache.shape[0] * PAGE_TOKENS)
        if self._functional_mode:
            q_normed = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=source.device)
            launch_triton(
                _layer_norm_kernel,
                self._ln_compiled,
                (source, self.weights.q_input_norm_weight, self.weights.q_input_norm_bias, q_normed),
                self._ln_grid,
                **self._ln_options,
            )
            q_raw = self.proj_q(q_normed)
            kw_raw = self.proj_kw(source)
            launch_triton(
                norm_and_write_dsa_index_keys_kernel,
                self._kw_compiled,
                (
                    kw_raw,
                    self.weights.k_norm_weight,
                    self.weights.k_norm_bias,
                    meta.slots,
                    self.index_k_cache,
                    total_slots,
                ),
                self._kw_grid,
                **self._kw_options,
            )
            q_fp8 = torch.empty(
                (self.tokens, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device=source.device
            )
            query_weights = torch.empty((self.tokens, self.n_heads), dtype=torch.float32, device=source.device)
            launch_triton(
                quantize_dsa_queries_and_weights_kernel,
                self._qw_compiled,
                (q_raw, kw_raw[:, self.head_dim :], q_fp8.view(torch.uint8), query_weights),
                self._qw_grid,
                **self._qw_options,
            )
            return self.selection(
                q_fp8,
                query_weights,
                meta.token_page_table,
                meta.cache_lengths,
                meta.active_width,
            )

        assert self.scratch is not None
        launch_triton(
            _layer_norm_kernel,
            self._ln_compiled,
            (
                source,
                self.weights.q_input_norm_weight,
                self.weights.q_input_norm_bias,
                self.scratch.q_normed,
            ),
            self._ln_grid,
            **self._ln_options,
        )
        self.proj_q(self.scratch.q_normed)
        self.proj_kw(source)
        launch_triton(
            norm_and_write_dsa_index_keys_kernel,
            self._kw_compiled,
            (
                self.scratch.kw_raw,
                self.weights.k_norm_weight,
                self.weights.k_norm_bias,
                meta.slots,
                self.index_k_cache,
                total_slots,
            ),
            self._kw_grid,
            **self._kw_options,
        )
        launch_triton(
            quantize_dsa_queries_and_weights_kernel,
            self._qw_compiled,
            (
                self.scratch.q_raw,
                self.scratch.kw_raw[:, self.head_dim :],
                self.scratch.q_fp8.view(torch.uint8),
                self.scratch.query_weights,
            ),
            self._qw_grid,
            **self._qw_options,
        )
        self.selection()
        return self.scratch.selected_positions


@dataclass(frozen=True)
class SparseMQAScratch:
    """Caller-owned TP=1 graph scratch reusable across serialized Sparse MQA layers."""

    qkv: torch.Tensor
    query: torch.Tensor
    attn_out: torch.Tensor
    output: torch.Tensor
    indexer: DSAIndexerScratch | None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        dsa: DSAConfig | None = None,
        has_indexer: bool = True,
        buffers=None,
        output: torch.Tensor | None = None,
    ) -> SparseMQAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("SparseMQAScratch token capacity must be a positive integer")
        dsa_cfg = config.dsa if dsa is None else dsa
        q_size = config.n_heads * config.head_dim
        kv_size = config.n_kv_heads * config.head_dim

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        local_out = make((tokens, config.dim), torch.bfloat16) if output is None else output
        idx_scratch = (
            DSAIndexerScratch.allocate(tokens, config.dim, dsa_cfg, device, buffers=buffers)
            if has_indexer
            else None
        )
        return cls(
            qkv=make((tokens, q_size + 2 * kv_size), torch.bfloat16),
            query=make((tokens, config.n_heads, config.head_dim), torch.bfloat16),
            attn_out=make((tokens, config.n_heads, config.head_dim), torch.bfloat16),
            output=local_out,
            indexer=idx_scratch,
        )

    def rows(self, tokens: int) -> SparseMQAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.qkv.shape[0]:
            raise ValueError("SparseMQAScratch rows exceed allocated capacity")
        return SparseMQAScratch(
            qkv=self.qkv[:tokens],
            query=self.query[:tokens],
            attn_out=self.attn_out[:tokens],
            output=self.output[:tokens],
            indexer=None if self.indexer is None else self.indexer.rows(tokens),
        )


class PreparedSparseMQA:
    """Prepared TP=1 Mistral 5 Sparse MQA mixer with FP8 block-128 or BF16 KV cache and SM8x DSA indexer."""

    def __init__(
        self,
        weights: SparseMQAWeights,
        config: Mistral5Config,
        source: torch.Tensor,
        scratch: SparseMQAScratch,
        cache: SparseMQACacheView,
        metadata: SparseMQAMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        dsa: DSAConfig | None = None,
        activation_mode: str = "auto",
        selected_positions: torch.Tensor | None = None,
        indexer_supertile_k: int = 0,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedSparseMQA mode must be 'prefill' or 'decode', got {mode!r}")
        if source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
            raise ValueError("PreparedSparseMQA source must be contiguous BF16 [tokens, dim]")

        self.name = name
        self.weights = weights
        self.config = config
        self.dsa = config.dsa if dsa is None else dsa
        self.mode = mode
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.local_q_heads = weights.local_q_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_size = weights.q_size
        self.kv_size = weights.kv_size
        self.cache = cache
        self.metadata = metadata
        self.scratch: SparseMQAScratch | None = scratch
        self.last_selected_positions: torch.Tensor | None = None

        self.proj_qkv = prepare_projection(
            source,
            weights.qkv_proj,
            scratch.qkv,
            session=session,
            name=f"{name}.qkv_proj",
            workspace=workspace,
            activation_mode=activation_mode,
        )

        if weights.indexer is not None:
            if cache.index_k_cache is None or scratch.indexer is None:
                raise ValueError(f"{name}: DSA indexer requires index_k_cache and DSAIndexerScratch")
            self.indexer: PreparedDSAIndexer | None = PreparedDSAIndexer(
                weights.indexer,
                self.dsa,
                source,
                scratch.indexer,
                cache.index_k_cache,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                supertile_k=indexer_supertile_k,
            )
            decl_selected = scratch.indexer.selected_positions
        else:
            self.indexer = None
            if selected_positions is None:
                raise ValueError(f"{name}: Sparse MQA without indexer requires selected_positions declaration")
            decl_selected = selected_positions
        self._bound_selected: torch.Tensor | None = decl_selected

        self._bf16_kv_compiled = None
        k_view = scratch.qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = scratch.qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if cache.fp8_kv_cache:
            fp8_kv_plan = _fp8_kv_write_plan(k_view, v_view, cache, metadata.slots, device=self.device)
            declare(
                session,
                (
                    fp8_kv_plan.request(
                        name=f"{name}.fp8_kv_write",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None, output=cache.key_cache),
                    ),
                ),
            )
        else:
            self._bf16_kv_grid = (self.tokens, self.n_kv_heads, 1)
            self._bf16_kv_options = dict(
                key_tok_stride=int(k_view.stride(0)),
                key_head_stride=int(k_view.stride(1)),
                value_tok_stride=int(v_view.stride(0)),
                value_head_stride=int(v_view.stride(1)),
                kc_page_stride=int(cache.key_cache.stride(0)),
                kc_tok_stride=int(cache.key_cache.stride(1)),
                kc_head_stride=int(cache.key_cache.stride(2)),
                vc_page_stride=int(cache.value_cache.stride(0)),
                vc_tok_stride=int(cache.value_cache.stride(1)),
                vc_head_stride=int(cache.value_cache.stride(2)),
                PAGE_SIZE=PAGE_TOKENS,
                HEAD_DIM=self.head_dim,
                num_warps=4,
            )
            self._bf16_kv_compiled = prepare_triton(
                _write_bf16_kv_kernel,
                (
                    k_view,
                    v_view,
                    cache.key_cache,
                    cache.value_cache,
                    metadata.slots,
                    int(cache.key_cache.shape[0] * PAGE_TOKENS),
                ),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            ).compiled

        self.attention = PreparedSelectedAttention(
            scratch.query,
            cache.key_cache,
            cache.value_cache,
            metadata.page_table,
            metadata.request_ids,
            metadata.positions,
            decl_selected,
            scratch.attn_out,
            key_scales=cache.key_scales,
            value_scales=cache.value_scales,
            session=session,
            workspace=workspace,
            name=f"{name}.selected_gqa",
        )

        attn_flat = scratch.attn_out.view(self.tokens, self.q_size)
        self.proj_out = prepare_projection(
            attn_flat,
            weights.wo,
            scratch.output,
            session=session,
            name=f"{name}.wo",
            workspace=workspace,
            activation_mode=activation_mode,
        )
        self._functional_mode = False

    def functional(self, *, session: PreparationSession) -> PreparedSparseMQA:
        if not self._functional_mode:
            self._functional_mode = True
            self.proj_qkv.functional(session=session)
            if self.indexer is not None:
                self.indexer.functional(session=session)
            self.attention.functional(session=session)
            self.proj_out.functional(session=session)
            self.scratch = None
            self._bound_selected = None
        return self

    def _write_kv(self, qkv: torch.Tensor, slots: torch.Tensor) -> None:
        k_view = qkv[:, self.q_size : self.q_size + self.kv_size].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        v_view = qkv[:, self.q_size + self.kv_size :].view(
            self.tokens, self.n_kv_heads, self.head_dim
        )
        if self.cache.fp8_kv_cache:
            assert self.cache.key_scales is not None and self.cache.value_scales is not None
            write_fp8_block128_kv(
                k_view,
                v_view,
                self.cache.key_cache,
                self.cache.value_cache,
                self.cache.key_scales,
                self.cache.value_scales,
                slots,
            )
        else:
            total_slots = int(self.cache.key_cache.shape[0] * PAGE_TOKENS)
            launch_triton(
                _write_bf16_kv_kernel,
                self._bf16_kv_compiled,
                (k_view, v_view, self.cache.key_cache, self.cache.value_cache, slots, total_slots),
                self._bf16_kv_grid,
                **self._bf16_kv_options,
            )

    def __call__(
        self,
        source: torch.Tensor,
        *,
        metadata: SparseMQAMetadata | None = None,
        selected_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        qkv = self.proj_qkv(source)

        if self._functional_mode:
            self._write_kv(qkv, meta.slots)
            if selected_positions is None:
                if self.indexer is None:
                    raise ValueError("Sparse MQA layer without indexer requires selected_positions")
                selected = self.indexer(source, metadata=meta)
            else:
                selected = selected_positions
            self.last_selected_positions = selected
            query = qkv[:, : self.q_size].contiguous().view(self.tokens, self.local_q_heads, self.head_dim)
            attn_out = self.attention(query, meta.page_table, meta.request_ids, meta.positions, selected)
            return self.proj_out(attn_out.view(self.tokens, self.q_size))

        assert self.scratch is not None
        self._write_kv(qkv, meta.slots)
        if selected_positions is None:
            if self.indexer is None:
                raise ValueError("Sparse MQA layer without indexer requires selected_positions")
            selected = self.indexer(source, metadata=meta)
        else:
            if (
                self._bound_selected is not None
                and selected_positions.data_ptr() != self._bound_selected.data_ptr()
            ):
                raise ValueError(
                    f"{self.name}: non-functional PreparedSparseMQA requires selected_positions "
                    "to alias the bound selected_positions buffer"
                )
            selected = selected_positions
        self.last_selected_positions = selected
        self.scratch.query.copy_(qkv[:, : self.q_size].view(self.tokens, self.local_q_heads, self.head_dim))
        self.attention()
        return self.proj_out(self.scratch.attn_out.view(self.tokens, self.q_size))


__all__ = [
    "DSAIndexerScratch",
    "PreparedDSAIndexer",
    "PreparedSparseMQA",
    "SparseMQAMetadata",
    "SparseMQAScratch",
    "compile_fp8_block128_kv_write",
]
