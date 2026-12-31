# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Muse Glimmer 1.5 30B language-model graphs on Ampere (SM80/SM86) and Ada (SM89)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.errors import UsageError
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.compile_pool import worker_device_bytes_override
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.graphs import capture_capabilities
from ignition.preparation.host_memory import release_unused, tuning_growth_bytes_override
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import GraphBufferPool
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_ampere_ada_recipes.components.capabilities import require_ampere_or_ada
from hyperflare_ampere_ada_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
)
from hyperflare_ampere_ada_recipes.components.exl3 import (
    exl3_disposable_tensors,
    release_exl3_session_state,
)
from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
    FlashInferFA2PagedAttention,
    FlashInferFA2Workspace,
)
from hyperflare_ampere_ada_recipes.components.paged_runtime import (
    BatchInputs,
    Metadata,
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    SingleGpuSession,
)
from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
from hyperflare_ampere_ada_recipes.components.speculation import SpeculativeRngState
from .config import ModelConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch, SoftcappedHeadProjection
from .dflash import DFlashRoundContext, PreparedContext, PreparedDFlashRound
from .draft_config import DraftConfig
from .draft_weights import DraftWeights
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes, resolve_kv_dtype
from .recipe import MuseGlimmerParameters, RECIPE, _LOW_VRAM_HEADROOM_MAX_BYTES
from .weights import ModelWeights, transient_storage_context

_DEFAULT_HUMMING_LOCK_ELEMENTS = 131_072
_DFLASH_DRAFT_REGIONS = tuple(f"draft{layer}.{kind}" for layer in range(5) for kind in ("key", "value"))


def _is_low_vram_discrete_gpu(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(device)
    return not bool(props.is_integrated) and int(props.total_memory) <= _LOW_VRAM_HEADROOM_MAX_BYTES


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation configuration for local one- or two-GPU Ampere/Ada Muse Glimmer graphs."""

    parameters: MuseGlimmerParameters = RECIPE.parameters
    devices: tuple[int, ...] = (0,)
    draft_snapshot: Path | None = None
    hosts: tuple[str, ...] | None = None

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def dflash(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.dflash:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def completion_token_capacity(self) -> int:
        if not self.dflash:
            return 1
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MuseGlimmerParameters):
            raise TypeError("Muse-Glimmer PreparationConfig requires MuseGlimmerParameters")
        resolve_kv_dtype(self.kv_cache_dtype)
        if self.hosts is not None:
            raise UsageError("two-host TP2 is not supported by this recipe")
        if len(self.devices) not in (1, 2) or any(
            type(device) is not int or device < 0 for device in self.devices
        ):
            raise ValueError("Muse-Glimmer Ampere/Ada preparation requires one GPU or two TP2 devices")
        if len(self.devices) == 2 and len(set(self.devices)) != 2:
            raise ValueError("Muse-Glimmer local TP2 preparation requires two distinct devices")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError("Muse-Glimmer context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Muse-Glimmer prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.dflash:
            if self.draft_snapshot is None:
                raise ValueError("Muse-Glimmer DFlash2 speculation requires draft_snapshot")
            if max(self.speculative_widths, default=1) > 16:
                raise ValueError("Muse-Glimmer DFlash2 supports at most 15 draft tokens (width <= 16)")
            if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int
                or self.speculative_fixed_width not in self.speculative_widths
            ):
                raise ValueError("fixed speculative width must belong to configured speculative widths")
            if self.mtp_only and (max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
                raise ValueError("--mtp-only requires enabled DFlash2 speculation with positive draft depth")


@dataclass(frozen=True)
class SpeculativeCollectiveCapacities:
    """Row capacities shared by the existing TP2 collective channels."""

    all_reduce_tokens: int
    hidden_gather_rows: int
    vocabulary_gather_rows: int
    draft_rows_max: int


def _speculative_collective_capacities(
    *,
    prefill_chunk_size: int,
    slots: int,
    round_shapes,
    block_size: int | None,
    world_size: int,
    tokens: int | None = None,
) -> SpeculativeCollectiveCapacities:
    """Derive four reusable TP2 channel capacities from round shapes.

    The optional ``tokens`` override must equal
    ``max(prefill_chunk_size, slots)``; production uses that same base capacity.
    """
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError("prefill chunk capacity must be a positive integer")
    if type(slots) is not int or slots < 0:
        raise ValueError("request slots must be a nonnegative integer")
    if type(world_size) is not int or world_size not in (1, 2):
        raise ValueError("collective capacities support world size 1 or 2")
    base_tokens = max(prefill_chunk_size, slots)
    if tokens is not None and tokens != base_tokens:
        raise ValueError("tokens override must equal max(prefill_chunk_size, slots)")
    if type(base_tokens) is not int or base_tokens <= 0:
        raise ValueError("collective capacities must be positive")
    if world_size == 1:
        return SpeculativeCollectiveCapacities(base_tokens, base_tokens, base_tokens, 0)

    shapes = tuple(round_shapes)
    if shapes and (type(block_size) is not int or block_size <= 0):
        raise ValueError("speculative shapes require a positive draft block size")
    packed_max = 0
    draft_rows_max = 0
    block_rows_max = 0
    for shape in shapes:
        if len(shape) != 3:
            raise ValueError("speculative round shapes must be (batch, width, packed_tokens)")
        batch, width, packed = shape
        if any(type(value) is not int for value in shape):
            raise ValueError("speculative round shape values must be integers")
        if batch < 1 or width < 1 or packed < 0:
            raise ValueError("speculative rounds require positive batch/width and nonnegative packed tokens")
        packed_max = max(packed_max, packed)
        draft_rows_max = max(draft_rows_max, batch * (width - 1))
        block_rows_max = max(block_rows_max, batch * block_size)
    context_rows_max = max(max(prefill_capacities(prefill_chunk_size)), packed_max)
    return SpeculativeCollectiveCapacities(
        all_reduce_tokens=max(base_tokens, packed_max, block_rows_max),
        hidden_gather_rows=max(base_tokens, packed_max, block_rows_max, context_rows_max),
        vocabulary_gather_rows=max(base_tokens, packed_max, draft_rows_max),
        draft_rows_max=draft_rows_max,
    )


def _create_tp2_collectives(
    group,
    device,
    *,
    tokens: int,
    slots: int,
    hidden_size: int,
    local_vocab: int,
    world_size: int,
    ipc=None,
    round_shapes=(),
    block_size: int | None = None,
    prefill_chunk_size: int | None = None,
):
    """Create TP2 runtimes with capacities for prefill, decode, and speculative rows."""
    if prefill_chunk_size is None:
        prefill_chunk_size = tokens
    capacities = _speculative_collective_capacities(
        prefill_chunk_size=prefill_chunk_size,
        slots=slots,
        round_shapes=round_shapes,
        block_size=block_size,
        world_size=world_size,
        tokens=tokens,
    )
    collective = create_all_reduce_runtime(
        group,
        device,
        max_tokens=capacities.all_reduce_tokens,
        hidden_size=hidden_size,
        ipc=ipc,
    )
    prefill_collective = create_dma_all_reduce_runtime(
        group,
        device,
        max_tokens=tokens,
        hidden_size=hidden_size,
        ipc=ipc,
    )
    vocabulary_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=capacities.vocabulary_gather_rows,
        columns=local_vocab * world_size,
        ipc=ipc,
    )
    embedding_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=capacities.hidden_gather_rows,
        columns=hidden_size,
        ipc=ipc,
    )
    return collective, prefill_collective, vocabulary_collective, embedding_collective


def _draft_round_runtime_kwargs(
    *,
    shard,
    coordinator,
    runtime,
    vocabulary_runtime,
    embedding_runtime,
) -> dict[str, object]:
    """Keep draft collectives inactive unless a TP2 draft shard is present."""
    if shard is None:
        return dict(
            shard=None,
            coordinator=None,
            runtime=None,
            vocabulary_runtime=None,
            embedding_runtime=None,
        )
    return dict(
        shard=shard,
        coordinator=coordinator,
        runtime=runtime,
        vocabulary_runtime=vocabulary_runtime,
        embedding_runtime=embedding_runtime,
    )


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int,
    group=None,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare one local Muse Glimmer rank."""
    snapshot = Path(snapshot).resolve()
    world_size = len(config.devices)
    shard = TensorParallelShard(rank, world_size)
    draft_shard = shard if world_size == 2 else None
    draft_load_kwargs = {"shard": shard} if draft_shard is not None else {}
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    require_ampere_or_ada(
        torch.cuda.get_device_capability(device),
        context="Muse Glimmer Ampere/Ada preparation",
    )
    kv_dtype = resolve_kv_dtype(config.kv_cache_dtype)
    kv_dtype_name = "fp8" if kv_dtype == torch.float8_e4m3fn else "bf16"
    low_vram_discrete = _is_low_vram_discrete_gpu(device)

    session: RecordedPreparationSession | SingleGpuSession | None = None
    weights: ModelWeights | None = None
    draft_weights: DraftWeights | None = None
    is_exl3 = False
    need_recorded_session = False
    try:
        with capture_capabilities(config.preparation_capabilities):
            with phase(progress, "Inspect checkpoint"):
                manifest = inspect_indexed_checkpoint(snapshot)
                headers = [s.header_sha256 for s in manifest.shards]
                ckpt_config = ModelConfig.load(manifest.metadata_path)
                is_exl3 = ckpt_config.weights_format == "exl3"
                host_embed = is_exl3
                draft_format: str | None = None
                draft_headers: list[str] = []
                if config.dflash:
                    assert config.draft_snapshot is not None
                    draft_snap = Path(config.draft_snapshot).resolve()
                    draft_manifest = inspect_indexed_checkpoint(draft_snap)
                    draft_headers = [s.header_sha256 for s in draft_manifest.shards]
                    draft_cfg = DraftConfig.load(draft_snap, ckpt_config)
                    draft_format = draft_cfg.weights_format
                    del draft_manifest

            draft_needs_humming = draft_format in ("int4", "nvfp4")
            need_recorded_session = is_exl3 or (draft_format == "exl3")
            shared_locks = (
                persistent_empty((_DEFAULT_HUMMING_LOCK_ELEMENTS,), torch.int32, device).zero_()
                if (not is_exl3 or draft_needs_humming)
                else None
            )

            with phase(progress, "Load model weights"):
                weights = ModelWeights.load(
                    manifest,
                    device,
                    locks=shared_locks,
                    progress=progress,
                    core_storage=core_storage,
                    host_embed=host_embed,
                    shard=shard,
                )
            del manifest
            if config.dflash:
                assert config.draft_snapshot is not None
                with phase(progress, "Load DFlash2 assistant weights"):
                    draft_weights = DraftWeights.load(
                        config.draft_snapshot,
                        weights.config,
                        device,
                        locks=shared_locks,
                        progress=progress,
                        **draft_load_kwargs,
                    )
            release_unused()

            layout = continuation_layout(weights.config, kv_dtype=kv_dtype, dflash=config.dflash, shard=shard)
            snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
            if snapshots < 1:
                raise ValueError("snapshot budget must hold one complete Muse-Glimmer continuation")
            slots = request_capacity(config.max_active)
            blocks = config.context // PAGE_TOKENS
            tokens = max(config.prefill_chunk_size, slots)
            state_rows = slots + snapshots
            pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
            total_memory = torch.cuda.mem_get_info(device)[1]
            if group is not None:
                total_memory = minimum_across_ranks(total_memory, group)
            fused_projections = weights.config.weights_format == "int4"

            identity_payload = dict(
                config=weights.config.text,
                quantization=weights.config.quantization,
                weights_format=weights.config.weights_format,
                headers=headers,
                kv_dtype=kv_dtype_name,
                host_embed=host_embed,
                dflash=config.dflash,
                draft_format=draft_format,
                draft_headers=draft_headers,
                contract="muse-glimmer.ampere-ada.text.v3" if config.dflash else "muse-glimmer.ampere-ada.text.v2",
            )
            if world_size > 1:
                identity_payload["tensor_parallel"] = world_size
            identity = hashlib.sha256(
                json.dumps(identity_payload, sort_keys=True).encode()
            ).hexdigest()

            with phase(progress, "Allocate model state"):
                pool = ContinuationPool.allocate(
                    weights.config,
                    state_rows + 1,
                    pages,
                    device,
                    storage=core_storage,
                    maximum_pages=total_memory // page_bytes(weights.config, kv_dtype=kv_dtype, shard=shard),
                    maximum_rows=total_memory // layout.row_bytes,
                    backed_slots=None if core_storage is None else min(state_rows + 1, 1 + 2 * slots),
                    kv_dtype=kv_dtype,
                    dflash=config.dflash,
                    shard=shard,
                )
                vocabulary = weights.config.vocabulary
                requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
                inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
                admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
                commands = StateCommands.allocate(device, capacity=slots)
                frame = persistent_zeros((1,), torch.int32, device)
                sequence = persistent_zeros((1,), torch.int64, device)
                completion = CompletionOutputs.allocate(
                    (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
                    device=device,
                )

                coordinator = CollectivePreparation(group) if group is not None else None
                collective = prefill_collective = vocabulary_collective = embedding_collective = None
                if coordinator is not None and world_size > 1:
                    local_vocab = weights.config.vocabulary_partition(shard)[2]
                    ipc = None if core_storage is None else getattr(core_storage, "peer_storage", None)
                    collective, prefill_collective, vocabulary_collective, embedding_collective = (
                        _create_tp2_collectives(
                            group,
                            device,
                            tokens=tokens,
                            slots=slots,
                            hidden_size=weights.config.hidden,
                            local_vocab=local_vocab,
                            world_size=world_size,
                            ipc=ipc,
                            round_shapes=config.speculative_round_shapes,
                            block_size=(
                                draft_weights.config.block_size
                                if draft_weights is not None
                                else None
                            ),
                            prefill_chunk_size=config.prefill_chunk_size,
                        )
                    )

                fa2_workspace = FlashInferFA2Workspace(device)
                if need_recorded_session:
                    session = RecordedPreparationSession(
                        compile_workers=config.compile_workers,
                        autotune_effort=config.autotune_effort,
                        tuning_replica=config.tuning_replica,
                        lock_gpu_clocks=config.lock_gpu_clocks,
                        device=device,
                        checkpoint=identity,
                        forward_namespace={},
                        workload_schema="muse-glimmer-sm8x-exl3-v1",
                        numerical_policy="default",
                        coordinator=coordinator,
                        headroom_bytes=config.headroom_bytes,
                        benchmark_storage=core_storage,
                    )
                    session.__enter__()
                else:
                    session = SingleGpuSession()

                graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
                private_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
                prefill_cursor = graph_buffers.cursor()
                prefill_storage = Scratch.allocate(
                    weights.config,
                    config.prefill_chunk_size,
                    1,
                    device,
                    kv_dtype=kv_dtype,
                    buffers=prefill_cursor,
                    fused=fused_projections,
                    include_window=True,
                    exl3=is_exl3,
                    shard=shard,
                )
                decode_storage = Scratch.allocate(
                    weights.config,
                    slots,
                    slots,
                    device,
                    kv_dtype=kv_dtype,
                    buffers=graph_buffers.cursor(),
                    fused=fused_projections,
                    include_window=False,
                    exl3=is_exl3,
                    shard=shard,
                )

                prefill_context: PreparedContext | None = None
                verify_context: PreparedContext | None = None
                verify_storage: Scratch | None = None
                verify_kv_records: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
                dflash_ctx: DFlashRoundContext | None = None
                spec_round_base_cursor = None
                round_shapes = config.speculative_round_shapes
                dflash_runtime_kwargs = _draft_round_runtime_kwargs(
                    shard=draft_shard,
                    coordinator=coordinator,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    embedding_runtime=embedding_collective,
                )
                if config.dflash:
                    assert draft_weights is not None
                    prefill_context = PreparedContext(
                        draft_weights,
                        pool,
                        max_tokens=config.prefill_chunk_size,
                        device=device,
                        locks=shared_locks,
                        buffers=prefill_cursor,
                        session=session,
                        name_prefix="dflash.prefill_ctx.",
                        **dflash_runtime_kwargs,
                    )
                    max_verify_batch = max((b for b, _, _ in round_shapes), default=slots)
                    max_verify_width = max((w for _, w, _ in round_shapes), default=1)
                    max_packed_tokens = max((p for _, _, p in round_shapes), default=slots)
                    spec_cursor = graph_buffers.cursor()
                    verify_storage = Scratch.allocate(
                        weights.config,
                        max_packed_tokens,
                        max_packed_tokens,
                        device,
                        requests=max_verify_batch,
                        max_row_tokens=max_verify_width,
                        kv_dtype=kv_dtype,
                        buffers=spec_cursor,
                        fused=fused_projections,
                        include_window=True,
                        exl3=is_exl3,
                        shard=shard,
                    )
                    verify_kv_records = {}
                    for layer_idx in range(weights.config.layers):
                        geom = weights.config.attention(layer_idx)
                        _, local_kv_heads = geom.local(shard)
                        if geom.window > 0:
                            verify_kv_records[layer_idx] = (
                                spec_cursor.zeros((max_packed_tokens, local_kv_heads, geom.key_dim), torch.bfloat16),
                                spec_cursor.zeros((max_packed_tokens, local_kv_heads, geom.value_dim), torch.bfloat16),
                            )
                    verify_context = PreparedContext(
                        draft_weights,
                        pool,
                        max_tokens=max_packed_tokens,
                        device=device,
                        locks=shared_locks,
                        buffers=spec_cursor,
                        session=session,
                        name_prefix="dflash.verify_ctx.",
                        **dflash_runtime_kwargs,
                    )
                    spec_round_base_cursor = spec_cursor
                    rng = SpeculativeRngState.allocate(device, capacity=slots)
                    draft_offset = persistent_zeros((slots,), torch.int64, device)
                    draft_generation = persistent_zeros((slots,), torch.int64, device)
                    dflash_ctx = DFlashRoundContext(
                        weights=weights,
                        draft_weights=draft_weights,
                        pool=pool,
                        requests=requests,
                        inputs=inputs,
                        completion=completion,
                        frame=frame,
                        sequence=sequence,
                        rng=rng,
                        draft_offset=draft_offset,
                        draft_generation=draft_generation,
                        fa2_workspace=fa2_workspace,
                        locks=shared_locks,
                        session=session,
                        **dflash_runtime_kwargs,
                    )

                buffers = dict(
                    inputs.buffers(),
                    **commands.buffers(),
                    **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                    state_pool=pool.backing,
                    memory_capacity=pool.memory_capacity,
                    request_pending_token=requests.pending_token,
                    sampling_grammar_mask=requests.grammar_mask,
                    frame_index=frame,
                    submission_sequence=sequence,
                    **completion.buffers(),
                )

            forwards, signatures, metadata = {}, {}, {}
            fa2_ops: list[FlashInferFA2PagedAttention] = []
            dflash_rounds: list[PreparedDFlashRound] = []
            dflash_contexts: list[PreparedContext] = []
            prefills = prefill_capacities(config.prefill_chunk_size)
            batches = batch_capacities(config.max_active)
            graph_modes = serving_modes(config.dflash, config.mtp_only)
            prefill_inputs = (*inputs.buffers(), "sampling_grammar_mask")
            decode_inputs = tuple(name for name in prefill_inputs if name != "token_ids")
            spec_inputs = decode_inputs
            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

            first_swa = next(i for i in range(weights.config.layers) if weights.config.attention(i).window > 0)
            first_global = next(i for i in range(weights.config.layers) if weights.config.attention(i).window < 0)
            swa_geom = weights.config.attention(first_swa)
            global_geom = weights.config.attention(first_global)
            swa_heads, swa_kv_heads = swa_geom.local(shard)
            global_heads, global_kv_heads = global_geom.local(shard)
            swa_prefill_k = prefill_storage.attention.window_key
            swa_prefill_v = prefill_storage.attention.window_value
            swa_decode_k = pool.window_pages(first_swa, "key")
            swa_decode_v = pool.window_pages(first_swa, "value")
            global_k = pool.cache(first_global, "key")
            global_v = pool.cache(first_global, "value")

            with phase(progress, "Construct graph catalog"):
                for enabled in graph_modes:
                    suffix = "-no-mtp" if config.dflash and not enabled else ""
                    for capacity in prefills:
                        name = f"prefill{capacity}" + suffix
                        private = private_buffers.cursor()
                        m = metadata[name] = Metadata.allocate(capacity, 1, blocks, device, buffers=private)
                        swa_attn = FlashInferFA2PagedAttention(
                            num_qo_heads=swa_heads,
                            num_kv_heads=swa_kv_heads,
                            head_dim_qk=swa_geom.key_dim,
                            head_dim_vo=swa_geom.value_dim,
                            page_size=PAGE_TOKENS,
                            max_tokens=capacity,
                            batch_size=1,
                            max_pages=int(swa_prefill_k.shape[0]),
                            workspace=fa2_workspace,
                            k_cache_sample=swa_prefill_k,
                            v_cache_sample=swa_prefill_v,
                            q_dtype=torch.bfloat16,
                            kv_dtype=kv_dtype,
                            causal=True,
                            window_left=swa_geom.window - 1,
                        )
                        global_attn = FlashInferFA2PagedAttention(
                            num_qo_heads=global_heads,
                            num_kv_heads=global_kv_heads,
                            head_dim_qk=global_geom.key_dim,
                            head_dim_vo=global_geom.value_dim,
                            page_size=PAGE_TOKENS,
                            max_tokens=capacity,
                            batch_size=1,
                            max_pages=blocks,
                            workspace=fa2_workspace,
                            k_cache_sample=global_k,
                            v_cache_sample=global_v,
                            q_dtype=torch.bfloat16,
                            kv_dtype=kv_dtype,
                            causal=True,
                            window_left=-1,
                        )
                        fa2_ops.extend((swa_attn, global_attn))
                        step_prefill_ctx = None
                        if enabled and prefill_context is not None:
                            if draft_format == "exl3" and capacity != config.prefill_chunk_size:
                                step_prefill_ctx = PreparedContext(
                                    draft_weights,
                                    pool,
                                    max_tokens=capacity,
                                    device=device,
                                    locks=shared_locks,
                                    shared_buffers=prefill_context.shared_buffers_for(capacity),
                                    session=session,
                                    name_prefix=f"{name}.dflash_ctx.",
                                    **dflash_runtime_kwargs,
                                )
                                dflash_contexts.append(step_prefill_ctx)
                            else:
                                step_prefill_ctx = prefill_context
                        decoder = PreparedDecoder(
                            weights,
                            prefill_storage.rows(capacity, 1),
                            m,
                            pool,
                            fa2_workspace,
                            mode="prefill",
                            locks=shared_locks,
                            swa_attention=swa_attn,
                            global_attention=global_attn,
                            session=session,
                            name_prefix=f"{name}.",
                            shard=shard,
                            runtime=collective,
                            coordinator=coordinator,
                            prefill_runtime=prefill_collective,
                            vocabulary_runtime=vocabulary_collective,
                            embedding_runtime=embedding_collective,
                            target_layers=(
                                draft_weights.config.target_layer_ids
                                if (enabled and draft_weights is not None)
                                else ()
                            ),
                            dflash_context=step_prefill_ctx,
                        )
                        batch_op = PreparedBatch(inputs, requests, m, mode="prefill", pool=pool)
                        forwards[name] = PreparedGeneration(
                            decoder, batch_op, completion, frame, sequence, session=session
                        )
                        signatures[name] = GraphSignature(
                            "prefill", 1, capacity, prefill_inputs, speculation_enabled=enabled
                        )

                    if not enabled:
                        for capacity in reversed(batches):
                            name = f"decode{capacity}"
                            private = private_buffers.cursor()
                            m = metadata[name] = Metadata.allocate(capacity, capacity, blocks, device, buffers=private)
                            swa_attn = FlashInferFA2PagedAttention(
                                num_qo_heads=swa_heads,
                                num_kv_heads=swa_kv_heads,
                                head_dim_qk=swa_geom.key_dim,
                                head_dim_vo=swa_geom.value_dim,
                                page_size=PAGE_TOKENS,
                                max_tokens=capacity,
                                batch_size=capacity,
                                max_pages=swa_geom.window // PAGE_TOKENS,
                                workspace=fa2_workspace,
                                k_cache_sample=swa_decode_k,
                                v_cache_sample=swa_decode_v,
                                q_dtype=torch.bfloat16,
                                kv_dtype=kv_dtype,
                                causal=True,
                                window_left=swa_geom.window - 1,
                            )
                            global_attn = FlashInferFA2PagedAttention(
                                num_qo_heads=global_heads,
                                num_kv_heads=global_kv_heads,
                                head_dim_qk=global_geom.key_dim,
                                head_dim_vo=global_geom.value_dim,
                                page_size=PAGE_TOKENS,
                                max_tokens=capacity,
                                batch_size=capacity,
                                max_pages=blocks,
                                workspace=fa2_workspace,
                                k_cache_sample=global_k,
                                v_cache_sample=global_v,
                                q_dtype=torch.bfloat16,
                                kv_dtype=kv_dtype,
                                causal=True,
                                window_left=-1,
                            )
                            fa2_ops.extend((swa_attn, global_attn))
                            decoder = PreparedDecoder(
                                weights,
                                decode_storage.rows(capacity, capacity),
                                m,
                                pool,
                                fa2_workspace,
                                mode="decode",
                                locks=shared_locks,
                                swa_attention=swa_attn,
                                global_attention=global_attn,
                                session=session,
                                name_prefix=f"{name}.",
                                shard=shard,
                                runtime=collective,
                                coordinator=coordinator,
                                prefill_runtime=prefill_collective,
                                vocabulary_runtime=vocabulary_collective,
                                embedding_runtime=embedding_collective,
                            )
                            batch_op = PreparedBatch(inputs, requests, m, mode="decode", pool=pool)
                            forwards[name] = PreparedGeneration(
                                decoder, batch_op, completion, frame, sequence, session=session
                            )
                            signatures[name] = GraphSignature(
                                "decode", capacity, 1, decode_inputs, speculation_enabled=False
                            )

                if config.dflash:
                    assert (
                        dflash_ctx is not None
                        and draft_weights is not None
                        and verify_storage is not None
                        and verify_context is not None
                        and verify_kv_records is not None
                        and spec_round_base_cursor is not None
                    )
                    swa_verify_k = verify_storage.attention.window_key
                    swa_verify_v = verify_storage.attention.window_value
                    assert swa_verify_k is not None and swa_verify_v is not None
                    verify_ctx_by_tokens: dict[int, PreparedContext] = {verify_context.max_tokens: verify_context}
                    for b_cap, width, packed_tokens in sorted(
                        round_shapes, key=lambda s: (s[2], s[0], s[1]), reverse=True
                    ):
                        name = f"decode{b_cap}w{width}" if packed_tokens == b_cap * width else f"decode{b_cap}w{width}p{packed_tokens}"
                        private = private_buffers.cursor()
                        m = metadata[name] = Metadata.allocate(
                            packed_tokens, b_cap, blocks, device, buffers=private, samples=packed_tokens
                        )
                        pages_per_row = int(swa_verify_k.shape[0]) // b_cap
                        swa_attn = FlashInferFA2PagedAttention(
                            num_qo_heads=swa_heads,
                            num_kv_heads=swa_kv_heads,
                            head_dim_qk=swa_geom.key_dim,
                            head_dim_vo=swa_geom.value_dim,
                            page_size=PAGE_TOKENS,
                            max_tokens=packed_tokens,
                            batch_size=b_cap,
                            max_pages=pages_per_row,
                            workspace=fa2_workspace,
                            k_cache_sample=swa_verify_k,
                            v_cache_sample=swa_verify_v,
                            q_dtype=torch.bfloat16,
                            kv_dtype=kv_dtype,
                            causal=True,
                            window_left=swa_geom.window - 1,
                        )
                        global_attn = FlashInferFA2PagedAttention(
                            num_qo_heads=global_heads,
                            num_kv_heads=global_kv_heads,
                            head_dim_qk=global_geom.key_dim,
                            head_dim_vo=global_geom.value_dim,
                            page_size=PAGE_TOKENS,
                            max_tokens=packed_tokens,
                            batch_size=b_cap,
                            max_pages=blocks,
                            workspace=fa2_workspace,
                            k_cache_sample=global_k,
                            v_cache_sample=global_v,
                            q_dtype=torch.bfloat16,
                            kv_dtype=kv_dtype,
                            causal=True,
                            window_left=-1,
                        )
                        fa2_ops.extend((swa_attn, global_attn))
                        verify_decoder = PreparedDecoder(
                            weights,
                            verify_storage.rows(packed_tokens, packed_tokens),
                            m,
                            pool,
                            fa2_workspace,
                            mode="verify",
                            locks=shared_locks,
                            swa_attention=swa_attn,
                            global_attention=global_attn,
                            verify_kv_records=verify_kv_records,
                            session=session,
                            name_prefix=f"{name}.",
                            shard=shard,
                            runtime=collective,
                            coordinator=coordinator,
                            prefill_runtime=prefill_collective,
                            vocabulary_runtime=vocabulary_collective,
                            embedding_runtime=embedding_collective,
                            target_layers=draft_weights.config.target_layer_ids,
                        )
                        round_cursor = spec_round_base_cursor.fork()
                        step_verify_ctx = verify_context
                        if draft_format == "exl3":
                            cached_ctx = verify_ctx_by_tokens.get(packed_tokens)
                            if cached_ctx is None:
                                cached_ctx = PreparedContext(
                                    draft_weights,
                                    pool,
                                    max_tokens=packed_tokens,
                                    device=device,
                                    locks=shared_locks,
                                    shared_buffers=verify_context.shared_buffers_for(packed_tokens),
                                    session=session,
                                    name_prefix=f"dflash.verify_ctx.p{packed_tokens}.",
                                    **dflash_runtime_kwargs,
                                )
                                verify_ctx_by_tokens[packed_tokens] = cached_ctx
                                dflash_contexts.append(cached_ctx)
                            step_verify_ctx = cached_ctx
                        round_op = PreparedDFlashRound(
                            dflash_ctx,
                            verify_decoder,
                            m,
                            step_verify_ctx,
                            batch=b_cap,
                            width=width,
                            packed_tokens=packed_tokens,
                            head_linear=weights.head,
                            buffers=round_cursor,
                            name_prefix=f"{name}.",
                        )
                        dflash_rounds.append(round_op)
                        forwards[name] = round_op
                        signatures[name] = GraphSignature(
                            "speculative",
                            b_cap,
                            width,
                            spec_inputs,
                            speculation_enabled=True,
                            packed_token_capacity=packed_tokens,
                            draft_tokens=width - 1,
                        )

                c = weights.config.text
                for enabled in graph_modes:
                    suffix = "-no-mtp" if config.dflash and not enabled else ""
                    excluded = _DFLASH_DRAFT_REGIONS if (config.dflash and not enabled) else ()
                    for capacity in reversed(batches):
                        resume_name = f"resume{capacity}" + suffix
                        resume_hidden = decode_storage.hidden[:capacity]
                        resume_logits = decode_storage.logits[:capacity]
                        resume_padded = (
                            None if decode_storage.logits_padded is None else decode_storage.logits_padded[:capacity]
                        )
                        resume_local = (
                            None if decode_storage.logits_local is None else decode_storage.logits_local[:capacity]
                        )
                        head_proj = SoftcappedHeadProjection(
                            weights.head,
                            resume_logits,
                            output_multiplier=float(c["output_multiplier"]),
                            softcap=float(c["final_logit_softcapping"]),
                            hidden_buffer=resume_hidden,
                            padded_buffer=resume_padded,
                            local_buffer=resume_local,
                            shard=shard,
                            runtime=vocabulary_collective,
                            coordinator=coordinator,
                            locks=shared_locks,
                            session=session,
                            name=f"{resume_name}.lm_head",
                        )
                        forwards[resume_name] = PreparedResume(
                            requests,
                            pool,
                            inputs,
                            head_proj,
                            completion,
                            frame,
                            sequence,
                            rows=capacity,
                            hidden=resume_hidden,
                            logits=resume_logits,
                            session=session,
                        )
                        signatures[resume_name] = GraphSignature(
                            "resume",
                            capacity,
                            1,
                            (*row_inputs, "sampling_grammar_mask"),
                            speculation_enabled=enabled,
                        )
                        for mode in ("init", "restore", "snapshot"):
                            mname = f"{mode}{capacity}" + suffix
                            forwards[mname] = PreparedMaintenance(
                                mode,
                                requests,
                                pool,
                                commands,
                                inputs,
                                completion,
                                frame,
                                sequence,
                                capacity=capacity,
                                page_tokens=PAGE_TOKENS,
                                admission_buffers=None if mode == "snapshot" else admission,
                                excluded_regions=excluded,
                            )
                            fields = (
                                row_inputs
                                if mode == "snapshot"
                                else ("request_state_rows", *admission.__dataclass_fields__)
                            )
                            signatures[mname] = GraphSignature(
                                mode,
                                capacity,
                                1,
                                (*fields, "page_tables", *commands.buffers()),
                                speculation_enabled=enabled,
                            )

            tuning = None
            if isinstance(session, RecordedPreparationSession):
                torch.cuda.empty_cache()
                growth_scope = tuning_growth_bytes_override(256 << 20) if low_vram_discrete else nullcontext()
                with (
                    phase(progress, "Prepare and tune kernels") as stage,
                    transient_storage_context(core_storage),
                    growth_scope,
                ):
                    tuning = session.tune(show_progress=progress is not None, console=stage.console)

            pool.clear_for_preparation()
            stream = torch.cuda.Stream(device=device)
            graph_pool = None if core_storage is None else core_storage.graph_pool.id
            compile_scope = (
                worker_device_bytes_override(256 << 20)
                if (need_recorded_session and low_vram_discrete)
                else nullcontext()
            )
            with compile_scope:
                graphs, compiled = capture_forwards(
                    forwards,
                    signatures,
                    session=session,
                    device=device,
                    stream=stream,
                    pool=graph_pool,
                    collective=collective,
                    coordinator=coordinator,
                    compile_decoder=False,
                    progress=progress,
                    cache_root=config.kernel_cache,
                    retain_graphs=config.retain_graphs,
                    warmup_storage=core_storage,
                    compile_kinds=(),
                )
            if isinstance(session, RecordedPreparationSession):
                session.freeze()
            pool.clear_for_preparation()
            torch.cuda.synchronize(device)
            release_unused()

            assets = runtime_assets(snapshot)
            frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.text["eos_token_id"])
            server_config: dict[str, object] = dict(
                identity=identity,
                model_id=snapshot.name,
                max_sequence_tokens=config.context,
                prefill_chunk_size=config.prefill_chunk_size,
                pages=pages,
                state_rows=state_rows,
                snapshots=snapshots,
                page_tokens=PAGE_TOKENS,
                frontend=frontend,
                sampling_defaults=RECIPE.sampling_defaults.as_dict(),
                assets=assets,
                model_contract=prepare_contract(
                    signatures,
                    buffers,
                    pool,
                    vocabulary=vocabulary,
                    draft_lag=0 if config.dflash else None,
                    kv_dtype=kv_dtype,
                ),
            )
            if config.dflash:
                captured_widths = tuple(sorted({width for _, width, _ in config.speculative_round_shapes}))
                server_config.update(
                    speculative_widths=captured_widths,
                    speculative_token_capacity=speculative_token_capacity(
                        config.max_active,
                        max(captured_widths, default=1),
                        config.speculative_token_capacity,
                    ),
                    speculative_fixed_width=config.speculative_fixed_width,
                )

            free, total = torch.cuda.mem_get_info(device)
            p_bytes = page_bytes(weights.config, kv_dtype=kv_dtype, shard=shard)
            draft_bytes = 0 if draft_weights is None else draft_weights.allocated_bytes
            memory = dict(
                rank=rank,
                world_size=world_size,
                device=config.devices[rank],
                weights_bytes=weights.allocated_bytes + draft_bytes,
                draft_weights_bytes=draft_bytes,
                mapped_host_bytes=weights.mapped_host_bytes,
                offloaded_bytes=0,
                continuation_bytes=pool.backing.nbytes,
                state_rows=state_rows,
                preparation_state_rows=int(pool.memory_capacity[0].item()),
                preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
                pages=pages,
                page_bytes=p_bytes,
                page_tokens=PAGE_TOKENS,
                kv_bytes=pages * p_bytes,
                kv_dtype=kv_dtype_name,
                dflash=config.dflash,
                completion_output_bytes=completion.nbytes,
                graphs=len(graphs),
                graph_buffer_bytes=graph_buffers.nbytes,
                private_buffer_bytes=private_buffers.nbytes,
                prefill_capacities=prefills,
                free_device_bytes=free,
                total_device_bytes=total,
                headroom_bytes=config.headroom_bytes,
                tuning=tuning,
                compiled_decoder=False,
            )
            disposable = [
                prefill_storage,
                decode_storage,
                verify_storage,
                metadata,
                graph_buffers.chunks,
                private_buffers.chunks,
                fa2_workspace.scratch_tensors(),
                *([] if shared_locks is None else [shared_locks]),
                *exl3_disposable_tensors(session),
                [getattr(op.wrapper, "_kv_lens_buffer", None) for op in fa2_ops],
                *([] if prefill_context is None else prefill_context.disposable_tensors()),
                *([] if verify_context is None else verify_context.disposable_tensors()),
                *(t for rnd in dflash_rounds for t in rnd.disposable_tensors()),
            ]

            weight_roots: dict[str, object] = {"weights": weights}
            weight_components: dict[str, str] = {
                "weights.embedding": "embedding",
                "weights.norm": "norm",
                "weights.head": "head",
            }
            if draft_weights is not None:
                weight_roots["draft"] = draft_weights
                weight_components["draft"] = "draft"

            class _SessionCleanup:
                def __init__(self, active_session) -> None:
                    self._session = active_session

                def close(self) -> None:
                    release_exl3_session_state(self._session)

            close_resources = (
                *weights.host_resources,
                *(() if not need_recorded_session else (_SessionCleanup(session),)),
            )
            return PreparedModel(
                rebuild_weights=declare_weights(weight_roots, components=weight_components),
                device=config.devices[rank],
                graphs=graphs,
                buffers=buffers,
                signatures=signatures,
                max_active=config.max_active,
                session=session,
                server_config=server_config,
                memory_report=memory,
                export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
                resources=tuple(
                    item
                    for item in (
                        weights,
                        draft_weights,
                        pool,
                        requests,
                        inputs,
                        admission,
                        commands,
                        collective,
                        prefill_collective,
                        vocabulary_collective,
                        embedding_collective,
                        coordinator,
                        fa2_workspace,
                        tuple(fa2_ops),
                        shared_locks,
                        forwards,
                        prefill_storage,
                        decode_storage,
                        verify_storage,
                        prefill_context,
                        verify_context,
                        tuple(dflash_contexts),
                        dflash_ctx,
                        tuple(dflash_rounds),
                        metadata,
                        compiled,
                        stream,
                        graph_pool,
                        graph_buffers,
                        private_buffers,
                    )
                    if item is not None
                ),
                close_resources=close_resources,
            )
    except Exception:
        if weights is not None:
            for resource in weights.host_resources:
                resource.close()
        if session is not None:
            release_exl3_session_state(session)
            session.close()
        raise


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare the single rank used by the TP1 command path."""
    return prepare_rank(
        snapshot,
        config,
        rank=0,
        group=None,
        progress=progress,
        core_storage=core_storage,
    )
