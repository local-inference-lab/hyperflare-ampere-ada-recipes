# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Muse Glimmer 1.5 30B language-model graphs on Ampere (SM80/SM86) and Ada (SM89)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.graphs import capture_capabilities
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import GraphBufferPool
from ignition.progress import phase

from hyperflare_ampere_ada_recipes.components.capabilities import require_ampere_or_ada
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
from .config import ModelConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch, SoftcappedHeadProjection
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes, resolve_kv_dtype
from .recipe import MuseGlimmerParameters, RECIPE
from .weights import ModelWeights

_DEFAULT_HUMMING_LOCK_ELEMENTS = 131_072


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation configuration for single-GPU Ampere/Ada Muse Glimmer graphs."""

    parameters: MuseGlimmerParameters = RECIPE.parameters
    devices: tuple[int, ...] = (0,)

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def host_embed(self) -> bool:
        return bool(self.parameters.host_embed)

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MuseGlimmerParameters):
            raise TypeError("Muse-Glimmer PreparationConfig requires MuseGlimmerParameters")
        resolve_kv_dtype(self.kv_cache_dtype)
        if len(self.devices) != 1 or self.devices[0] < 0:
            raise ValueError("Muse-Glimmer Ampere/Ada preparation requires one local GPU (TP=1)")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError("Muse-Glimmer context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Muse-Glimmer prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


@torch.no_grad()
def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare and capture single-GPU SM80/SM86/SM89 Muse Glimmer serving graphs."""
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    require_ampere_or_ada(
        torch.cuda.get_device_capability(device),
        context="Muse Glimmer Ampere/Ada preparation",
    )
    kv_dtype = resolve_kv_dtype(config.kv_cache_dtype)
    kv_dtype_name = "fp8" if kv_dtype == torch.float8_e4m3fn else "bf16"

    with capture_capabilities(config.preparation_capabilities):
        with phase(progress, "Inspect checkpoint"):
            manifest = inspect_indexed_checkpoint(snapshot)
            headers = [s.header_sha256 for s in manifest.shards]
            ckpt_config = ModelConfig.load(manifest.metadata_path)

        shared_locks = (
            None
            if ckpt_config.weights_format == "exl3"
            else persistent_empty((_DEFAULT_HUMMING_LOCK_ELEMENTS,), torch.int32, device).zero_()
        )

        with phase(progress, "Load model weights"):
            weights = ModelWeights.load(
                manifest,
                device,
                locks=shared_locks,
                progress=progress,
                core_storage=core_storage,
                host_embed=config.host_embed,
            )
        del manifest
        release_unused()

        layout = continuation_layout(weights.config, kv_dtype=kv_dtype)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold one complete Muse-Glimmer continuation")
        slots = request_capacity(config.max_active)
        blocks = config.context // PAGE_TOKENS
        tokens = max(config.prefill_chunk_size, slots)
        state_rows = slots + snapshots
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        total_memory = torch.cuda.mem_get_info(device)[1]
        fused_projections = weights.config.weights_format == "int4"
        is_exl3 = weights.config.weights_format == "exl3"

        with phase(progress, "Allocate model state"):
            pool = ContinuationPool.allocate(
                weights.config,
                state_rows + 1,
                pages,
                device,
                storage=core_storage,
                maximum_pages=total_memory // page_bytes(weights.config, kv_dtype=kv_dtype),
                maximum_rows=total_memory // layout.row_bytes,
                backed_slots=None if core_storage is None else min(state_rows + 1, 1 + 2 * slots),
                kv_dtype=kv_dtype,
            )
            vocabulary = weights.config.vocabulary
            requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
            inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
            admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
            commands = StateCommands.allocate(device, capacity=slots)
            frame = persistent_zeros((1,), torch.int32, device)
            sequence = persistent_zeros((1,), torch.int64, device)
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)

            fa2_workspace = FlashInferFA2Workspace(device)
            session = SingleGpuSession()

            graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
            private_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
            prefill_storage = Scratch.allocate(
                weights.config,
                config.prefill_chunk_size,
                1,
                device,
                kv_dtype=kv_dtype,
                buffers=graph_buffers.cursor(),
                fused=fused_projections,
                include_window=True,
                exl3=is_exl3,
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

        identity = hashlib.sha256(
            json.dumps(
                dict(
                    config=weights.config.text,
                    quantization=weights.config.quantization,
                    weights_format=weights.config.weights_format,
                    headers=headers,
                    kv_dtype=kv_dtype_name,
                    host_embed=config.host_embed,
                    contract="muse-glimmer.ampere-ada.text.v1",
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()

        forwards, signatures, metadata = {}, {}, {}
        fa2_ops: list[FlashInferFA2PagedAttention] = []
        prefills = prefill_capacities(config.prefill_chunk_size)
        batches = batch_capacities(config.max_active)
        prefill_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        decode_inputs = tuple(name for name in prefill_inputs if name != "token_ids")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

        first_swa = next(i for i in range(weights.config.layers) if weights.config.attention(i).window > 0)
        first_global = next(i for i in range(weights.config.layers) if weights.config.attention(i).window < 0)
        swa_geom = weights.config.attention(first_swa)
        global_geom = weights.config.attention(first_global)
        swa_prefill_k = prefill_storage.attention.window_key
        swa_prefill_v = prefill_storage.attention.window_value
        swa_decode_k = pool.window_pages(first_swa, "key")
        swa_decode_v = pool.window_pages(first_swa, "value")
        global_k = pool.cache(first_global, "key")
        global_v = pool.cache(first_global, "value")

        with phase(progress, "Construct graph catalog"):
            for capacity in prefills:
                name = f"prefill{capacity}"
                private = private_buffers.cursor()
                m = metadata[name] = Metadata.allocate(capacity, 1, blocks, device, buffers=private)
                swa_attn = FlashInferFA2PagedAttention(
                    num_qo_heads=swa_geom.heads,
                    num_kv_heads=swa_geom.kv_heads,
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
                    num_qo_heads=global_geom.heads,
                    num_kv_heads=global_geom.kv_heads,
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
                )
                batch = PreparedBatch(inputs, requests, m, mode="prefill", pool=pool)
                forwards[name] = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, session=session
                )
                signatures[name] = GraphSignature("prefill", 1, capacity, prefill_inputs, speculation_enabled=False)

            for capacity in reversed(batches):
                name = f"decode{capacity}"
                private = private_buffers.cursor()
                m = metadata[name] = Metadata.allocate(capacity, capacity, blocks, device, buffers=private)
                swa_attn = FlashInferFA2PagedAttention(
                    num_qo_heads=swa_geom.heads,
                    num_kv_heads=swa_geom.kv_heads,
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
                    num_qo_heads=global_geom.heads,
                    num_kv_heads=global_geom.kv_heads,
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
                )
                batch = PreparedBatch(inputs, requests, m, mode="decode", pool=pool)
                forwards[name] = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, session=session
                )
                signatures[name] = GraphSignature("decode", capacity, 1, decode_inputs, speculation_enabled=False)

            c = weights.config.text
            for capacity in reversed(batches):
                resume_name = f"resume{capacity}"
                resume_logits = decode_storage.logits[:capacity]
                head_proj = SoftcappedHeadProjection(
                    weights.head,
                    resume_logits,
                    output_multiplier=float(c["output_multiplier"]),
                    softcap=float(c["final_logit_softcapping"]),
                    exl3_scratch=decode_storage.exl3_scratch,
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
                    hidden=decode_storage.hidden[:capacity],
                    logits=resume_logits,
                    session=session,
                )
                signatures[resume_name] = GraphSignature(
                    "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), speculation_enabled=False
                )
                for mode in ("init", "restore", "snapshot"):
                    mname = f"{mode}{capacity}"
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
                        admission_buffers=admission,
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
                        speculation_enabled=False,
                    )

        pool.clear_for_preparation()
        stream = torch.cuda.Stream(device=device)
        graph_pool = None if core_storage is None else core_storage.graph_pool.id
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            compile_decoder=False,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            warmup_storage=core_storage,
            compile_kinds=(),
        )
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        release_unused()

        assets = runtime_assets(snapshot)
        frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.text["eos_token_id"])
        server_config = dict(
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
                kv_dtype=kv_dtype,
            ),
        )
        free, total = torch.cuda.mem_get_info(device)
        p_bytes = page_bytes(weights.config, kv_dtype=kv_dtype)
        memory = dict(
            rank=0,
            world_size=1,
            device=config.devices[0],
            weights_bytes=weights.allocated_bytes,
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
            completion_output_bytes=completion.nbytes,
            graphs=len(graphs),
            graph_buffer_bytes=graph_buffers.nbytes,
            private_buffer_bytes=private_buffers.nbytes,
            prefill_capacities=prefills,
            free_device_bytes=free,
            total_device_bytes=total,
            headroom_bytes=config.headroom_bytes,
            compiled_decoder=False,
        )
        disposable = [
            prefill_storage,
            decode_storage,
            metadata,
            graph_buffers.chunks,
            private_buffers.chunks,
            fa2_workspace.scratch_tensors(),
            *([] if shared_locks is None else [shared_locks]),
            [getattr(op.wrapper, "_kv_lens_buffer", None) for op in fa2_ops],
        ]
        return PreparedModel(
            rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head")),
            device=config.devices[0],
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
                    pool,
                    requests,
                    inputs,
                    admission,
                    commands,
                    fa2_workspace,
                    tuple(fa2_ops),
                    shared_locks,
                    forwards,
                    prefill_storage,
                    decode_storage,
                    metadata,
                    compiled,
                    stream,
                    graph_pool,
                    graph_buffers,
                    private_buffers,
                )
                if item is not None
            ),
            close_resources=weights.host_resources,
        )
