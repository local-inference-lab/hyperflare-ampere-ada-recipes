# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline recipe declaration, checkpoints, and memory costs for Muse Glimmer 1.5 30B on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.planning import ENGINE_CAPABILITIES
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_ampere_ada_recipes.components.capabilities import AMPERE_ADA_CAPABILITIES
from hyperflare_ampere_ada_recipes.parameters import KvCacheDtypeParameters
from .config import ModelConfig, PAGE_TOKENS, PREFIX

# Unquantized BF16 [202048, 6656] embedding table byte footprint.
_EMBEDDING_BF16_BYTES = 202_048 * 6_656 * 2

# Official Meta QAD INT4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4, shards 1-3 = LM).
_INT4_TEXT_BYTES = 14_364_880_008
_INT4_STORED_BYTES = 16_020_236_592
# Delta from packed INT4 (gs=256 + FP16 scale/offset) to resident BF16 [202048, 6656] lookup table.
_INT4_EMBEDDING_EXPANSION = _EMBEDDING_BF16_BYTES - (202048 * (6656 // 2) + 2 * 202048 * (6656 // 256) * 2)

# Official Meta QAD NVFP4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4, shards 1-4 = LM).
_NVFP4_TEXT_BYTES = 15_670_316_280
_NVFP4_STORED_BYTES = 17_401_429_896
_NVFP4_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4

# BF16 default rank costs (13 global KV layers x 128 tokens x 2 KV heads x 128 dim x 2 planes x 2 B = 1,703,936 B;
# 39 circular SWA-2048 layers + 13 partial pages + last_hidden + consumed_tokens aligned to 1 MiB = 80 MiB).
_BF16_RANKS = MappingProxyType({
    1: RankCosts(80 << 20, 1_703_936, 2 << 30),
})
_BF16_TO_FP8_COSTS = {
    (80 << 20, 1_703_936): (40 << 20, 851_968),
}

# Advertise every SM80/SM86/SM89 capability supported by the active Ignition build.
_PREPARATION_CAPABILITIES = tuple(
    capability for capability in AMPERE_ADA_CAPABILITIES if capability in ENGINE_CAPABILITIES
)


def _glimmer_fp8_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Map declared BF16 rank costs to exact Ampere/Ada (SM80/SM86/SM89) FP8 KV costs."""
    mapped = _BF16_TO_FP8_COSTS.get((costs.state_row_bytes, costs.page_bytes))
    if mapped is not None:
        return mapped
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype fp8 requires positive BF16 rank costs for {context.alias}"
        )
    return costs.state_row_bytes // 2, costs.page_bytes // 2


def _is_text_tensor_name(name: str) -> bool:
    return name.startswith(PREFIX + ".") or name.startswith("lm_head.")


def _inspect_exl3_byte_sizes(metadata: Path, cfg: ModelConfig) -> tuple[int, int]:
    """Compute (stored_bytes, text_device_bytes) for an EXL3 Muse Glimmer checkpoint offline.

    Reads exact tensor byte spans from safetensors shard headers when present,
    falling back to ``quantization_config.json`` ``tensor_storage`` metadata,
    and finally to a deterministic geometry estimate from declared bitrates.
    """
    index_path = metadata / "model.safetensors.index.json"
    index_data = None
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if isinstance(weight_map, dict) and weight_map:
            shard_names = sorted({str(shard) for shard in weight_map.values()})
            shard_paths = [metadata / shard for shard in shard_names]
            if all(path.is_file() for path in shard_paths):
                stored_bytes = 0
                device_bytes = 0
                for shard_path in shard_paths:
                    with shard_path.open("rb") as handle:
                        header_len_raw = handle.read(8)
                        if len(header_len_raw) != 8:
                            raise UsageError(f"truncated safetensors header in {shard_path.name}")
                        (header_len,) = struct.unpack("<Q", header_len_raw)
                        header = json.loads(handle.read(header_len).decode("utf-8"))
                    for name, entry in header.items():
                        if name == "__metadata__":
                            continue
                        offsets = entry["data_offsets"]
                        nbytes = int(offsets[1]) - int(offsets[0])
                        stored_bytes += nbytes
                        if _is_text_tensor_name(name):
                            device_bytes += nbytes
                if device_bytes > 0:
                    return stored_bytes, device_bytes

    single_shard = metadata / "model.safetensors"
    if single_shard.is_file():
        with single_shard.open("rb") as handle:
            header_len_raw = handle.read(8)
            if len(header_len_raw) != 8:
                raise UsageError(f"truncated safetensors header in {single_shard.name}")
            (header_len,) = struct.unpack("<Q", header_len_raw)
            header = json.loads(handle.read(header_len).decode("utf-8"))
        stored_bytes = 0
        device_bytes = 0
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            offsets = entry["data_offsets"]
            nbytes = int(offsets[1]) - int(offsets[0])
            stored_bytes += nbytes
            if _is_text_tensor_name(name):
                device_bytes += nbytes
        if device_bytes > 0:
            return stored_bytes, device_bytes

    quant_path = metadata / "quantization_config.json"
    if quant_path.is_file():
        quant_raw = json.loads(quant_path.read_text(encoding="utf-8"))
        tensor_storage = quant_raw.get("tensor_storage")
        if isinstance(tensor_storage, dict) and tensor_storage:
            stored_from_qc = 0
            device_bytes = 0
            for entry in tensor_storage.values():
                if not isinstance(entry, dict):
                    continue
                stored = entry.get("stored_tensors")
                if not isinstance(stored, dict):
                    continue
                for name, meta in stored.items():
                    if not isinstance(meta, dict):
                        continue
                    nbytes = int(meta.get("n_bytes", 0))
                    stored_from_qc += nbytes
                    if _is_text_tensor_name(name):
                        device_bytes += nbytes
            if device_bytes > 0:
                index_total = 0
                if isinstance(index_data, dict):
                    meta_obj = index_data.get("metadata")
                    if isinstance(meta_obj, dict) and isinstance(meta_obj.get("total_size"), int):
                        index_total = int(meta_obj["total_size"])
                stored_bytes = max(stored_from_qc, index_total, device_bytes)
                return stored_bytes, device_bytes

    # Deterministic fallback when only config.json metadata is available.
    bits = float(cfg.quantization.get("bits", 2.5))
    head_bits = float(cfg.quantization.get("head_bits", 5.0))
    hidden = cfg.hidden
    intermediate = cfg.intermediate
    vocab = cfg.vocabulary
    padded_vocab = ((vocab + 127) // 128) * 128
    geom = cfg.attention(0)
    q_dim = geom.heads * geom.key_dim
    kv_dim = geom.kv_heads * geom.key_dim

    def _exl3_linear_bytes(k: int, padded_n: int, bpw: float) -> int:
        trellis_bytes = int(round((k * padded_n * bpw) / 8.0))
        return trellis_bytes + (k + padded_n) * 2 + 4

    per_layer = (
        4 * hidden * 2  # 4 BF16 RMSNorm vectors
        + _exl3_linear_bytes(hidden, q_dim, bits)  # q_proj
        + _exl3_linear_bytes(hidden, kv_dim, bits)  # k_proj
        + _exl3_linear_bytes(hidden, kv_dim, bits)  # v_proj
        + _exl3_linear_bytes(hidden, q_dim, bits)  # gate_proj
        + _exl3_linear_bytes(q_dim, hidden, bits)  # o_proj
        + _exl3_linear_bytes(hidden, intermediate, bits)  # mlp.gate_proj
        + _exl3_linear_bytes(hidden, intermediate, bits)  # mlp.up_proj
        + _exl3_linear_bytes(intermediate, hidden, bits)  # mlp.down_proj
    )
    device_bytes = (
        _EMBEDDING_BF16_BYTES
        + hidden * 2  # final norm
        + _exl3_linear_bytes(hidden, padded_vocab, head_bits)
        + cfg.layers * per_layer
    )
    return device_bytes, device_bytes


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse Glimmer 1.5 30B language-model serving on Ampere/Ada."""

    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="bf16",
        supported_dtypes=("bf16", "fp8"),
        fp8_rank_costs_fn=_glimmer_fp8_rank_costs,
    )
    host_embed: bool = param(
        False,
        flag="--host-embed",
        group="memory options",
        boolean_optional=True,
        scope=ParameterScope.COMBINE,
        help="Place the BF16 token embedding table in page-locked mapped host memory instead of GPU VRAM",
        status_label=lambda v: "host embed" if v else None,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None and context.world_size > 1:
            raise UsageError(
                "Muse Glimmer on Ampere/Ada supports TP=1 only; "
                f"got --tensor-parallel {context.world_size}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.host_embed:
            weights_bytes = max(0, weights_bytes - _EMBEDDING_BF16_BYTES)
        return weights_bytes

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if (
            context.world_size == 1
            and context.gpus
            and min(gpu.total_bytes for gpu in context.gpus) <= (36 << 30)
        ):
            headroom_bytes = min(headroom_bytes, 384 << 20)
        return super().adjust_headroom_bytes(headroom_bytes, context)


def inspect_replacement(metadata, replacement: Checkpoint) -> Checkpoint | None:
    """Inspect a local or Hub replacement checkpoint directory for Muse Glimmer 1.5 30B."""
    metadata_dir = Path(metadata)
    raw = json.loads((metadata_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw.get("text_config"), dict):
        return None
    try:
        cfg = ModelConfig.load(metadata_dir)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if cfg.weights_format == "int4":
        return replace(
            replacement,
            stored_bytes=_INT4_STORED_BYTES,
            device_bytes=_INT4_TEXT_BYTES,
            draft_bytes=0,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            ranks=_BF16_RANKS,
            plain_ranks=_BF16_RANKS,
        )
    if cfg.weights_format == "exl3":
        stored_bytes, device_bytes = _inspect_exl3_byte_sizes(metadata_dir, cfg)
        max_pos = cfg.text.get("max_position_embeddings")
        ckpt_context = (
            min(1_048_576, (int(max_pos) // PAGE_TOKENS) * PAGE_TOKENS)
            if type(max_pos) is int and max_pos >= PAGE_TOKENS
            else 1_048_576
        )
        return replace(
            replacement,
            stored_bytes=stored_bytes,
            device_bytes=device_bytes,
            draft_bytes=0,
            expansion_bytes=0,
            context=ckpt_context,
            ranks=_BF16_RANKS,
            plain_ranks=_BF16_RANKS,
        )
    return replace(
        replacement,
        stored_bytes=_NVFP4_STORED_BYTES,
        device_bytes=_NVFP4_TEXT_BYTES,
        draft_bytes=0,
        expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
        ranks=_BF16_RANKS,
        plain_ranks=_BF16_RANKS,
    )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_single

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Muse Glimmer on Ampere/Ada requires single-GPU TP=1 preparation")
    config = PreparationConfig(
        devices=(0,),
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B-INT4",
    # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#recommended-sampling-settings
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    preparation_capabilities=_PREPARATION_CAPABILITIES,
    inspect_replacement=inspect_replacement,
    checkpoints=(
        Checkpoint(
            alias="muse-glimmer-1.5-30b-int4",
            repository="meta-models/Muse-Glimmer-1.5-30B-INT4",
            revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_INT4_STORED_BYTES,
            draft_bytes=0,
            device_bytes=_INT4_TEXT_BYTES,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            served_model_name="Muse-Glimmer-1.5-30B-INT4",
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-nvfp4",
            repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_NVFP4_STORED_BYTES,
            draft_bytes=0,
            device_bytes=_NVFP4_TEXT_BYTES,
            expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
            served_model_name="Muse-Glimmer-1.5-30B-NVFP4",
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=2048,
    ),
    ranks=_BF16_RANKS,
    plain_ranks=_BF16_RANKS,
)
