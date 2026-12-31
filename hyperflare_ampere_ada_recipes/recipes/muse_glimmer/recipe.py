# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline recipe declaration, checkpoints, and memory costs for Muse Glimmer 1.5 30B on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters, SpeculationParameters
from ignition.planning import ENGINE_CAPABILITIES
from ignition.preparation.bootstrap import common_preparation_kwargs
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

from hyperflare_ampere_ada_recipes.components.capabilities import AMPERE_ADA_CAPABILITIES
from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
from hyperflare_ampere_ada_recipes.parameters import KvCacheDtypeParameters
from .config import ModelConfig, PAGE_TOKENS, PREFIX
from .draft_config import (
    DEFAULT_DRAFT_BYTES,
    DEFAULT_DRAFT_CONTEXT_BYTES,
    DEFAULT_DRAFT_REPOSITORY,
    DEFAULT_DRAFT_REVISION,
    DRAFT_ALLOW_PATTERNS,
    DraftConfig,
    _DEFAULT_DRAFT_CONFIG,
    _DEFAULT_TARGET_VOCABULARY,
    _draft_tensor_metadata,
    _with_exl3_header_bits,
    has_draft_checkpoint_files,
)

# Unquantized BF16 [202048, 6656] embedding table byte footprint.
_EMBEDDING_BF16_BYTES = 202_048 * 6_656 * 2

# Cap reserved device headroom and offload BF16 embeddings on discrete GPUs with <= 36 GiB VRAM.
_LOW_VRAM_HEADROOM_MAX_BYTES = 36 << 30
_LOW_VRAM_HEADROOM_BYTES = 384 << 20

# Official Meta QAD INT4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4, shards 1-3 = LM).
_INT4_TEXT_BYTES = 14_364_880_008
_INT4_STORED_BYTES = 16_020_236_592
# Delta from packed INT4 (gs=256 + FP16 scale/offset) to resident BF16 [202048, 6656] lookup table.
_INT4_EMBEDDING_EXPANSION = _EMBEDDING_BF16_BYTES - (202048 * (6656 // 2) + 2 * 202048 * (6656 // 256) * 2)

# Official Meta QAD NVFP4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4, shards 1-4 = LM).
_NVFP4_TEXT_BYTES = 15_670_316_280
_NVFP4_STORED_BYTES = 17_401_429_896
_NVFP4_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4

# Community EXL3 MUL1 2.60bpw QAD checkpoint (BF16 embed_tokens offloaded to pinned host RAM on <= 36 GiB GPUs).
_EXL3_260_REPO = "WynnD/Muse-Glimmer-1.5-30B-exl3-2.60bpw-QAD"
_EXL3_260_REVISION = "6213d62e6a6349e5a9e89687d62652e5c12924f7"
_EXL3_260_SERVED_NAME = "Muse-Glimmer-1.5-30B-exl3-2.60bpw-QAD"
_EXL3_260_STORED_BYTES = 12_765_421_120
_EXL3_260_DEVICE_BYTES = 8_625_330_564
_EXL3_260_MAPPED_HOST_BYTES = _EMBEDDING_BF16_BYTES

# BF16 base rank costs. World 2 gives each rank one of the two KV heads;
# the corresponding FP8 figures are 30 MiB rows/425,984 B pages with speculation
# and 20 MiB rows/425,984 B pages without it. These are KV geometry, not
# weight-format dependent costs.
_BF16_RANKS = MappingProxyType({
    1: RankCosts(80 << 20, 1_703_936, 2 << 30),
    2: RankCosts(40 << 20, 851_968, 5 << 30),
})
_DFLASH_BF16_RANKS = MappingProxyType({
    1: RankCosts(100 << 20, 1_703_936, 2 << 30),
    2: RankCosts(50 << 20, 851_968, 5 << 30),
})
_SINGLE_BF16_RANKS = MappingProxyType({1: _BF16_RANKS[1]})
_SINGLE_DFLASH_BF16_RANKS = MappingProxyType({1: _DFLASH_BF16_RANKS[1]})
_BF16_TO_FP8_COSTS = {
    (80 << 20, 1_703_936): (40 << 20, 851_968),
    (100 << 20, 1_703_936): (60 << 20, 851_968),
    (40 << 20, 851_968): (20 << 20, 425_984),
    (50 << 20, 851_968): (30 << 20, 425_984),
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


# Supported dense EXL3 bitrates, kept local to preserve offline imports.
_EXL3_DENSE_BITS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
# Worst-case dense rate used when lm_head metadata is absent or invalid.
_EXL3_MAX_DENSE_BITS = 6


@dataclass(frozen=True)
class MuseGlimmerCheckpoint(Checkpoint):
    """Checkpoint declaration with draft geometry and loading costs for planning.

    ``draft_bytes`` is one stored draft payload and ``draft_context_bytes`` is
    the no-shard context K/V duplicate. ``draft_config`` retains the validated
    assistant geometry for shard-aware TP2 accounting. The two sentinel totals
    account for EXL3 MUL1 metadata read by the primary and duplicate context
    loads; they are zero for INT4 drafts.
    """

    draft_context_bytes: int = 0
    draft_config: DraftConfig | None = None
    draft_sentinel_bytes: int = 0
    draft_context_sentinel_bytes: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.draft_context_bytes < 0:
            raise ValueError("draft_context_bytes must be nonnegative")
        if self.draft_bytes == 0 and self.draft_context_bytes != 0:
            raise ValueError("draft_context_bytes requires draft_bytes")
        if self.draft_sentinel_bytes < 0 or self.draft_context_sentinel_bytes < 0:
            raise ValueError("draft sentinel byte counts must be nonnegative")


@dataclass(frozen=True)
class EXL3Checkpoint(MuseGlimmerCheckpoint):
    """EXL3 checkpoint declaration carrying the head bitrate needed by TP2 planning."""

    head_bits: int | float = 5


def _muse_glimmer_checkpoint(checkpoint: Checkpoint) -> MuseGlimmerCheckpoint:
    """Return ``checkpoint`` with Muse Glimmer draft-accounting fields."""
    if isinstance(checkpoint, MuseGlimmerCheckpoint):
        return checkpoint
    values = {field.name: getattr(checkpoint, field.name) for field in fields(Checkpoint)}
    return MuseGlimmerCheckpoint(**values)


def _is_exl3_checkpoint(checkpoint: Checkpoint | None) -> bool:
    """True for inspected EXL3 checkpoints and for declared checkpoints named EXL3."""
    if checkpoint is None:
        return False
    if isinstance(checkpoint, EXL3Checkpoint):
        return True
    return "exl3" in checkpoint.alias.lower() or "exl3" in checkpoint.repository.lower()


def _exl3_checkpoint_with_head_bits(checkpoint: Checkpoint, head_bits: int | float) -> EXL3Checkpoint:
    source = _muse_glimmer_checkpoint(checkpoint)
    values = {field.name: getattr(source, field.name) for field in fields(MuseGlimmerCheckpoint)}
    return EXL3Checkpoint(**values, head_bits=head_bits)


def _shard_aware_draft_bytes(checkpoint: Checkpoint | None) -> int:
    """Return one TP2 rank's draft payload and duplicate context K/V bytes."""
    config = getattr(checkpoint, "draft_config", None) or _DEFAULT_DRAFT_CONFIG
    shard = TensorParallelShard(0, 2)
    vocabulary = int(config.raw.get("vocab_size", _DEFAULT_TARGET_VOCABULARY))
    if config.weights_format == "int4":
        payload = config.int4_payload_bytes(vocabulary, shard)
        context = config.context_kv_bytes(shard)
        return payload + context
    if config.weights_format == "exl3":
        payload = config.exl3_payload_bytes(vocabulary, shard)
        context = config.context_kv_bytes(shard)
        sentinel_bytes = getattr(checkpoint, "draft_sentinel_bytes", 0)
        context_sentinel_bytes = getattr(checkpoint, "draft_context_sentinel_bytes", 0)
        return payload + sentinel_bytes + context + context_sentinel_bytes
    raise UsageError("Muse-Glimmer TP2 speculation requires INT4 or EXL3 draft weights")


def _exl3_checkpoint_head_bits(metadata: Path) -> int | float:
    """Return a supported dense head bitrate or the worst-case fallback."""
    quant_path = metadata / "quantization_config.json"
    if quant_path.is_file():
        quant_raw = json.loads(quant_path.read_text(encoding="utf-8"))
        tensor_storage = quant_raw.get("tensor_storage")
        if isinstance(tensor_storage, dict):
            head = tensor_storage.get("lm_head")
            if isinstance(head, dict):
                bits = head.get("bits_per_weight")
                if isinstance(bits, (int, float)) and not isinstance(bits, bool):
                    value = float(bits)
                    if math.isfinite(value) and value in _EXL3_DENSE_BITS:
                        return bits
    return _EXL3_MAX_DENSE_BITS


def _exl3_tp2_replicated_weight_bytes(head_bits: int | float | None = None) -> int:
    """Derive the per-rank TP2 allowance beyond Ignition's even weight split.

    The checkpoint head is padded to 128 rows. Each TP2 rank instead owns a
    128-aligned padded partition, so its trellis and output scales include a
    tail beyond the planner's even share. Norms and one scale axis per dense
    projection replicate, as do the MUL1 sentinels and input scales.
    """
    bits = float(_EXL3_MAX_DENSE_BITS if head_bits is None else head_bits)
    hidden = 6656
    layers = 52
    vocabulary = 202048
    checkpoint_head_rows = -(-vocabulary // 128) * 128
    local_head_rows = -(-vocabulary // (2 * 128)) * 128
    tail_rows = local_head_rows - checkpoint_head_rows // 2

    replicated_norms = (4 * layers + 1) * hidden
    replicated_scales = layers * 8 * hidden
    mul1_sentinels = (8 * layers + 1) * 2
    padded_head_trellis = round(tail_rows * hidden * bits / 8)
    padded_head_scales = tail_rows * 2
    replicated_suh = hidden
    return sum(
        (
            replicated_norms,
            replicated_scales,
            mul1_sentinels,
            padded_head_trellis,
            padded_head_scales,
            replicated_suh,
        )
    )


def _inspect_exl3_byte_sizes(metadata: Path, cfg: ModelConfig) -> tuple[int, int, int]:
    """Compute (stored_bytes, device_bytes_without_embed, mapped_host_bytes) offline for an EXL3 checkpoint."""
    embed_key = PREFIX + ".embed_tokens.weight"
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
                text_bytes = 0
                embed_bytes = 0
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
                            text_bytes += nbytes
                        if name == embed_key:
                            embed_bytes += nbytes
                if text_bytes > 0:
                    mapped = embed_bytes or _EMBEDDING_BF16_BYTES
                    return stored_bytes, max(0, text_bytes - embed_bytes), mapped

    single_shard = metadata / "model.safetensors"
    if single_shard.is_file():
        with single_shard.open("rb") as handle:
            header_len_raw = handle.read(8)
            if len(header_len_raw) != 8:
                raise UsageError(f"truncated safetensors header in {single_shard.name}")
            (header_len,) = struct.unpack("<Q", header_len_raw)
            header = json.loads(handle.read(header_len).decode("utf-8"))
        stored_bytes = 0
        text_bytes = 0
        embed_bytes = 0
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            offsets = entry["data_offsets"]
            nbytes = int(offsets[1]) - int(offsets[0])
            stored_bytes += nbytes
            if _is_text_tensor_name(name):
                text_bytes += nbytes
            if name == embed_key:
                embed_bytes += nbytes
        if text_bytes > 0:
            mapped = embed_bytes or _EMBEDDING_BF16_BYTES
            return stored_bytes, max(0, text_bytes - embed_bytes), mapped

    quant_path = metadata / "quantization_config.json"
    if quant_path.is_file():
        quant_raw = json.loads(quant_path.read_text(encoding="utf-8"))
        tensor_storage = quant_raw.get("tensor_storage")
        if isinstance(tensor_storage, dict) and tensor_storage:
            stored_from_qc = 0
            text_bytes = 0
            embed_bytes = 0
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
                        text_bytes += nbytes
                    if name == embed_key:
                        embed_bytes += nbytes
            if text_bytes > 0:
                index_total = 0
                if isinstance(index_data, dict):
                    meta_obj = index_data.get("metadata")
                    if isinstance(meta_obj, dict) and isinstance(meta_obj.get("total_size"), int):
                        index_total = int(meta_obj["total_size"])
                stored_bytes = max(stored_from_qc, index_total, text_bytes)
                mapped = embed_bytes or _EMBEDDING_BF16_BYTES
                return stored_bytes, max(0, text_bytes - embed_bytes), mapped

    # Deterministic fallback when only config.json metadata is available.
    bits = float(cfg.quantization.get("bits", 2.6))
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
        4 * hidden * 2
        + _exl3_linear_bytes(hidden, q_dim, bits)
        + _exl3_linear_bytes(hidden, kv_dim, bits)
        + _exl3_linear_bytes(hidden, kv_dim, bits)
        + _exl3_linear_bytes(hidden, q_dim, bits)
        + _exl3_linear_bytes(q_dim, hidden, bits)
        + _exl3_linear_bytes(hidden, intermediate, bits)
        + _exl3_linear_bytes(hidden, intermediate, bits)
        + _exl3_linear_bytes(intermediate, hidden, bits)
    )
    device_without_embed = hidden * 2 + _exl3_linear_bytes(hidden, padded_vocab, head_bits) + cfg.layers * per_layer
    stored = device_without_embed + _EMBEDDING_BF16_BYTES
    return stored, device_without_embed, _EMBEDDING_BF16_BYTES


def _replacement_served_name(metadata: Path, replacement: Checkpoint) -> str:
    """Derive the API served model name for an unregistered EXL3 replacement checkpoint."""
    repo = getattr(replacement, "repository", "").strip().rstrip("/\\")
    if repo:
        candidate = repo.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if candidate and candidate not in {".", ".."}:
            return candidate
    if metadata.name and metadata.name not in {".", ".."}:
        return metadata.name
    return replacement.served_model_name or "Muse-Glimmer-1.5-30B-EXL3"


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse Glimmer 1.5 30B language-model serving on Ampere/Ada."""

    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="fp8",
        supported_dtypes=("bf16", "fp8"),
        fp8_rank_costs_fn=_glimmer_fp8_rank_costs,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        world_size = context.world_size
        if _is_exl3_checkpoint(context.checkpoint):
            if world_size is not None and world_size not in (1, 2):
                raise UsageError(
                    "Muse-Glimmer EXL3 checkpoints support TP=1 or TP=2 (world_size=1 or 2)"
                )
        elif world_size is not None and world_size > 1:
            raise UsageError(
                "Muse Glimmer on Ampere/Ada supports TP=1 only; "
                f"got --tensor-parallel {world_size}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        """Add TP2 target replication and per-rank speculative draft costs.

        World-size-one and draft-free plans retain their existing accounting.
        Bootstrap forwards a TP2 draft shard to ``DraftWeights.load``. Normal local
        TP2 planning accepts speculation; two-host TP2 remains rejected. TP2
        speculative planning requires INT4 or EXL3 draft weights; BF16 and NVFP4
        drafts are rejected at two GPUs. At world size two, the draft payload and
        duplicate context K/V load use the same shard-aware geometry as
        ``DraftWeights.load``.
        """
        speculative_base = weights_bytes
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if context.world_size == 2 and _is_exl3_checkpoint(context.checkpoint):
            head_bits = getattr(context.checkpoint, "head_bits", None)
            weights_bytes += _exl3_tp2_replicated_weight_bytes(head_bits)
        parameters = context.root if context.root is not None else context.defaults
        if parameters is not None and parameters.speculation is not None:
            world_size = context.world_size or 1
            draft_bytes = getattr(context.checkpoint, "draft_bytes", 0)
            context_bytes = getattr(context.checkpoint, "draft_context_bytes", 0)
            if world_size == 2:
                shard_draft_bytes = _shard_aware_draft_bytes(context.checkpoint)
                if context.recipe is not None and context.checkpoint is not None:
                    # Replace the draft share in the speculative base with the
                    # exact payload and context load for one rank.
                    draft_free_base = context.recipe.base_weights_bytes(
                        context.checkpoint, world_size, None
                    )
                    draft_adjustment = shard_draft_bytes + draft_free_base - speculative_base
                else:
                    # Direct hook calls without a recipe start with the floor
                    # draft share; replace that share with the shard total.
                    draft_adjustment = shard_draft_bytes - draft_bytes // world_size
                weights_bytes += draft_adjustment
            else:
                if context.recipe is not None and context.checkpoint is not None:
                    # Subtract the draft share already present in the speculative
                    # base, then restore the complete whole-loader payload. This
                    # avoids a floor-share undercount for odd byte totals.
                    draft_free_base = context.recipe.base_weights_bytes(
                        context.checkpoint, world_size, None
                    )
                    draft_adjustment = draft_bytes + draft_free_base - speculative_base
                else:
                    # A missing recipe cannot provide the draft-free base. Keep the
                    # one-rank adjustment unchanged and use a conservative ceiling
                    # share for multi-rank direct calls.
                    draft_adjustment = (
                        0
                        if world_size == 1
                        else -(-draft_bytes * (world_size - 1) // world_size)
                    )
                weights_bytes += context_bytes + draft_adjustment
        return weights_bytes

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if (
            context.world_size == 1
            and context.gpus
            and all(not gpu.integrated for gpu in context.gpus)
            and min(gpu.total_bytes for gpu in context.gpus) <= _LOW_VRAM_HEADROOM_MAX_BYTES
        ):
            headroom_bytes = min(headroom_bytes, _LOW_VRAM_HEADROOM_BYTES)
        return super().adjust_headroom_bytes(headroom_bytes, context)


def _inspect_embedded_draft_accounting(
    metadata_dir: Path, cfg: ModelConfig
) -> tuple[int, int]:
    """Return one stored draft payload and its no-shard context cost.

    INT4 drafts load each layer's context K and V projections a second time;
    the no-shard EXL3 path loads them once. ``DraftConfig.context_kv_bytes``
    also describes the second, shard-aware EXL3 copy for a TP2 rank. This
    inspection retains the no-shard cost; TP2 planning uses the shard-aware form.
    """
    assistant_dir = metadata_dir / "assistant"
    if not has_draft_checkpoint_files(assistant_dir):
        return DEFAULT_DRAFT_BYTES, DEFAULT_DRAFT_CONTEXT_BYTES
    try:
        manifest = inspect_indexed_checkpoint(assistant_dir)
        draft_cfg = DraftConfig.load(assistant_dir, cfg)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UsageError(f"invalid embedded assistant checkpoint: {exc}") from exc
    if not manifest.tensors:
        raise UsageError("embedded assistant checkpoint has no tensors")
    actual = manifest.tensors
    try:
        expected, optional = _draft_tensor_metadata(draft_cfg, cfg.vocabulary, actual)
        missing = sorted(expected.keys() - actual.keys())
        unexpected = sorted(actual.keys() - expected.keys() - optional.keys())
        if missing or unexpected:
            raise UsageError(
                "embedded assistant tensor metadata does not match the loader; "
                f"missing={missing[:3]}, unexpected={unexpected[:3]}"
            )
        for name, (shape, dtypes) in {**expected, **optional}.items():
            if name not in actual:
                continue
            tensor = actual[name]
            scalar_like = name.endswith(".weight_scale_2") or name.endswith(".mul1")
            shape_matches = (
                math.prod(tensor.shape) == 1 if scalar_like else tensor.shape == shape
            )
            if not shape_matches or tensor.dtype not in dtypes:
                raise UsageError(
                    f"embedded assistant tensor metadata mismatch for {name}: "
                    f"expected shape={shape}, dtype in {dtypes}; "
                    f"got shape={tensor.shape}, dtype={tensor.dtype}"
                )
        draft_cfg = _with_exl3_header_bits(draft_cfg, actual)
    except UsageError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise UsageError(
            f"embedded assistant tensor metadata does not match the loader: {exc}"
        ) from exc
    total = sum(tensor.nbytes for tensor in manifest.tensors.values())
    if total <= 0:
        raise UsageError("embedded assistant checkpoint has an empty payload")
    return total, draft_cfg.context_kv_bytes()


def _inspect_embedded_draft_details(
    metadata_dir: Path, cfg: ModelConfig
) -> tuple[int, int, DraftConfig, int, int]:
    """Return byte totals, validated draft geometry, and EXL3 sentinel totals."""
    draft_bytes, context_bytes = _inspect_embedded_draft_accounting(metadata_dir, cfg)
    assistant_dir = metadata_dir / "assistant"
    if not has_draft_checkpoint_files(assistant_dir):
        return draft_bytes, context_bytes, _DEFAULT_DRAFT_CONFIG, 0, 0
    draft_cfg = DraftConfig.load(assistant_dir, cfg)
    manifest = inspect_indexed_checkpoint(assistant_dir)
    draft_cfg = _with_exl3_header_bits(draft_cfg, manifest.tensors)
    sentinel_bytes = 0
    context_sentinel_bytes = 0
    if draft_cfg.weights_format == "exl3":
        sentinel_bytes = sum(
            tensor.nbytes
            for name, tensor in manifest.tensors.items()
            if name.endswith(".mul1")
        )
        context_names = {
            f"layers.{layer}.self_attn.{kind}_proj.mul1"
            for layer in range(draft_cfg.layers)
            for kind in ("k", "v")
        }
        context_sentinel_bytes = sum(
            tensor.nbytes
            for name, tensor in manifest.tensors.items()
            if name in context_names
        )
    return (
        draft_bytes,
        context_bytes,
        draft_cfg,
        sentinel_bytes,
        context_sentinel_bytes,
    )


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
    replacement = _muse_glimmer_checkpoint(replacement)
    (
        draft_bytes,
        draft_context_bytes,
        draft_config,
        draft_sentinel_bytes,
        draft_context_sentinel_bytes,
    ) = _inspect_embedded_draft_details(metadata_dir, cfg)
    if cfg.weights_format == "int4":
        return replace(
            replacement,
            stored_bytes=_INT4_STORED_BYTES,
            device_bytes=_INT4_TEXT_BYTES + draft_bytes,
            mapped_host_bytes=0,
            draft_bytes=draft_bytes,
            draft_context_bytes=draft_context_bytes,
            draft_config=draft_config,
            draft_sentinel_bytes=draft_sentinel_bytes,
            draft_context_sentinel_bytes=draft_context_sentinel_bytes,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            ranks=_SINGLE_DFLASH_BF16_RANKS,
            plain_ranks=_SINGLE_BF16_RANKS,
        )
    if cfg.weights_format == "exl3":
        stored_bytes, device_bytes, mapped_host_bytes = _inspect_exl3_byte_sizes(metadata_dir, cfg)
        max_pos = cfg.text.get("max_position_embeddings")
        ckpt_context = (
            min(1_048_576, (int(max_pos) // PAGE_TOKENS) * PAGE_TOKENS)
            if type(max_pos) is int and max_pos >= PAGE_TOKENS
            else 1_048_576
        )
        inspected = replace(
            replacement,
            stored_bytes=stored_bytes,
            device_bytes=device_bytes + draft_bytes,
            mapped_host_bytes=mapped_host_bytes,
            draft_bytes=draft_bytes,
            draft_context_bytes=draft_context_bytes,
            draft_config=draft_config,
            draft_sentinel_bytes=draft_sentinel_bytes,
            draft_context_sentinel_bytes=draft_context_sentinel_bytes,
            expansion_bytes=0,
            context=ckpt_context,
            ranks=_DFLASH_BF16_RANKS,
            plain_ranks=_BF16_RANKS,
            served_model_name=_replacement_served_name(metadata_dir, replacement),
        )
        return _exl3_checkpoint_with_head_bits(
            inspected, _exl3_checkpoint_head_bits(metadata_dir)
        )
    return replace(
        replacement,
        stored_bytes=_NVFP4_STORED_BYTES,
        device_bytes=_NVFP4_TEXT_BYTES + draft_bytes,
        mapped_host_bytes=0,
        draft_bytes=draft_bytes,
        draft_context_bytes=draft_context_bytes,
        draft_config=draft_config,
        draft_sentinel_bytes=draft_sentinel_bytes,
        draft_context_sentinel_bytes=draft_context_sentinel_bytes,
        expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
        ranks=_SINGLE_DFLASH_BF16_RANKS,
        plain_ranks=_SINGLE_BF16_RANKS,
    )


def _resolve_draft_snapshot(snapshot: Path, plan) -> Path | None:
    """Resolve embedded or Hub-downloaded DFlash2 assistant checkpoint when speculation is active."""
    if getattr(plan, "speculation", None) is None:
        return None
    embedded = Path(snapshot) / "assistant"
    if has_draft_checkpoint_files(embedded):
        return embedded
    import huggingface_hub

    downloaded = huggingface_hub.snapshot_download(
        DEFAULT_DRAFT_REPOSITORY,
        revision=DEFAULT_DRAFT_REVISION,
        cache_dir=getattr(plan, "hub_cache", None),
        allow_patterns=list(DRAFT_ALLOW_PATTERNS),
    )
    return Path(downloaded)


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
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.world_size not in (1, 2):
        raise ValueError("Muse Glimmer supports TP=1 or TP=2")
    if ranks is not None:
        raise UsageError("two-host TP2 is not supported by this recipe")
    draft_snapshot = _resolve_draft_snapshot(Path(snapshot), plan)
    config = PreparationConfig(
        devices=(
            tuple(gpu.index for gpu in plan.gpus)
            if ranks is None and hasattr(plan, "gpus")
            else tuple(range(plan.world_size))
        ),
        hosts=None,
        draft_snapshot=draft_snapshot,
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    if plan.world_size == 1:
        return prepare_rank(
            snapshot,
            config,
            rank=0,
            group=None,
            progress=progress,
            core_storage=core_storage,
        )
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B-INT4",
    mapped_host_name="BF16 embeddings",
    # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#recommended-sampling-settings
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    preparation_capabilities=_PREPARATION_CAPABILITIES,
    inspect_replacement=inspect_replacement,
    checkpoints=(
        MuseGlimmerCheckpoint(
            alias="muse-glimmer-1.5-30b-int4",
            repository="meta-models/Muse-Glimmer-1.5-30B-INT4",
            revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_INT4_STORED_BYTES,
            draft_bytes=DEFAULT_DRAFT_BYTES,
            draft_context_bytes=DEFAULT_DRAFT_CONTEXT_BYTES,
            device_bytes=_INT4_TEXT_BYTES + DEFAULT_DRAFT_BYTES,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            ranks=_SINGLE_DFLASH_BF16_RANKS,
            plain_ranks=_SINGLE_BF16_RANKS,
            served_model_name="Muse-Glimmer-1.5-30B-INT4",
        ),
        MuseGlimmerCheckpoint(
            alias="muse-glimmer-1.5-30b-nvfp4",
            repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_NVFP4_STORED_BYTES,
            draft_bytes=DEFAULT_DRAFT_BYTES,
            draft_context_bytes=DEFAULT_DRAFT_CONTEXT_BYTES,
            device_bytes=_NVFP4_TEXT_BYTES + DEFAULT_DRAFT_BYTES,
            expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
            ranks=_SINGLE_DFLASH_BF16_RANKS,
            plain_ranks=_SINGLE_BF16_RANKS,
            served_model_name="Muse-Glimmer-1.5-30B-NVFP4",
        ),
        EXL3Checkpoint(
            alias="muse-glimmer-1.5-30b-exl3",
            repository=_EXL3_260_REPO,
            revision=_EXL3_260_REVISION,
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_EXL3_260_STORED_BYTES,
            draft_bytes=DEFAULT_DRAFT_BYTES,
            draft_context_bytes=DEFAULT_DRAFT_CONTEXT_BYTES,
            device_bytes=_EXL3_260_DEVICE_BYTES + DEFAULT_DRAFT_BYTES,
            mapped_host_bytes=_EXL3_260_MAPPED_HOST_BYTES,
            expansion_bytes=0,
            ranks=_DFLASH_BF16_RANKS,
            plain_ranks=_BF16_RANKS,
            served_model_name=_EXL3_260_SERVED_NAME,
            head_bits=5,
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=1024,
        speculation=SpeculationParameters(
            method="dflash2",
            supported_methods=("dflash2",),
            draft_tokens=7,
            max_draft_tokens=15,
            packed_verification=True,
            token_capacity=64,
            graph_budget=16,
        ),
    ),
    ranks=_DFLASH_BF16_RANKS,
    plain_ranks=_BF16_RANKS,
)


def checkpoint_tensor_parallel(checkpoint: Checkpoint) -> tuple[int, ...]:
    """Return the TP sizes declared for one checkpoint."""
    return RECIPE.checkpoint_tensor_parallel(checkpoint)


def costs(world_size: int, speculation, checkpoint: Checkpoint | None):
    """Return one rank's declared costs for a checkpoint."""
    return RECIPE.costs(world_size, speculation, checkpoint)
