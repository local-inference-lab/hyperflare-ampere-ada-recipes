# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline Mistral 5 EXL3 MUL1 checkpoint byte estimation and metadata helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

_SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_BF16_EMBED_KEY = "model.language_model.embed_tokens.weight"
_DEFAULT_VOCAB_SIZE = 262_144
_DEFAULT_HIDDEN_SIZE = 3_072


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return isinstance(quant, Mapping) and str(quant.get("quant_method", "")).strip().lower() == "exl3"


@dataclass(frozen=True)
class Mistral5EXL3Bytes:
    """Resident byte breakdown parsed or estimated from a Hugging Face NemoChonk EXL3 checkpoint.

    ``embed_host_bytes`` tracks an uncompressed ``model.language_model.embed_tokens.weight``
    table placed in pinned host memory (``mapped_host``) rather than GPU VRAM. Checkpoints
    with 4-bit EXL3 GPU embeddings (``embed_tokens.trellis`` and ``embed_tokens.signs``)
    retain those tensors inside ``backbone_bytes`` and set ``embed_host_bytes`` to zero.
    """

    backbone_bytes: int
    draft_bytes: int
    vision_bytes: int
    total_stored_bytes: int
    embed_host_bytes: int = 0

    @property
    def device_bytes(self) -> int:
        return self.backbone_bytes + self.draft_bytes

    @property
    def mapped_host_bytes(self) -> int:
        return self.embed_host_bytes


def _estimate_bf16_embed_bytes_from_config(raw_config: Mapping[str, Any] | None) -> int:
    text = raw_config.get("text_config", raw_config) if isinstance(raw_config, Mapping) else None
    vocab = text.get("vocab_size", _DEFAULT_VOCAB_SIZE) if isinstance(text, Mapping) else _DEFAULT_VOCAB_SIZE
    hidden = text.get("hidden_size", _DEFAULT_HIDDEN_SIZE) if isinstance(text, Mapping) else _DEFAULT_HIDDEN_SIZE
    if not isinstance(vocab, int) or isinstance(vocab, bool) or vocab <= 0:
        vocab = _DEFAULT_VOCAB_SIZE
    if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden <= 0:
        hidden = _DEFAULT_HIDDEN_SIZE
    return vocab * hidden * 2


def _estimate_vision_bytes_from_config(raw_config: Mapping[str, Any]) -> int | None:
    vision = raw_config.get("vision_config")
    text = raw_config.get("text_config")
    if not isinstance(vision, Mapping):
        return None
    v_layers = vision.get("num_hidden_layers")
    v_hidden = vision.get("hidden_size")
    v_inter = vision.get("intermediate_size")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (v_layers, v_hidden, v_inter)):
        return None
    quant = raw_config.get("quantization_config")
    bits = 6.0
    if isinstance(quant, Mapping):
        raw_bits = quant.get("vision_bits", quant.get("bits", 6.0))
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            bits = float(raw_bits)
    # Pixtral block: 4 * H^2 (Q/K/V/O) + 3 * H * I (SwiGLU W1/W2/W3), plus patch conv and VLM adapter.
    block_params = 4 * v_hidden * v_hidden + 3 * v_hidden * v_inter
    text_hidden = text.get("hidden_size", _DEFAULT_HIDDEN_SIZE) if isinstance(text, Mapping) else _DEFAULT_HIDDEN_SIZE
    if not isinstance(text_hidden, int) or isinstance(text_hidden, bool) or text_hidden <= 0:
        text_hidden = _DEFAULT_HIDDEN_SIZE
    merge = raw_config.get("spatial_merge_size", 2)
    if not isinstance(merge, int) or isinstance(merge, bool) or merge <= 0:
        merge = 2
    adapter_params = (merge * merge * v_hidden) * text_hidden + text_hidden * text_hidden
    total_params = v_layers * block_params + adapter_params
    return int(round(total_params * (bits / 8.0) * 1.05))


def _estimate_draft_bytes_from_config(raw_config: Mapping[str, Any]) -> int | None:
    text = raw_config.get("text_config", raw_config)
    if not isinstance(text, Mapping):
        return None
    mtp_layers = text.get("mtp_num_hidden_layers")
    if not isinstance(mtp_layers, int) or isinstance(mtp_layers, bool) or mtp_layers <= 0:
        return 0
    hidden = text.get("hidden_size")
    num_experts = text.get("moe_num_experts")
    latent = text.get("moe_expert_latent_dim")
    expert_hidden = text.get("moe_expert_hidden_dim")
    if not all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0
        for v in (hidden, num_experts, latent, expert_hidden)
    ):
        return None
    quant = raw_config.get("quantization_config")
    bits = 2.0
    if isinstance(quant, Mapping):
        raw_bits = quant.get("mtp_bits", quant.get("bits", 2.0))
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            bits = float(raw_bits)
    # Routed experts (2 * E * latent * expert_hidden) + dense attention/shared/fc projections.
    routed_params = 2 * num_experts * latent * expert_hidden
    shared_hidden = text.get("intermediate_size", 4 * hidden)
    if not isinstance(shared_hidden, int) or isinstance(shared_hidden, bool) or shared_hidden <= 0:
        shared_hidden = 4 * hidden
    dense_params = 2 * hidden * hidden + 2 * hidden * shared_hidden + 2 * hidden * latent
    return int(round(mtp_layers * (routed_params + dense_params) * (bits / 8.0) * 1.03))


def estimate_mistral5_exl3_bytes(
    snapshot_dir: Path,
    *,
    raw_config: Mapping[str, Any] | None = None,
) -> Mistral5EXL3Bytes:
    """Compute exact or metadata-only byte breakdown for a Hugging Face NemoChonk EXL3 checkpoint.

    When all referenced safetensors shards exist under ``snapshot_dir``, parses exact
    tensor byte counts from each shard header. During metadata-only Hub resolution
    (where only ``config.json`` and ``model.safetensors.index.json`` are present),
    estimates the breakdown from ``metadata.total_size``, ``weight_map`` prefixes,
    and ``config.json`` geometry without requiring shard files on disk.
    """
    index_path = snapshot_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"{snapshot_dir}: missing model.safetensors.index.json for EXL3 checkpoint")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index, Mapping):
        raise ValueError(f"{snapshot_dir}: model.safetensors.index.json must contain a JSON object")
    weight_map = index.get("weight_map")
    shards = sorted(set(weight_map.values())) if isinstance(weight_map, Mapping) and weight_map else []

    if shards and all((snapshot_dir / shard).is_file() for shard in shards):
        backbone_bytes = 0
        draft_bytes = 0
        vision_bytes = 0
        embed_host_bytes = 0
        total_stored = 0
        for shard in shards:
            shard_path = snapshot_dir / shard
            with shard_path.open("rb") as handle:
                hdr_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(hdr_len))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                itemsize = _SAFETENSORS_DTYPE_SIZES.get(meta["dtype"], 2)
                numel = 1
                for dim in meta["shape"]:
                    numel *= int(dim)
                nbytes = numel * itemsize
                total_stored += nbytes
                if name.endswith(".mul1"):
                    continue
                if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                    vision_bytes += nbytes
                elif name.startswith("mtp."):
                    draft_bytes += nbytes
                elif name == _BF16_EMBED_KEY:
                    embed_host_bytes += nbytes
                else:
                    backbone_bytes += nbytes
        return Mistral5EXL3Bytes(
            backbone_bytes=backbone_bytes,
            draft_bytes=draft_bytes,
            vision_bytes=vision_bytes,
            total_stored_bytes=total_stored,
            embed_host_bytes=embed_host_bytes,
        )

    # Metadata-only fallback for uncached Hub resolution before safetensors shards are fetched.
    meta = index.get("metadata")
    total_size = meta.get("total_size") if isinstance(meta, Mapping) else None
    if not isinstance(total_size, int) or isinstance(total_size, bool) or total_size <= 0:
        raise ValueError(
            f"{snapshot_dir}: safetensors shards are not locally present and "
            "model.safetensors.index.json lacks a valid metadata.total_size"
        )
    if raw_config is None:
        config_path = snapshot_dir / "config.json"
        if config_path.is_file():
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                raw_config = loaded

    if isinstance(weight_map, Mapping) and weight_map:
        has_mtp = any(isinstance(k, str) and k.startswith("mtp.") for k in weight_map)
        has_vision = any(
            isinstance(k, str) and k.startswith(("model.vision_tower.", "model.multi_modal_projector."))
            for k in weight_map
        )
        has_bf16_embed = _BF16_EMBED_KEY in weight_map
    elif raw_config is not None:
        text = raw_config.get("text_config", raw_config)
        has_mtp = isinstance(text, Mapping) and bool(text.get("mtp_num_hidden_layers"))
        has_vision = raw_config.get("vision_config") is not None
        has_bf16_embed = False
    else:
        has_mtp = False
        has_vision = False
        has_bf16_embed = False

    vision_bytes = 0
    if has_vision:
        est_vision = None if raw_config is None else _estimate_vision_bytes_from_config(raw_config)
        vision_bytes = est_vision if est_vision is not None else min(total_size // 10, 1_350_000_000)

    draft_bytes = 0
    if has_mtp:
        est_draft = None if raw_config is None else _estimate_draft_bytes_from_config(raw_config)
        draft_bytes = est_draft if est_draft is not None else max(1, total_size // 28)

    embed_host_bytes = _estimate_bf16_embed_bytes_from_config(raw_config) if has_bf16_embed else 0

    if vision_bytes + draft_bytes + embed_host_bytes > total_size:
        vision_bytes = min(vision_bytes, total_size)
        draft_bytes = min(draft_bytes, total_size - vision_bytes)
        embed_host_bytes = min(embed_host_bytes, total_size - vision_bytes - draft_bytes)
    backbone_bytes = total_size - vision_bytes - draft_bytes - embed_host_bytes
    return Mistral5EXL3Bytes(
        backbone_bytes=backbone_bytes,
        draft_bytes=draft_bytes,
        vision_bytes=vision_bytes,
        total_stored_bytes=total_size,
        embed_host_bytes=embed_host_bytes,
    )


__all__ = [
    "Mistral5EXL3Bytes",
    "estimate_mistral5_exl3_bytes",
    "is_exl3_quantization",
]
