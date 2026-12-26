# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Safetensors loading and Humming / EXL3 weight preparation for Muse Glimmer 1.5 30B."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3LinearWeight,
    PreparedExl3Linear,
    exl3_bits_from_trellis,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    HummingLinearWeight,
    PreparedHummingLinear,
    prepare_linear,
)
from .config import ModelConfig, PREFIX

LinearWeightSpec = PreparedHummingLinear | HummingLinearWeight | PreparedExl3Linear | EXL3LinearWeight

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequantize_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    *,
    group_size: int = 256,
) -> torch.Tensor:
    """Dequantize Meta fractional_q4 packed weights to BF16 using ``(q + offset) * scale``."""
    if weight_packed.ndim != 2 or weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"fractional_q4 weight_packed must be 2D uint8, got {weight_packed.dtype} {tuple(weight_packed.shape)}"
        )
    rows, packed_cols = int(weight_packed.shape[0]), int(weight_packed.shape[1])
    cols = packed_cols * 2
    if cols % group_size != 0:
        raise ValueError(f"fractional_q4 input width {cols} must be divisible by group_size={group_size}")
    groups = cols // group_size
    if tuple(weight_scale.shape) != (rows, groups) or tuple(weight_offset.shape) != (rows, groups):
        raise ValueError(
            f"fractional_q4 scale/offset must have shape {(rows, groups)}, "
            f"got {tuple(weight_scale.shape)} and {tuple(weight_offset.shape)}"
        )
    q_even = (weight_packed & 0x0F).to(torch.float32)
    q_odd = ((weight_packed >> 4) & 0x0F).to(torch.float32)
    q = torch.stack((q_even, q_odd), dim=-1).view(rows, groups, group_size)
    deq = (q + weight_offset.float().unsqueeze(-1)) * weight_scale.float().unsqueeze(-1)
    return deq.reshape(rows, cols).to(torch.bfloat16)


def dequantize_nvfp4(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 weights (1x16 E4M3FN block scales + FP32 tensor scale) to BF16."""
    if weight.ndim != 2 or weight.dtype != torch.uint8:
        raise ValueError(f"NVFP4 weight must be 2D uint8, got {weight.dtype} {tuple(weight.shape)}")
    rows, packed_cols = int(weight.shape[0]), int(weight.shape[1])
    cols = packed_cols * 2
    if cols % 16 != 0:
        raise ValueError(f"NVFP4 input width {cols} must be divisible by 16")
    if weight_scale.dtype != torch.float8_e4m3fn or tuple(weight_scale.shape) != (rows, cols // 16):
        raise ValueError(
            f"NVFP4 weight_scale must be float8_e4m3fn {(rows, cols // 16)}, "
            f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if weight_scale_2.dtype != torch.float32 or weight_scale_2.numel() != 1:
        raise ValueError("NVFP4 weight_scale_2 must be a scalar float32 tensor")
    gain = float(weight_scale_2.item())
    if not torch.isfinite(weight_scale_2).all() or gain <= 0.0:
        raise ValueError(f"NVFP4 weight_scale_2 must be finite and positive, got {gain!r}")
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=weight.device)
    lo = lut[(weight & 0x0F).to(torch.int64)]
    hi = lut[((weight >> 4) & 0x0F).to(torch.int64)]
    deq = torch.stack((lo, hi), dim=-1).view(rows, cols // 16, 16)
    return (deq * (weight_scale.float() * gain).unsqueeze(-1)).reshape(rows, cols).to(torch.bfloat16)


def make_fractional_q4_humming_weight(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    *,
    shape_n: int,
    shape_k: int,
    group_size: int = 256,
) -> HummingLinearWeight:
    """Wrap Meta fractional_q4 tensors into a HummingLinearWeight with floating zero-points.

    Meta's ``fractional_q4`` defines ``dequant = (q + weight_offset) * weight_scale``
    with little-endian nibble packing (even column in low nibble, odd column in high
    nibble). Humming's ``uint4`` ``is_fp_zero_point=True`` mainloop computes
    ``(q - zero_point) * weight_scale`` using identical little-endian nibble packing,
    so ``zero_point = (-weight_offset).to(bfloat16)`` is exact up to BF16 rounding.
    """
    from humming.schema import HummingWeightSchema

    if shape_k % group_size != 0 or shape_k % 8 != 0:
        raise ValueError(f"fractional_q4 shape_k={shape_k} must be divisible by {group_size}")
    if weight_packed.dtype != torch.uint8 or tuple(weight_packed.shape) != (shape_n, shape_k // 2):
        raise ValueError(
            f"fractional_q4 weight_packed expected uint8 {(shape_n, shape_k // 2)}, "
            f"got {weight_packed.dtype} {tuple(weight_packed.shape)}"
        )
    groups = shape_k // group_size
    if tuple(weight_scale.shape) != (shape_n, groups) or tuple(weight_offset.shape) != (shape_n, groups):
        raise ValueError(
            f"fractional_q4 scale/offset expected {(shape_n, groups)}, "
            f"got {tuple(weight_scale.shape)} and {tuple(weight_offset.shape)}"
        )
    weight_i32 = weight_packed.contiguous().view(torch.int32)
    scale_bf16 = weight_scale.to(torch.bfloat16).contiguous()
    zero_point_bf16 = (-weight_offset.float()).to(torch.bfloat16).contiguous()
    schema = HummingWeightSchema(
        b_dtype="uint4",
        bs_dtype="bfloat16",
        weight_scale_group_size=group_size,
        has_zero_point=True,
        is_fp_zero_point=True,
    )
    return HummingLinearWeight(
        shape_n=shape_n,
        shape_k=shape_k,
        weight=weight_i32,
        weight_scale=scale_bf16,
        zero_point=zero_point_bf16,
        weight_schema=schema,
        torch_dtype=torch.bfloat16,
    )


def make_nvfp4_humming_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    shape_n: int,
    shape_k: int,
) -> HummingLinearWeight:
    """Wrap ModelOpt NVFP4 tensors into a W4A16 HummingLinearWeight for SM80/SM86/SM89."""
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    if shape_k % 16 != 0:
        raise ValueError(f"NVFP4 shape_k={shape_k} must be divisible by 16")
    if weight.dtype != torch.uint8 or tuple(weight.shape) != (shape_n, shape_k // 2):
        raise ValueError(
            f"NVFP4 weight expected uint8 {(shape_n, shape_k // 2)}, "
            f"got {weight.dtype} {tuple(weight.shape)}"
        )
    if weight_scale.dtype != torch.float8_e4m3fn or tuple(weight_scale.shape) != (shape_n, shape_k // 16):
        raise ValueError(
            f"NVFP4 weight_scale expected float8_e4m3fn {(shape_n, shape_k // 16)}, "
            f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if weight_scale_2.dtype != torch.float32 or weight_scale_2.numel() != 1:
        raise ValueError("NVFP4 weight_scale_2 must be a scalar float32 tensor")
    return HummingLinearWeight(
        shape_n=shape_n,
        shape_k=shape_k,
        weight=weight.contiguous(),
        weight_scale=weight_scale.contiguous(),
        weight_scale_2=weight_scale_2.reshape(1).contiguous(),
        weight_schema=ModeloptNvfp4WeightSchema(),
        torch_dtype=torch.bfloat16,
    )


@weight_container(
    (
        "qkv",
        "output",
        "input_norm",
        "post_attention_norm",
        "pre_feedforward_norm",
        "post_feedforward_norm",
        "mlp_gate_up",
        "mlp_down",
    )
)
@dataclass(frozen=True)
class LayerWeights:
    qkv: LinearWeightSpec | tuple[LinearWeightSpec, ...]
    output: LinearWeightSpec
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp_gate_up: LinearWeightSpec | tuple[LinearWeightSpec, ...]
    mlp_down: LinearWeightSpec


class _CheckpointReader:
    """Lazy shard reader over an IndexedCheckpoint returning CPU tensors on demand."""

    def __init__(self, manifest) -> None:
        self.manifest = manifest
        self._by_shard: dict[Path, list[str]] = defaultdict(list)
        for name, meta in manifest.tensors.items():
            self._by_shard[self._resolve_shard_path(meta)].append(name)
        self._handles: dict[Path, object] = {}

    def _resolve_shard_path(self, meta) -> Path:
        if hasattr(meta, "shard"):
            shard = Path(meta.shard)
            return shard if shard.is_absolute() else Path(self.manifest.snapshot) / shard
        return Path(meta.path)

    def __enter__(self) -> _CheckpointReader:
        from safetensors import safe_open

        for shard_path in self._by_shard:
            self._handles[shard_path] = safe_open(str(shard_path), framework="pt", device="cpu")
        return self

    def __exit__(self, *args) -> None:
        self._handles.clear()

    def has(self, name: str) -> bool:
        return name in self.manifest.tensors

    def get(self, name: str) -> torch.Tensor:
        if name not in self.manifest.tensors:
            raise ValueError(f"missing checkpoint tensor {name!r}")
        shard_path = self._resolve_shard_path(self.manifest.tensors[name])
        return self._handles[shard_path].get_tensor(name)


def _load_bf16_persistent(reader: _CheckpointReader, name: str, device: torch.device) -> torch.Tensor:
    tensor = reader.get(name).to(dtype=torch.bfloat16, device=device)
    out = persistent_copy(tensor)
    record_numeric_tensor(out)
    return out


def _allocate_embedding_storage(
    vocab: int,
    hidden: int,
    device: torch.device,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, torch.Tensor, object | None, int]:
    """Allocate persistent VRAM or mapped-host storage for the BF16 token embedding table."""
    if host_embed and device.type == "cuda":
        if core_storage is not None and hasattr(core_storage, "host_allocate"):
            region = core_storage.host_allocate("embed_tokens", (vocab, hidden), torch.bfloat16)
            return region.host_view, region.device_view, None, int(region.extent)
        alloc = MappedHostAllocation((vocab, hidden), torch.bfloat16, device, write_combined=False)
        return alloc.host_view, alloc.device_view, alloc, int(alloc.nbytes)
    out = persistent_empty((vocab, hidden), dtype=torch.bfloat16, device=device)
    return out, out, None, 0


def _load_embedding(
    config: ModelConfig,
    device: torch.device,
    dequant_chunk,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, object | None, int]:
    vocab, hidden = config.vocabulary, config.hidden
    write_view, device_view, host_owner, mapped_host_bytes = _allocate_embedding_storage(
        vocab,
        hidden,
        device,
        host_embed=host_embed,
        core_storage=core_storage,
    )
    chunk_rows = 4096
    for start in range(0, vocab, chunk_rows):
        end = min(vocab, start + chunk_rows)
        write_view[start:end].copy_(dequant_chunk(start, end))
    record_numeric_tensor(device_view)
    return device_view, host_owner, mapped_host_bytes


def _load_int4_embedding(
    reader: _CheckpointReader,
    config: ModelConfig,
    device: torch.device,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, object | None, int]:
    prefix = PREFIX + ".embed_tokens"
    packed = reader.get(f"{prefix}.weight_packed")
    scale = reader.get(f"{prefix}.weight_scale")
    offset = reader.get(f"{prefix}.weight_offset")
    return _load_embedding(
        config,
        device,
        lambda start, end: dequantize_fractional_q4(
            packed[start:end].to(device),
            scale[start:end].to(device),
            offset[start:end].to(device),
        ),
        host_embed=host_embed,
        core_storage=core_storage,
    )


def _load_nvfp4_embedding(
    reader: _CheckpointReader,
    config: ModelConfig,
    device: torch.device,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, object | None, int]:
    prefix = PREFIX + ".embed_tokens"
    weight = reader.get(f"{prefix}.weight")
    scale = reader.get(f"{prefix}.weight_scale")
    scale2 = reader.get(f"{prefix}.weight_scale_2").to(device)
    return _load_embedding(
        config,
        device,
        lambda start, end: dequantize_nvfp4(
            weight[start:end].to(device),
            scale[start:end].to(device),
            scale2,
        ),
        host_embed=host_embed,
        core_storage=core_storage,
    )


def _load_bf16_embedding(
    reader: _CheckpointReader,
    config: ModelConfig,
    device: torch.device,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, object | None, int]:
    prefix = PREFIX + ".embed_tokens"
    weight = reader.get(f"{prefix}.weight")
    expected_shape = (config.vocabulary, config.hidden)
    if tuple(weight.shape) != expected_shape:
        raise ValueError(f"{prefix}.weight expected shape {expected_shape}, got {tuple(weight.shape)}")
    return _load_embedding(
        config,
        device,
        lambda start, end: weight[start:end].to(dtype=torch.bfloat16),
        host_embed=host_embed,
        core_storage=core_storage,
    )


def _maybe_prepare_linear(
    weight: HummingLinearWeight,
    *,
    device: torch.device,
    locks: torch.Tensor | None,
) -> PreparedHummingLinear | HummingLinearWeight:
    if device.type != "cuda":
        return weight
    return prepare_linear(weight, device=device, locks=locks, warmup_tokens=0)


def _load_int4_linear(
    reader: _CheckpointReader,
    prefixes: tuple[str, ...],
    *,
    shape_k: int,
    expected_ns: tuple[int, ...],
    device: torch.device,
    locks: torch.Tensor | None = None,
) -> PreparedHummingLinear | HummingLinearWeight:
    packed_parts = []
    scale_parts = []
    offset_parts = []
    for prefix, expected_n in zip(prefixes, expected_ns, strict=True):
        packed = reader.get(f"{prefix}.weight_packed")
        scale = reader.get(f"{prefix}.weight_scale")
        offset = reader.get(f"{prefix}.weight_offset")
        if tuple(packed.shape) != (expected_n, shape_k // 2):
            raise ValueError(f"{prefix}.weight_packed: expected {(expected_n, shape_k // 2)}, got {tuple(packed.shape)}")
        packed_parts.append(packed)
        scale_parts.append(scale)
        offset_parts.append(offset)
    packed_cat = (packed_parts[0] if len(packed_parts) == 1 else torch.cat(packed_parts, dim=0)).to(device)
    scale_cat = (scale_parts[0] if len(scale_parts) == 1 else torch.cat(scale_parts, dim=0)).to(device)
    offset_cat = (offset_parts[0] if len(offset_parts) == 1 else torch.cat(offset_parts, dim=0)).to(device)
    raw = make_fractional_q4_humming_weight(
        packed_cat,
        scale_cat,
        offset_cat,
        shape_n=sum(expected_ns),
        shape_k=shape_k,
    )
    return _maybe_prepare_linear(raw, device=device, locks=locks)


def _load_nvfp4_linear(
    reader: _CheckpointReader,
    prefix: str,
    *,
    shape_n: int,
    shape_k: int,
    device: torch.device,
    locks: torch.Tensor | None = None,
) -> PreparedHummingLinear | HummingLinearWeight:
    raw = make_nvfp4_humming_weight(
        reader.get(f"{prefix}.weight").to(device),
        reader.get(f"{prefix}.weight_scale").to(device),
        reader.get(f"{prefix}.weight_scale_2").to(device),
        shape_n=shape_n,
        shape_k=shape_k,
    )
    return _maybe_prepare_linear(raw, device=device, locks=locks)


def _load_exl3_linear(
    reader: _CheckpointReader,
    prefix: str,
    *,
    shape_n: int,
    shape_k: int,
    device: torch.device,
    default_codebook: str | None = None,
) -> PreparedExl3Linear | EXL3LinearWeight:
    trellis = reader.get(f"{prefix}.trellis")
    suh = reader.get(f"{prefix}.suh")
    svh = reader.get(f"{prefix}.svh")
    has_mul1 = reader.has(f"{prefix}.mul1")
    has_mcg = reader.has(f"{prefix}.mcg")
    if not has_mul1 and not has_mcg and default_codebook is not None:
        codebook = str(default_codebook).strip().lower()
        has_mul1 = codebook == "mul1"
        has_mcg = codebook == "mcg"
    bias = reader.get(f"{prefix}.bias") if reader.has(f"{prefix}.bias") else None
    bits = exl3_bits_from_trellis(trellis.shape)
    padded_n = int(svh.shape[0])
    raw = EXL3LinearWeight(
        shape_n=shape_n,
        shape_k=shape_k,
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        mul1=has_mul1,
        mcg=has_mcg,
        bias=bias,
        torch_dtype=torch.bfloat16,
        padded_out_features=padded_n,
    )
    if device.type != "cuda":
        return raw
    return PreparedExl3Linear(raw, device=device, persist=True, warmup_tokens=0)


@dataclass(frozen=True)
class ModelWeights:
    """Loaded Muse Glimmer 1.5 30B language-model weights for SM80/SM86/SM89."""

    config: ModelConfig
    embedding: torch.Tensor
    norm: torch.Tensor
    head: LinearWeightSpec
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    mapped_host_bytes: int = 0
    host_resources: tuple[object, ...] = ()

    @classmethod
    def load(
        cls,
        manifest,
        device: torch.device | str,
        *,
        locks: torch.Tensor | None = None,
        progress=None,
        core_storage=None,
        host_embed: bool = False,
    ) -> ModelWeights:
        del progress
        dev = torch.device(device)
        config = ModelConfig.load(manifest.metadata_path)
        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        host_resources: list[object] = []
        with _CheckpointReader(manifest) as reader:
            if config.weights_format == "int4":
                embedding, host_owner, mapped_host_bytes = _load_int4_embedding(
                    reader, config, dev, host_embed=host_embed, core_storage=core_storage
                )
                head = _load_int4_linear(
                    reader,
                    ("lm_head",),
                    shape_k=config.hidden,
                    expected_ns=(config.vocabulary,),
                    device=dev,
                    locks=locks,
                )
            elif config.weights_format == "exl3":
                exl3_codebook = config.quantization.get("codebook")
                embedding, host_owner, mapped_host_bytes = _load_bf16_embedding(
                    reader, config, dev, host_embed=host_embed, core_storage=core_storage
                )
                head = _load_exl3_linear(
                    reader,
                    "lm_head",
                    shape_n=config.vocabulary,
                    shape_k=config.hidden,
                    device=dev,
                    default_codebook=exl3_codebook,
                )
            else:
                embedding, host_owner, mapped_host_bytes = _load_nvfp4_embedding(
                    reader, config, dev, host_embed=host_embed, core_storage=core_storage
                )
                head = _load_nvfp4_linear(
                    reader,
                    "lm_head",
                    shape_n=config.vocabulary,
                    shape_k=config.hidden,
                    device=dev,
                    locks=locks,
                )
            if host_owner is not None:
                host_resources.append(host_owner)
            norm = _load_bf16_persistent(reader, PREFIX + ".norm.weight", dev)
            layers = []
            for index in range(config.layers):
                a = config.attention(index)
                q_dim = a.heads * a.key_dim
                kv_dim = a.kv_heads * a.key_dim
                base = f"{PREFIX}.layers.{index}"
                norms = tuple(
                    _load_bf16_persistent(reader, f"{base}.{name}_layernorm.weight", dev)
                    for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
                )
                if config.weights_format == "int4":
                    qkv = _load_int4_linear(
                        reader,
                        tuple(f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate")),
                        shape_k=config.hidden,
                        expected_ns=(q_dim, kv_dim, kv_dim, q_dim),
                        device=dev,
                        locks=locks,
                    )
                    output = _load_int4_linear(
                        reader,
                        (f"{base}.self_attn.o_proj",),
                        shape_k=q_dim,
                        expected_ns=(config.hidden,),
                        device=dev,
                        locks=locks,
                    )
                    mlp_gate_up = _load_int4_linear(
                        reader,
                        (f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"),
                        shape_k=config.hidden,
                        expected_ns=(config.intermediate, config.intermediate),
                        device=dev,
                        locks=locks,
                    )
                    mlp_down = _load_int4_linear(
                        reader,
                        (f"{base}.mlp.down_proj",),
                        shape_k=config.intermediate,
                        expected_ns=(config.hidden,),
                        device=dev,
                        locks=locks,
                    )
                elif config.weights_format == "exl3":
                    exl3_codebook = config.quantization.get("codebook")
                    qkv = tuple(
                        _load_exl3_linear(
                            reader,
                            f"{base}.self_attn.{name}_proj",
                            shape_n=dim,
                            shape_k=config.hidden,
                            device=dev,
                            default_codebook=exl3_codebook,
                        )
                        for name, dim in (("q", q_dim), ("k", kv_dim), ("v", kv_dim), ("gate", q_dim))
                    )
                    output = _load_exl3_linear(
                        reader,
                        f"{base}.self_attn.o_proj",
                        shape_n=config.hidden,
                        shape_k=q_dim,
                        device=dev,
                        default_codebook=exl3_codebook,
                    )
                    mlp_gate_up = (
                        _load_exl3_linear(
                            reader,
                            f"{base}.mlp.gate_proj",
                            shape_n=config.intermediate,
                            shape_k=config.hidden,
                            device=dev,
                            default_codebook=exl3_codebook,
                        ),
                        _load_exl3_linear(
                            reader,
                            f"{base}.mlp.up_proj",
                            shape_n=config.intermediate,
                            shape_k=config.hidden,
                            device=dev,
                            default_codebook=exl3_codebook,
                        ),
                    )
                    mlp_down = _load_exl3_linear(
                        reader,
                        f"{base}.mlp.down_proj",
                        shape_n=config.hidden,
                        shape_k=config.intermediate,
                        device=dev,
                        default_codebook=exl3_codebook,
                    )
                else:
                    qkv = tuple(
                        _load_nvfp4_linear(
                            reader,
                            f"{base}.self_attn.{name}_proj",
                            shape_n=dim,
                            shape_k=config.hidden,
                            device=dev,
                            locks=locks,
                        )
                        for name, dim in (("q", q_dim), ("k", kv_dim), ("v", kv_dim), ("gate", q_dim))
                    )
                    output = _load_nvfp4_linear(
                        reader,
                        f"{base}.self_attn.o_proj",
                        shape_n=config.hidden,
                        shape_k=q_dim,
                        device=dev,
                        locks=locks,
                    )
                    mlp_gate_up = (
                        _load_nvfp4_linear(
                            reader,
                            f"{base}.mlp.gate_proj",
                            shape_n=config.intermediate,
                            shape_k=config.hidden,
                            device=dev,
                            locks=locks,
                        ),
                        _load_nvfp4_linear(
                            reader,
                            f"{base}.mlp.up_proj",
                            shape_n=config.intermediate,
                            shape_k=config.hidden,
                            device=dev,
                            locks=locks,
                        ),
                    )
                    mlp_down = _load_nvfp4_linear(
                        reader,
                        f"{base}.mlp.down_proj",
                        shape_n=config.hidden,
                        shape_k=config.intermediate,
                        device=dev,
                        locks=locks,
                    )
                layers.append(LayerWeights(qkv, output, *norms, mlp_gate_up, mlp_down))
        after = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        return cls(
            config=config,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers),
            allocated_bytes=after - before,
            mapped_host_bytes=mapped_host_bytes,
            host_resources=tuple(host_resources),
        )
