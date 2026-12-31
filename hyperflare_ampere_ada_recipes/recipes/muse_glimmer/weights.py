# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Safetensors loading and Humming / EXL3 weight preparation for Muse Glimmer 1.5 30B."""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3_DENSE_BITS,
    EXL3EmbeddingWeight,
    EXL3TrellisWeight,
    _normalize_exl3_bits,
    exl3_bits_from_trellis,
    validate_mul1_sentinel,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    HummingLinearWeight,
    PreparedHummingLinear,
    prepare_linear,
)
from .config import ModelConfig, PREFIX

LinearWeightSpec = PreparedHummingLinear | HummingLinearWeight | EXL3TrellisWeight

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def transient_storage_context(core_storage):
    """Return a ``CoreStorage.transient()`` context when ``core_storage`` is active."""
    return nullcontext() if core_storage is None else core_storage.transient()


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


def _load_bf16_embedding_columns(
    reader: _CheckpointReader,
    config: ModelConfig,
    device: torch.device,
    first: int,
    last: int,
    *,
    host_embed: bool = False,
    core_storage=None,
) -> tuple[torch.Tensor, object | None, int]:
    """Load a hidden-column BF16 embedding shard with the TP1 host-offload options."""
    prefix = PREFIX + ".embed_tokens"
    weight_name = f"{prefix}.weight"
    source = reader.get(weight_name)
    expected_shape = (config.vocabulary, config.hidden)
    if source.ndim != 2 or source.dtype != torch.bfloat16 or tuple(source.shape) != expected_shape:
        raise ValueError(
            f"{weight_name}: expected BF16 {expected_shape}, got {source.dtype} {tuple(source.shape)}"
        )
    width = last - first
    write_view, device_view, host_owner, mapped_host_bytes = _allocate_embedding_storage(
        config.vocabulary,
        width,
        device,
        host_embed=host_embed,
        core_storage=core_storage,
    )
    for start in range(0, config.vocabulary, 4096):
        end = min(config.vocabulary, start + 4096)
        write_view[start:end].copy_(
            source[start:end, first:last].to(device=write_view.device, dtype=torch.bfloat16)
        )
    record_numeric_tensor(device_view)
    return device_view, host_owner, mapped_host_bytes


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
    group_size: int = 256,
    rows=None,
    columns=None,
) -> PreparedHummingLinear | HummingLinearWeight:
    """Load whole or group-aligned INT4 projections from a checkpoint reader.

    ``rows`` and ``columns`` accept one ``[start, end)`` pair for a single
    prefix, or one pair per prefix for a fused projection group. Output rows
    may include an EXL3-style padded tail; input columns must remain inside the
    checkpoint. Both axes use 128-feature shard boundaries, and every requested
    boundary must also be a multiple of ``group_size``.
    """
    if rows is not None and columns is not None:
        raise ValueError("an INT4 projection cannot shard both rows and columns")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError(f"INT4 group_size must be a positive integer, got {group_size!r}")
    if shape_k <= 0 or shape_k % group_size or shape_k % 8:
        raise ValueError(
            f"INT4 input width {shape_k} must be divisible by group_size={group_size} and 8"
        )
    if columns is not None and group_size % 2:
        raise ValueError(f"INT4 input-column sharding requires an even group_size, got {group_size}")

    def per_prefix(bounds, label: str):
        if bounds is None:
            return (None,) * len(prefixes)
        try:
            values = tuple(bounds)
        except TypeError as error:
            raise ValueError(f"{label} must be a [start, end) pair or one pair per prefix") from error
        if len(prefixes) == 1 and len(values) == 2 and all(type(value) is int for value in values):
            return (values,)
        if len(values) != len(prefixes):
            raise ValueError(f"{label} requires one [start, end) pair per prefix")
        normalized = []
        for value in values:
            if value is None:
                normalized.append(None)
                continue
            try:
                pair = tuple(value)
            except TypeError as error:
                raise ValueError(f"{label} contains an invalid boundary {value!r}") from error
            if len(pair) != 2 or any(type(bound) is not int for bound in pair):
                raise ValueError(f"{label} contains an invalid boundary {value!r}")
            normalized.append(pair)
        return tuple(normalized)

    row_bounds = per_prefix(rows, "INT4 output rows")
    column_bounds = per_prefix(columns, "INT4 input columns")

    def validate_bounds(bounds, extent: int, label: str, *, padded: bool) -> None:
        start, end = bounds
        if not 0 <= start < end:
            raise ValueError(f"{label} must be a nonempty [start, end) range, got {bounds!r}")
        if start % 128 or end % 128:
            raise ValueError(f"{label} must be 128-aligned, got [{start}, {end})")
        if start % group_size or end % group_size:
            raise ValueError(
                f"{label} boundaries must be multiples of group_size={group_size}, "
                f"got [{start}, {end})"
            )
        if start >= extent:
            raise ValueError(f"{label} starts at {start}, past the checkpoint extent {extent}")
        if end > extent and not padded:
            raise ValueError(f"{label} [{start}, {end}) exceeds the checkpoint extent {extent}")

    packed_parts = []
    scale_parts = []
    offset_parts = []
    local_ns = []
    local_ks = set()
    for prefix, expected_n, row_bound, column_bound in zip(
        prefixes, expected_ns, row_bounds, column_bounds, strict=True
    ):
        packed = reader.get(f"{prefix}.weight_packed")
        scale = reader.get(f"{prefix}.weight_scale")
        offset = reader.get(f"{prefix}.weight_offset")
        expected_packed = (expected_n, shape_k // 2)
        expected_aux = (expected_n, shape_k // group_size)
        if tuple(packed.shape) != expected_packed:
            raise ValueError(
                f"{prefix}.weight_packed: expected {expected_packed}, got {tuple(packed.shape)}"
            )
        if tuple(scale.shape) != expected_aux or tuple(offset.shape) != expected_aux:
            raise ValueError(
                f"{prefix} scale/offset: expected {expected_aux}, "
                f"got {tuple(scale.shape)} and {tuple(offset.shape)}"
            )

        local_n = expected_n
        local_k = shape_k
        if row_bound is not None:
            validate_bounds(
                row_bound,
                expected_n,
                f"{prefix} output rows",
                padded=True,
            )
            start, end = row_bound
            valid_end = min(end, expected_n)
            packed = packed[start:valid_end]
            scale = scale[start:valid_end]
            offset = offset[start:valid_end]
            if end > valid_end:
                padding = end - valid_end
                packed = torch.cat(
                    (
                        packed,
                        torch.zeros(
                            (padding, packed.shape[1]), dtype=packed.dtype, device=packed.device
                        ),
                    ),
                    dim=0,
                )
                scale = torch.cat(
                    (
                        scale,
                        torch.zeros(
                            (padding, scale.shape[1]), dtype=scale.dtype, device=scale.device
                        ),
                    ),
                    dim=0,
                )
                offset = torch.cat(
                    (
                        offset,
                        torch.zeros(
                            (padding, offset.shape[1]), dtype=offset.dtype, device=offset.device
                        ),
                    ),
                    dim=0,
                )
            local_n = end - start
        elif column_bound is not None:
            validate_bounds(
                column_bound,
                shape_k,
                f"{prefix} input columns",
                padded=False,
            )
            start, end = column_bound
            packed = packed[:, start // 2 : end // 2]
            scale = scale[:, start // group_size : end // group_size]
            offset = offset[:, start // group_size : end // group_size]
            local_k = end - start
        local_ns.append(local_n)
        local_ks.add(local_k)
        packed_parts.append(packed)
        scale_parts.append(scale)
        offset_parts.append(offset)

    if len(local_ks) != 1:
        raise ValueError("fused INT4 input-column shards must have the same local width")
    local_k = local_ks.pop()
    packed_cat = (packed_parts[0] if len(packed_parts) == 1 else torch.cat(packed_parts, dim=0)).to(device)
    scale_cat = (scale_parts[0] if len(scale_parts) == 1 else torch.cat(scale_parts, dim=0)).to(device)
    offset_cat = (offset_parts[0] if len(offset_parts) == 1 else torch.cat(offset_parts, dim=0)).to(device)
    raw = make_fractional_q4_humming_weight(
        packed_cat,
        scale_cat,
        offset_cat,
        shape_n=sum(local_ns),
        shape_k=local_k,
        group_size=group_size,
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


def _validate_exl3_expected_bits(prefix: str, bits, expected_bits) -> None:
    if expected_bits is None:
        return
    expected = _normalize_exl3_bits(expected_bits, allowed=EXL3_DENSE_BITS)
    if type(bits) is not type(expected) or bits != expected:
        raise ValueError(
            f"{prefix}.trellis: expected EXL3 bitrate {expected}, got {bits}"
        )


def _load_exl3_linear(
    reader: _CheckpointReader,
    prefix: str,
    *,
    shape_n: int,
    shape_k: int,
    device: torch.device,
    default_codebook: str | None = None,
    expected_bits=None,
) -> EXL3TrellisWeight:
    """Load one EXL3 MUL1 dense linear projection into persistent storage."""
    if reader.has(f"{prefix}.bias"):
        raise ValueError(f"{prefix}: Muse Glimmer EXL3 linear projections do not support bias")
    if reader.has(f"{prefix}.mcg"):
        raise ValueError(f"{prefix}: Muse Glimmer EXL3 requires MUL1 codebook (MCG is unsupported)")
    if reader.has(f"{prefix}.mul1"):
        validate_mul1_sentinel(reader.get(f"{prefix}.mul1"), name=f"{prefix}.mul1")
    elif default_codebook is None or str(default_codebook).strip().lower() != "mul1":
        raise ValueError(f"{prefix}: missing MUL1 sentinel tensor {prefix}.mul1")

    t_cpu = reader.get(f"{prefix}.trellis")
    suh_cpu = reader.get(f"{prefix}.suh")
    svh_cpu = reader.get(f"{prefix}.svh")
    if t_cpu.ndim != 3 or t_cpu.dtype != torch.int16:
        raise ValueError(f"{prefix}.trellis: expected 3D int16, got {t_cpu.dtype} {tuple(t_cpu.shape)}")
    bits = exl3_bits_from_trellis(tuple(t_cpu.shape), name=f"{prefix}.trellis", allowed=EXL3_DENSE_BITS)
    _validate_exl3_expected_bits(prefix, bits, expected_bits)
    in_features = int(t_cpu.shape[0]) * 16
    out_features = int(t_cpu.shape[1]) * 16
    padded_n = ((shape_n + 127) // 128) * 128
    if in_features != shape_k or out_features != padded_n:
        raise ValueError(
            f"{prefix}.trellis: expected K={shape_k}, N={padded_n} (128-aligned for logical {shape_n}), "
            f"got K={in_features}, N={out_features}"
        )
    if suh_cpu.ndim != 1 or int(suh_cpu.shape[0]) != in_features:
        raise ValueError(f"{prefix}.suh: expected 1D ({in_features},), got {tuple(suh_cpu.shape)}")
    if svh_cpu.ndim != 1 or int(svh_cpu.shape[0]) != out_features:
        raise ValueError(f"{prefix}.svh: expected 1D ({out_features},), got {tuple(svh_cpu.shape)}")

    if device.type == "cuda":
        trellis = persistent_copy(t_cpu.to(dtype=torch.int16, device=device, non_blocking=False))
        suh = persistent_copy(suh_cpu.to(dtype=torch.float16, device=device, non_blocking=False))
        svh = persistent_copy(svh_cpu.to(dtype=torch.float16, device=device, non_blocking=False))
        record_numeric_tensor(trellis)
        record_numeric_tensor(suh)
        record_numeric_tensor(svh)
    else:
        trellis = t_cpu.to(dtype=torch.int16).contiguous()
        suh = suh_cpu.to(dtype=torch.float16).contiguous()
        svh = svh_cpu.to(dtype=torch.float16).contiguous()

    return EXL3TrellisWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        codebook="mul1",
    )


# EXL3 tiles are 16-feature blocks. A TP slice is exact only when both bounds
# fall on 128-feature (eight-block) Hadamard-transform boundaries.
_EXL3_BLOCK = 16
_EXL3_SHARD_ALIGNMENT = 128


def _exl3_slice(bounds, extent, label, *, padded=False):
    """Validate an EXL3 shard range and return its start and valid end."""
    start, end = (0, extent) if bounds is None else bounds
    if bounds is None:
        return start, end
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError(f"{label} must be a nonempty [start, end) range, got {bounds!r}")
    if start % _EXL3_SHARD_ALIGNMENT or end % _EXL3_SHARD_ALIGNMENT:
        raise ValueError(
            f"{label} must be {_EXL3_SHARD_ALIGNMENT}-aligned for EXL3 tensor parallelism, "
            f"got [{start}, {end})"
        )
    if start >= extent:
        raise ValueError(f"{label} starts at {start}, past the checkpoint extent {extent}")
    if end > extent and not padded:
        raise ValueError(f"{label} [{start}, {end}) exceeds the checkpoint extent {extent}")
    return start, min(end, extent)


def _exl3_allocation(shape, dtype, device, *, zero=False):
    if device.type == "cuda":
        return persistent_zeros(shape, dtype=dtype, device=device) if zero else persistent_empty(
            shape, dtype=dtype, device=device
        )
    return torch.zeros(shape, dtype=dtype, device=device) if zero else torch.empty(
        shape, dtype=dtype, device=device
    )


def _exl3_copy(destination, source):
    destination.copy_(source.to(device=destination.device, dtype=destination.dtype))


def _exl3_record(tensor, device):
    if device.type == "cuda":
        record_numeric_tensor(tensor)


class GlimmerLoader:
    """Load whole or tensor-parallel EXL3 projections from an upstream checkpoint reader."""

    def __init__(self, reader: _CheckpointReader, device: torch.device | str) -> None:
        self.reader = reader
        self.device = torch.device(device)

    def load_exl3_linear(
        self,
        prefix: str,
        *,
        expected_in: int | None = None,
        expected_out: int | None = None,
        rows=None,
        columns=None,
        padded_rows: bool = False,
        default_codebook: str | None = None,
        expected_bits=None,
    ) -> EXL3TrellisWeight:
        """Load one projection, optionally slicing its output rows or input columns."""
        if rows is None and columns is None and expected_in is not None and expected_out is not None:
            return _load_exl3_linear(
                self.reader,
                prefix,
                shape_n=expected_out,
                shape_k=expected_in,
                device=self.device,
                default_codebook=default_codebook,
                expected_bits=expected_bits,
            )
        if self.reader.has(f"{prefix}.bias"):
            raise ValueError(f"{prefix}: Muse Glimmer EXL3 linear projections do not support bias")
        if self.reader.has(f"{prefix}.mcg"):
            raise ValueError(f"{prefix}: Muse Glimmer EXL3 requires MUL1 codebook (MCG is unsupported)")
        if self.reader.has(f"{prefix}.mul1"):
            validate_mul1_sentinel(self.reader.get(f"{prefix}.mul1"), name=f"{prefix}.mul1")
        elif default_codebook is None or str(default_codebook).strip().lower() != "mul1":
            raise ValueError(f"{prefix}: missing MUL1 sentinel tensor {prefix}.mul1")

        t_cpu = self.reader.get(f"{prefix}.trellis")
        suh_cpu = self.reader.get(f"{prefix}.suh")
        svh_cpu = self.reader.get(f"{prefix}.svh")
        if t_cpu.ndim != 3 or t_cpu.dtype != torch.int16:
            raise ValueError(f"{prefix}.trellis: expected 3D int16, got {t_cpu.dtype} {tuple(t_cpu.shape)}")
        bits = exl3_bits_from_trellis(tuple(t_cpu.shape), name=f"{prefix}.trellis", allowed=EXL3_DENSE_BITS)
        _validate_exl3_expected_bits(prefix, bits, expected_bits)
        full_in = int(t_cpu.shape[0]) * _EXL3_BLOCK
        full_out = int(t_cpu.shape[1]) * _EXL3_BLOCK
        if expected_in is not None and full_in != expected_in:
            raise ValueError(f"{prefix}: expected in_features {expected_in}, got {full_in}")
        if expected_out is not None and full_out != expected_out:
            raise ValueError(f"{prefix}: expected out_features {expected_out}, got {full_out}")
        if suh_cpu.ndim != 1 or suh_cpu.dtype != torch.float16 or tuple(suh_cpu.shape) != (full_in,):
            raise ValueError(
                f"{prefix}.suh: expected 1D float16 ({full_in},), got {suh_cpu.dtype} {tuple(suh_cpu.shape)}"
            )
        if svh_cpu.ndim != 1 or svh_cpu.dtype != torch.float16 or tuple(svh_cpu.shape) != (full_out,):
            raise ValueError(
                f"{prefix}.svh: expected 1D float16 ({full_out},), got {svh_cpu.dtype} {tuple(svh_cpu.shape)}"
            )

        r0, r_valid = _exl3_slice(rows, full_out, f"{prefix}.trellis rows", padded=padded_rows)
        c0, c_valid = _exl3_slice(columns, full_in, f"{prefix}.trellis columns")
        r1 = full_out if rows is None else rows[1]
        c1 = full_in if columns is None else columns[1]
        in_features = c1 - c0
        out_features = r1 - r0
        if in_features <= 0 or out_features <= 0 or in_features % _EXL3_BLOCK or out_features % _EXL3_BLOCK:
            raise ValueError(f"{prefix}: shard extents must be positive whole 16-feature blocks")
        words = int(t_cpu.shape[2])
        in_blocks = (c_valid - c0) // _EXL3_BLOCK
        valid_out_blocks = (r_valid - r0) // _EXL3_BLOCK
        resident_out_blocks = out_features // _EXL3_BLOCK
        padded = resident_out_blocks > valid_out_blocks
        t_slice = t_cpu[
            c0 // _EXL3_BLOCK : c_valid // _EXL3_BLOCK,
            r0 // _EXL3_BLOCK : r_valid // _EXL3_BLOCK,
            :,
        ]
        trellis = _exl3_allocation(
            (in_blocks, resident_out_blocks, words), torch.int16, self.device, zero=padded
        )
        suh = _exl3_allocation((in_features,), torch.float16, self.device)
        svh = _exl3_allocation((out_features,), torch.float16, self.device, zero=padded)
        if padded:
            for block in range(in_blocks):
                _exl3_copy(trellis[block, :valid_out_blocks, :], t_slice[block])
        else:
            _exl3_copy(trellis, t_slice)
        _exl3_copy(suh, suh_cpu[c0:c_valid])
        _exl3_copy(svh[: r_valid - r0], svh_cpu[r0:r_valid])
        for tensor in (trellis, suh, svh):
            _exl3_record(tensor, self.device)
        return EXL3TrellisWeight(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            codebook="mul1",
        )

    def load_exl3_linear_group(self, prefixes, *, expected_in, expected_outs, rows=None, default_codebook=None):
        """Load a tuple of projections with one optional output range per member."""
        prefixes = tuple(prefixes)
        expected_outs = tuple(expected_outs)
        if not prefixes or len(prefixes) != len(expected_outs):
            raise ValueError("EXL3 linear group requires matching prefixes and expected output widths")
        extents = (None,) * len(prefixes) if rows is None else tuple(rows)
        if len(extents) != len(prefixes):
            raise ValueError("EXL3 linear group requires one output extent per projection")
        return tuple(
            self.load_exl3_linear(
                prefix,
                expected_in=expected_in,
                expected_out=expected_out,
                rows=extent,
                default_codebook=default_codebook,
            )
            for prefix, expected_out, extent in zip(prefixes, expected_outs, extents, strict=True)
        )

    def load_exl3_embedding(
        self,
        config: ModelConfig,
        shard=None,
        *,
        host_embed: bool = False,
        core_storage=None,
        return_metadata: bool = False,
    ):
        """Load a BF16 hidden-column shard, or a TP1 EXL3 row-table embedding."""
        prefix = PREFIX + ".embed_tokens"
        weight_name = f"{prefix}.weight"
        world_size = 1 if shard is None else shard.world_size
        if self.reader.has(weight_name):
            if world_size == 1:
                result = _load_bf16_embedding(
                    self.reader,
                    config,
                    self.device,
                    host_embed=host_embed,
                    core_storage=core_storage,
                )
            else:
                first, last = shard.partition(config.hidden, alignment=_EXL3_SHARD_ALIGNMENT)
                result = _load_bf16_embedding_columns(
                    self.reader,
                    config,
                    self.device,
                    first,
                    last,
                    host_embed=host_embed,
                    core_storage=core_storage,
                )
            return result if return_metadata else result[0]
        trellis_name = f"{prefix}.trellis"
        if self.reader.has(trellis_name):
            if world_size != 1:
                raise ValueError(
                    f"{prefix}: EXL3 row-table embeddings support TP=1 only; "
                    "tensor parallelism needs the BF16 embedding table"
                )
            t_src = self.reader.get(trellis_name)
            signs_name = f"{prefix}.signs"
            if not self.reader.has(signs_name):
                raise ValueError(f"{prefix}: EXL3 embedding requires matching {signs_name} table")
            s_src = self.reader.get(signs_name)
            if t_src.ndim != 2 or t_src.dtype != torch.int16:
                raise ValueError(f"{trellis_name}: expected 2D int16, got {t_src.dtype} {tuple(t_src.shape)}")
            if s_src.ndim != 2 or s_src.dtype != torch.float16:
                raise ValueError(f"{signs_name}: expected 2D float16, got {s_src.dtype} {tuple(s_src.shape)}")
            if int(t_src.shape[0]) != config.vocabulary:
                raise ValueError(
                    f"{trellis_name}: expected {config.vocabulary} vocabulary rows, got {int(t_src.shape[0])}"
                )
            if int(s_src.shape[0]) == 0 or int(s_src.shape[1]) != 256 or int(s_src.shape[0]) * 256 != config.hidden:
                raise ValueError(
                    f"{signs_name}: expected shape ({config.hidden // 256}, 256), got {tuple(s_src.shape)}"
                )
            if int(t_src.shape[1]) % int(s_src.shape[0]):
                raise ValueError(f"{trellis_name}: row width disagrees with {signs_name}")
            trellis = _exl3_allocation(tuple(t_src.shape), torch.int16, self.device)
            signs = _exl3_allocation(tuple(s_src.shape), torch.float16, self.device)
            _exl3_copy(trellis, t_src)
            _exl3_copy(signs, s_src)
            mul1_name = f"{prefix}.mul1"
            if self.reader.has(mul1_name):
                validate_mul1_sentinel(self.reader.get(mul1_name), name=mul1_name)
            _exl3_record(trellis, self.device)
            _exl3_record(signs, self.device)
            embedding = EXL3EmbeddingWeight(
                trellis=trellis,
                signs=signs,
                vocab_size=config.vocabulary,
                hidden_size=config.hidden,
                words_per_group=int(t_src.shape[1]) // int(s_src.shape[0]),
            )
            return (embedding, None, 0) if return_metadata else embedding
        raise ValueError(f"{prefix}: missing BF16 weight or EXL3 trellis embedding")

    def load_exl3_head(self, config: ModelConfig, width: int, shard=None):
        """Load the rank's vocabulary rows, including zero-filled padded tail rows."""
        world_size = 1 if shard is None else shard.world_size
        first = 0 if shard is None else config.vocabulary_partition(shard)[0]
        rows = None if world_size == 1 else (first, first + width)
        if self.reader.has("lm_head.trellis"):
            return self.load_exl3_linear(
                "lm_head",
                expected_in=config.hidden,
                expected_out=width if rows is None else None,
                rows=rows,
                padded_rows=True,
                default_codebook=config.quantization.get("codebook"),
            )
        if self.reader.has("lm_head.weight"):
            source = self.reader.get("lm_head.weight")
            expected_shape = (config.vocabulary, config.hidden)
            if source.ndim != 2 or source.dtype != torch.bfloat16 or tuple(source.shape) != expected_shape:
                raise ValueError(
                    f"lm_head.weight: expected BF16 {expected_shape}, got {source.dtype} {tuple(source.shape)}"
                )
            weight = _exl3_allocation((width, config.hidden), torch.bfloat16, self.device, zero=True)
            count = max(0, min(first + width, config.vocabulary) - first)
            if count:
                _exl3_copy(weight[:count], source[first : first + count])
            _exl3_record(weight, self.device)
            return weight
        raise ValueError("lm_head: missing EXL3 trellis or BF16 weight")

    def load_exl3_layer(self, index: int, config: ModelConfig, shard=None) -> LayerWeights:
        """Load one layer with local q/kv/intermediate extents for TP2."""
        a = config.attention(index)
        q_dim = a.heads * a.key_dim
        kv_dim = a.kv_heads * a.key_dim
        base = f"{PREFIX}.layers.{index}"
        codebook = config.quantization.get("codebook")
        if shard is None or shard.world_size == 1:
            qkv = tuple(
                _load_exl3_linear(
                    self.reader,
                    f"{base}.self_attn.{name}_proj",
                    shape_n=dim,
                    shape_k=config.hidden,
                    device=self.device,
                    default_codebook=codebook,
                )
                for name, dim in (("q", q_dim), ("k", kv_dim), ("v", kv_dim), ("gate", q_dim))
            )
            output = _load_exl3_linear(
                self.reader,
                f"{base}.self_attn.o_proj",
                shape_n=config.hidden,
                shape_k=q_dim,
                device=self.device,
                default_codebook=codebook,
            )
            gate_up = (
                _load_exl3_linear(
                    self.reader,
                    f"{base}.mlp.gate_proj",
                    shape_n=config.intermediate,
                    shape_k=config.hidden,
                    device=self.device,
                    default_codebook=codebook,
                ),
                _load_exl3_linear(
                    self.reader,
                    f"{base}.mlp.up_proj",
                    shape_n=config.intermediate,
                    shape_k=config.hidden,
                    device=self.device,
                    default_codebook=codebook,
                ),
            )
            down = _load_exl3_linear(
                self.reader,
                f"{base}.mlp.down_proj",
                shape_n=config.hidden,
                shape_k=config.intermediate,
                device=self.device,
                default_codebook=codebook,
            )
        else:
            q = shard.partition(q_dim, alignment=_EXL3_SHARD_ALIGNMENT)
            kv_first, kv_last = shard.replicated_partition(a.kv_heads)
            kv = (kv_first * a.key_dim, kv_last * a.key_dim)
            intermediate = shard.partition(config.intermediate, alignment=_EXL3_SHARD_ALIGNMENT)
            qkv = self.load_exl3_linear_group(
                tuple(f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate")),
                expected_in=config.hidden,
                expected_outs=(q_dim, kv_dim, kv_dim, q_dim),
                rows=(q, kv, kv, q),
                default_codebook=codebook,
            )
            output = self.load_exl3_linear(
                f"{base}.self_attn.o_proj",
                expected_in=q_dim,
                expected_out=config.hidden,
                columns=q,
                default_codebook=codebook,
            )
            gate_up = self.load_exl3_linear_group(
                (f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"),
                expected_in=config.hidden,
                expected_outs=(config.intermediate, config.intermediate),
                rows=(intermediate, intermediate),
                default_codebook=codebook,
            )
            down = self.load_exl3_linear(
                f"{base}.mlp.down_proj",
                expected_in=config.intermediate,
                expected_out=config.hidden,
                columns=intermediate,
                default_codebook=codebook,
            )
        norms = tuple(
            _load_bf16_persistent(
                self.reader,
                f"{base}.{name}_layernorm.weight",
                self.device,
            )
            for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        )
        return LayerWeights(qkv, output, *norms, gate_up, down)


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
    shard: object | None = None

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
        shard=None,
    ) -> ModelWeights:
        del progress
        dev = torch.device(device)
        config = ModelConfig.load(manifest.metadata_path)
        if shard is not None and shard.world_size != 1:
            if config.weights_format != "exl3":
                raise ValueError("Muse Glimmer on Ampere/Ada supports TP=1 only for non-EXL3 checkpoints")
            if shard.world_size != 2:
                raise ValueError(
                    "Muse-Glimmer EXL3 checkpoints support TP=1 or TP=2 (world_size=1 or 2)"
                )
            before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
            with _CheckpointReader(manifest) as reader:
                loader = GlimmerLoader(reader, dev)
                embedding, host_owner, mapped_host_bytes = loader.load_exl3_embedding(
                    config,
                    shard,
                    host_embed=host_embed,
                    core_storage=core_storage,
                    return_metadata=True,
                )
                host_resources = () if host_owner is None else (host_owner,)
                norm = _load_bf16_persistent(reader, PREFIX + ".norm.weight", dev)
                width = config.vocabulary_partition(shard)[2]
                head = loader.load_exl3_head(config, width, shard)
                head_features = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
                if head_features != width:
                    raise ValueError("The Glimmer head must match the padded vocabulary partition")
                layers = tuple(loader.load_exl3_layer(index, config, shard) for index in range(config.layers))
            after = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
            return cls(
                config=config,
                embedding=embedding,
                norm=norm,
                head=head,
                layers=layers,
                allocated_bytes=after - before,
                mapped_host_bytes=mapped_host_bytes,
                host_resources=host_resources,
                shard=shard,
            )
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
