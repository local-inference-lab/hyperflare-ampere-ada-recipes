# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free EXL3 checkpoint metadata and pack geometry helpers."""

from __future__ import annotations

from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import numbers
from pathlib import Path
import struct
from types import MappingProxyType


EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_EXPERT_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)

TensorEntry = tuple[tuple[int, ...] | None, int]


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return (
        isinstance(quant, Mapping)
        and str(quant.get("quant_method", "")).strip().lower() == "exl3"
    )


def _normalize_exl3_bits(
    bits: object, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int | float:
    """Validate and canonicalize an EXL3 bitrate."""
    if isinstance(bits, bool):
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    if isinstance(bits, numbers.Integral):
        canonical: int | float = int(bits)
    elif isinstance(bits, numbers.Real):
        value = float(bits)
        if not math.isfinite(value):
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        doubled = value * 2.0
        if not doubled.is_integer():
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        half = int(doubled)
        if value != half / 2.0:
            raise ValueError(
                f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
            )
        canonical = half // 2 if half % 2 == 0 else half / 2.0
    else:
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"unsupported EXL3 MUL1 bitrate {bits!r}; expected one of {allowed}"
        )
    return canonical


def _exl3_half_bits(
    bits: int | float, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> int:
    """Return ``2 * bits`` as an exact integer."""
    canonical = _normalize_exl3_bits(bits, allowed=allowed)
    return canonical * 2 if type(canonical) is int else int(canonical * 2)


def _exl3_bits_from_tile_i16(
    tile_i16: int,
    *,
    allowed: tuple[int | float, ...],
    name: str = "EXL3 trellis",
) -> int | float:
    """Decode and validate canonical EXL3 bitrate from a tile's int16 width."""
    if isinstance(tile_i16, bool) or tile_i16 <= 0 or tile_i16 % 8 != 0:
        raise ValueError(
            f"{name}: invalid tile width {tile_i16}; expected a positive multiple of 8"
        )
    half_bits = tile_i16 // 8
    canonical: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    if not any(type(v) is type(canonical) and v == canonical for v in allowed):
        raise ValueError(
            f"{name}: unsupported EXL3 MUL1 bitrate K{canonical} (tile width {tile_i16}); "
            f"expected one of {allowed}"
        )
    return canonical


def exl3_bits_from_shape(
    shape: Sequence[int],
    *,
    name: str = "trellis",
    allowed: tuple[int | float, ...] = EXL3_EXPERT_BITS,
) -> int | float:
    """Decode a bitrate from a three-dimensional EXL3 trellis shape."""
    try:
        shape_tuple = tuple(shape)
    except TypeError as exc:
        raise ValueError(f"{name}: expected 3D EXL3 trellis shape, got {shape!r}") from exc
    if len(shape_tuple) != 3 or shape_tuple[2] <= 0 or shape_tuple[2] % 8 != 0:
        raise ValueError(
            f"{name}: expected 3D EXL3 trellis shape [K//16, N//16, 8*2*bits], got {shape_tuple}"
        )
    return _exl3_bits_from_tile_i16(int(shape_tuple[2]), allowed=allowed, name=name)


def validate_mul1_sentinel_value(value: int, *, name: str = "mul1") -> None:
    """Validate an integer EXL3 MUL1 codebook sentinel."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name}: invalid .mul1 sentinel type {type(value).__name__}")
    masked = value & 0xFFFFFFFF
    if masked != EXL3_MUL1_SENTINEL:
        raise ValueError(
            f"{name}: expected EXL3 MUL1 sentinel {EXL3_MUL1_SENTINEL:#010x}, "
            f"got {masked:#010x}"
        )


def _read_shard_header(path: Path) -> Mapping:
    with path.open("rb") as handle:
        header_len_raw = handle.read(8)
        if len(header_len_raw) != 8:
            raise ValueError(f"truncated safetensors header in {path.name}")
        (header_len,) = struct.unpack("<Q", header_len_raw)
        header_bytes = handle.read(header_len)
    if len(header_bytes) != header_len:
        raise ValueError(f"truncated safetensors header in {path.name}")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed safetensors header in {path.name}") from exc
    if not isinstance(header, Mapping):
        raise ValueError(f"malformed safetensors header in {path.name}")
    return header


def _shape_tuple(shape: Sequence, *, what: str) -> tuple[int, ...]:
    """Return a shape as a tuple of integers, rejecting any non-integer dimension."""
    dims = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
            raise ValueError(f"{what}: shape dimensions must be integers, got {shape!r}")
        dims.append(int(dim))
    return tuple(dims)


def read_shard_headers(shard_paths: Sequence[str | Path]) -> dict[str, TensorEntry]:
    """Read tensor shapes and stored byte spans from the headers of the given shards."""
    entries: dict[str, TensorEntry] = {}
    for shard in shard_paths:
        shard_path = Path(shard)
        header = _read_shard_header(shard_path)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            what = f"malformed safetensors entry {name!r} in {shard_path.name}"
            if (
                not isinstance(entry, Mapping)
                or not isinstance(entry.get("dtype"), str)
                or "data_offsets" not in entry
                or "shape" not in entry
            ):
                raise ValueError(what)
            offsets = entry["data_offsets"]
            shape = entry["shape"]
            if (
                not isinstance(offsets, Sequence)
                or isinstance(offsets, (str, bytes))
                or len(offsets) != 2
                or not isinstance(shape, Sequence)
                or isinstance(shape, (str, bytes))
            ):
                raise ValueError(what)
            try:
                shape_tuple = _shape_tuple(shape, what=what)
                first, second = offsets
                if any(isinstance(value, bool) or not isinstance(value, numbers.Integral) for value in (first, second)):
                    raise TypeError
                stored_bytes = int(second) - int(first)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(what) from exc
            if stored_bytes < 0:
                raise ValueError(f"{what}: negative data span")
            if str(name) in entries:
                raise ValueError(f"duplicate safetensors tensor {name!r} in {shard_path.name}")
            entries[str(name)] = (shape_tuple, stored_bytes)
    return entries


def safetensors_index_shards(directory: str | Path) -> list[Path] | None:
    """Return the shards named in ``model.safetensors.index.json``, or ``None`` without a usable map.

    A malformed or non-mapping index, or a weight map whose values are not
    shard names, is rejected. An index whose shards are incomplete returns
    the names it finds present.
    """
    root = Path(directory)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"malformed safetensors index in {index_path.name}") from exc
    if not isinstance(index, Mapping):
        raise ValueError(f"malformed safetensors index in {index_path.name}")
    weight_map = index.get("weight_map")
    if weight_map is None or weight_map == {}:
        return None
    if not isinstance(weight_map, Mapping) or not all(
        isinstance(shard, str) for shard in weight_map.values()
    ):
        raise ValueError(f"malformed safetensors index in {index_path.name}: weight_map")
    return [root / shard for shard in sorted(set(weight_map.values()))]


def read_safetensors_headers(directory: str | Path) -> dict[str, TensorEntry] | None:
    """Read tensor shapes and stored byte spans from complete safetensors shard headers.

    Uses every shard named in ``model.safetensors.index.json``, else
    ``model.safetensors``. Returns ``None`` when neither is complete. A
    malformed or non-mapping index is rejected.
    """
    root = Path(directory)
    shard_paths = safetensors_index_shards(root)
    if shard_paths and all(path.is_file() for path in shard_paths):
        return read_shard_headers(shard_paths)
    if (root / "model.safetensors").is_file():
        return read_shard_headers([root / "model.safetensors"])
    return None


def stored_byte_count(name: str, meta: Mapping) -> int:
    """Return the ``n_bytes`` integer of one stored-tensor record.

    A missing ``n_bytes`` counts as zero. Integers and strings that parse as
    integers (``768``, ``"768"``) are accepted; a bool, ``None``, a
    non-integer number (``768.5``), or a non-numeric string is rejected.
    """
    value = meta.get("n_bytes", 0)
    if isinstance(value, bool) or value is None:
        raise ValueError(f"invalid n_bytes for tensor {name!r}")
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"invalid n_bytes for tensor {name!r}") from exc
    if isinstance(value, numbers.Real):
        if isinstance(value, numbers.Integral):
            return int(value)
        as_float = float(value)
        if math.isfinite(as_float) and as_float.is_integer():
            return int(as_float)
        raise ValueError(f"invalid n_bytes for tensor {name!r}")
    raise ValueError(f"invalid n_bytes for tensor {name!r}")


def tensor_storage_entries(tensor_storage: object) -> dict[str, TensorEntry]:
    """Read tensor shapes and stored byte spans from ``tensor_storage`` metadata."""
    entries: dict[str, TensorEntry] = {}
    if not isinstance(tensor_storage, Mapping):
        return entries
    for module_entry in tensor_storage.values():
        if not isinstance(module_entry, Mapping):
            continue
        stored = module_entry.get("stored_tensors")
        if not isinstance(stored, Mapping):
            continue
        for name, meta in stored.items():
            if not isinstance(meta, Mapping):
                continue
            stored_bytes = stored_byte_count(str(name), meta)
            shape = meta.get("shape")
            shape_tuple = None
            if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
                shape_tuple = _shape_tuple(
                    shape, what=f"invalid shape for tensor {name!r}"
                )
            entries[str(name)] = (shape_tuple, stored_bytes)
    return entries


def tensor_storage_bytes(tensor_storage: object) -> int:
    """Sum the stored byte counts of every tensor listed in ``tensor_storage``."""
    if not isinstance(tensor_storage, Mapping):
        return 0
    total = 0
    for module_entry in tensor_storage.values():
        if not isinstance(module_entry, Mapping):
            continue
        stored = module_entry.get("stored_tensors")
        if not isinstance(stored, Mapping):
            continue
        for name, meta in stored.items():
            if isinstance(meta, Mapping):
                total += stored_byte_count(str(name), meta)
    return total


def is_exl3_embedding_table(
    name: str, shape: Sequence[int] | tuple[int, ...] | None, sibling_names: Container[str]
) -> bool:
    """Return whether ``name`` is a 2D EXL3 embedding trellis table paired with a ``.signs`` tensor.

    The tensor stem (the name without ``.trellis``) must contain ``embed``;
    a 2D ``.trellis`` under any other name is a projection tensor and is
    validated as 3D.
    """
    if not name.endswith(".trellis"):
        return False
    stem = name[: -len(".trellis")]
    return (
        "embed" in stem
        and shape is not None
        and len(tuple(shape)) == 2
        and stem + ".signs" in sibling_names
    )


def sidecar_describes_modules(tensor_storage: object) -> bool:
    """Return whether a ``tensor_storage`` mapping declares modules or shaped trellis tensors.

    A mapping that only lists byte counts, without ``quant_format`` module
    declarations or shaped ``.trellis`` tensors, is a byte-only source and is
    not validated by ``validate_exl3_modules``.
    """
    if not isinstance(tensor_storage, Mapping):
        return False
    for entry in tensor_storage.values():
        if not isinstance(entry, Mapping):
            continue
        stored = entry.get("stored_tensors")
        shaped_trellis = isinstance(stored, Mapping) and any(
            str(tensor_name).endswith(".trellis")
            and isinstance(meta, Mapping)
            and meta.get("shape") is not None
            for tensor_name, meta in stored.items()
        )
        if "quant_format" in entry or shaped_trellis:
            return True
    return False


def _strict_trellis_shape(
    name: str, shape, *, allowed: tuple[int | float, ...] = EXL3_DENSE_BITS
) -> None:
    """Validate a trellis shape and the bitrate it decodes to."""
    if shape is None:
        raise ValueError(f"{name}: trellis tensor requires a 3D shape")
    shape_tuple = tuple(shape)
    if len(shape_tuple) != 3:
        raise ValueError(f"{name}: expected 3D EXL3 trellis shape, got {shape_tuple}")
    width = shape_tuple[2]
    if isinstance(width, bool) or not isinstance(width, numbers.Integral) or width <= 0 or width % 8 != 0:
        raise ValueError(f"{name}: invalid trellis width {width!r}; expected a positive multiple of 8")
    exl3_bits_from_shape(shape_tuple, name=name, allowed=allowed)


@dataclass(frozen=True)
class Exl3GroupGeometry:
    """Byte and trellis-width summary for one classified tensor group."""

    tensors: int
    stored_bytes: int
    trellis_widths: Mapping[int, int]
    bitrates: tuple[int | float, ...]
    invalid_trellis: int
    embedding_tables: int = 0


@dataclass(frozen=True)
class Exl3PackGeometry:
    """Classified tensor groups and byte totals for an EXL3 checkpoint."""

    tensors: int
    stored_bytes: int
    _groups: Mapping[str, Exl3GroupGeometry]

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(sorted(self._groups))

    def group(self, name: str) -> Exl3GroupGeometry:
        return self._groups[name]

    @classmethod
    def from_entries(
        cls,
        entries: Mapping[str, TensorEntry],
        classify: Callable[[str], str | None],
        *,
        reject_invalid_trellis: bool = False,
        allowed: tuple[int | float, ...] = EXL3_DENSE_BITS,
        skip: Callable[[str], bool] | None = None,
    ) -> Exl3PackGeometry:
        """Build group geometry, rejecting unsupported trellis widths.

        With ``reject_invalid_trellis``, every trellis tensor in ``entries``,
        grouped or not, must have a three-dimensional shape whose last
        dimension is a positive multiple of eight.

        ``allowed`` lists the bitrates a trellis width may decode to. A name
        for which ``skip(name)`` is true is exempt from the strict check, from
        the ``invalid_trellis`` count, and from bitrate decoding; its width is
        still recorded in ``trellis_widths`` when the shape is non-empty and
        its last dimension is a positive integer. A 2D ``.trellis`` tensor whose
        sibling ``.signs`` entry is also in ``entries`` is an embedding table:
        it is accepted in both modes, counted in ``embedding_tables``, and not
        decoded to a bitrate. A 2D ``.trellis`` tensor without a sibling
        ``.signs`` entry is rejected in strict mode and counted in
        ``invalid_trellis`` otherwise.
        """
        buckets: dict[str, list[tuple[str, TensorEntry]]] = {}
        stored_bytes = 0
        if reject_invalid_trellis:
            for name, (shape, _) in entries.items():
                if name.endswith(".trellis"):
                    if skip is not None and skip(name):
                        continue
                    if is_exl3_embedding_table(name, shape, entries):
                        continue
                    _strict_trellis_shape(name, shape, allowed=allowed)
        for name, entry in entries.items():
            shape, nbytes = entry
            if nbytes < 0:
                raise ValueError(f"{name}: negative stored byte count {nbytes}")
            stored_bytes += nbytes
            group = classify(name)
            if group is not None:
                buckets.setdefault(group, []).append((name, (shape, nbytes)))

        groups: dict[str, Exl3GroupGeometry] = {}
        for group, members in buckets.items():
            widths: dict[int, int] = {}
            bitrates: set[int | float] = set()
            invalid_trellis = 0
            embedding_tables = 0
            for name, (shape, _) in members:
                if not name.endswith(".trellis"):
                    continue
                if is_exl3_embedding_table(name, shape, entries):
                    embedding_tables += 1
                    continue
                if skip is not None and skip(name):
                    if shape is not None:
                        shape_tuple = tuple(shape)
                        width = shape_tuple[-1] if shape_tuple else None
                        if (
                            isinstance(width, numbers.Integral)
                            and not isinstance(width, bool)
                            and width > 0
                        ):
                            widths[int(width)] = widths.get(int(width), 0) + 1
                    continue
                if shape is None:
                    if reject_invalid_trellis:
                        raise ValueError(f"{name}: trellis tensor requires a 3D shape")
                    invalid_trellis += 1
                    continue
                try:
                    shape_tuple = tuple(shape)
                except TypeError:
                    if reject_invalid_trellis:
                        raise ValueError(f"{name}: trellis tensor requires a 3D shape") from None
                    invalid_trellis += 1
                    continue
                if len(shape_tuple) != 3:
                    if reject_invalid_trellis:
                        raise ValueError(
                            f"{name}: expected 3D EXL3 trellis shape, got {shape_tuple}"
                        )
                    invalid_trellis += 1
                    continue
                width = shape_tuple[2]
                if (
                    isinstance(width, bool)
                    or not isinstance(width, numbers.Integral)
                    or width <= 0
                    or width % 8 != 0
                ):
                    if reject_invalid_trellis:
                        raise ValueError(
                            f"{name}: invalid trellis width {width!r}; expected a positive multiple of 8"
                        )
                    invalid_trellis += 1
                    continue
                bitrates.add(exl3_bits_from_shape(shape_tuple, name=name, allowed=allowed))
                widths[int(width)] = widths.get(int(width), 0) + 1
            groups[group] = Exl3GroupGeometry(
                tensors=len(members),
                stored_bytes=sum(nbytes for _, (_, nbytes) in members),
                trellis_widths=MappingProxyType(dict(sorted(widths.items()))),
                bitrates=tuple(sorted(bitrates)),
                invalid_trellis=invalid_trellis,
                embedding_tables=embedding_tables,
            )
        return cls(
            tensors=len(entries),
            stored_bytes=stored_bytes,
            _groups=MappingProxyType(groups),
        )


def validate_exl3_modules(
    tensor_storage: object,
    *,
    name: str = "tensor_storage",
    allowed: tuple[int | float, ...] = EXL3_DENSE_BITS,
    default_codebook: str | None = None,
    skip_modules: Callable[[str], bool] | None = None,
) -> tuple[str, ...]:
    """Validate EXL3 projection module metadata and return the validated module names.

    Modules holding only 2D embedding trellis tables paired with ``.signs``
    tensors are accepted without projection fields, even when the module
    carries ``quant_format``; without ``quant_format`` such a module is
    skipped and not returned. A ``.signs`` sibling is recognized in any
    module entry of ``tensor_storage``, not only the table's own. ``allowed`` lists the bitrates ``bits_per_weight`` may
    take. ``mul1_multiplier`` is required per module unless
    ``default_codebook`` is ``"mul1"``. A module whose name passes
    ``skip_modules`` is not validated and is not returned. A byte-only
    mapping without module declarations is rejected here; callers gate on
    ``sidecar_describes_modules`` first.
    """
    if not isinstance(tensor_storage, Mapping):
        raise ValueError(f"{name}: expected a tensor_storage mapping")
    validated: list[str] = []
    all_names: set[str] = {
        str(tensor_name)
        for module_entry in tensor_storage.values()
        if isinstance(module_entry, Mapping) and isinstance(module_entry.get("stored_tensors"), Mapping)
        for tensor_name in module_entry["stored_tensors"]
    }
    for module_name, module_entry in tensor_storage.items():
        if skip_modules is not None and skip_modules(str(module_name)):
            continue
        if not isinstance(module_entry, Mapping):
            continue
        stored = module_entry.get("stored_tensors")
        if not isinstance(stored, Mapping):
            stored = {}
        embedding_items = []
        projection_items = []
        for tensor_name, meta in stored.items():
            tensor_name = str(tensor_name)
            if not tensor_name.endswith(".trellis"):
                continue
            shape = meta.get("shape") if isinstance(meta, Mapping) else None
            if is_exl3_embedding_table(tensor_name, shape, all_names):
                embedding_items.append((tensor_name, meta))
            else:
                projection_items.append((tensor_name, meta))
        if embedding_items and not projection_items:
            # Embedding tables carry no MUL1 codebook or projection bitrate.
            continue
        has_quant_format = "quant_format" in module_entry
        if not has_quant_format:
            if projection_items:
                tensor_name = projection_items[0][0]
                raise ValueError(
                    f"{name}: {module_name}: quant_format is required for trellis tensor {tensor_name}"
                )
            continue

        quant_format = module_entry.get("quant_format")
        if not isinstance(quant_format, str) or quant_format.strip().lower() != "exl3":
            raise ValueError(
                f"{name}: {module_name}: quant_format must be 'exl3', got {quant_format!r}"
            )
        try:
            bits = _normalize_exl3_bits(module_entry.get("bits_per_weight"), allowed=allowed)
        except ValueError as exc:
            raise ValueError(f"{name}: {module_name}: bits_per_weight: {exc}") from exc
        if "mul1_multiplier" in module_entry:
            try:
                validate_mul1_sentinel_value(
                    module_entry["mul1_multiplier"], name=f"{module_name}.mul1_multiplier"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name}: {module_name}: mul1_multiplier: {exc}"
                ) from exc
        elif default_codebook is None or str(default_codebook).strip().lower() != "mul1":
            raise ValueError(
                f"{name}: {module_name}: mul1_multiplier: missing with codebook {default_codebook!r}"
            )
        expected_width = 8 * _exl3_half_bits(bits, allowed=allowed)
        if not projection_items and not embedding_items:
            raise ValueError(f"{name}: {module_name}: trellis tensor is required")
        for tensor_name, meta in projection_items:
            shape = meta.get("shape") if isinstance(meta, Mapping) else None
            if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)):
                raise ValueError(
                    f"{name}: {module_name}: trellis {tensor_name} requires a 3D shape"
                )
            try:
                shape_tuple = _shape_tuple(
                    shape, what=f"{name}: {module_name}: trellis {tensor_name} has invalid shape"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name}: {module_name}: trellis {tensor_name} has invalid shape {shape!r}"
                ) from exc
            if len(shape_tuple) != 3:
                raise ValueError(
                    f"{name}: {module_name}: trellis {tensor_name} requires a 3D shape, got {shape_tuple}"
                )
            if shape_tuple[-1] != expected_width:
                raise ValueError(
                    f"{name}: {module_name}: trellis {tensor_name} width {shape_tuple[-1]} "
                    f"does not match bits_per_weight {bits} (expected {expected_width})"
                )
        validated.append(str(module_name))
    return tuple(validated)
