# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable Muse-Glimmer-1.5-30B DFlash2 draft geometry and checkpoint metadata.

Keep this module free of PyTorch, Triton, FlashInfer, and CUDA imports so CLI
help, checkpoint resolution, and offline planning run without a GPU runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path

INT4_ASSISTANT_REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"
INT4_ASSISTANT_REVISION = "1966a87abdb368b106ae19d1382667ecf6d0b928"

DEFAULT_DRAFT_REPOSITORY = INT4_ASSISTANT_REPOSITORY
DEFAULT_DRAFT_REVISION = INT4_ASSISTANT_REVISION

DRAFT_ALLOW_PATTERNS = (
    "config.json",
    "packed_quant_config.json",
    "quantization_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)

_EXL3_DENSE_BITRATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
_EXL3_AVERAGE_BIT_TOLERANCE = 0.5


def _normalize_exl3_average_bitrate(value) -> float:
    """Validate a pack-wide average bitrate without canonicalizing it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid EXL3 average bitrate {value!r}")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"invalid EXL3 average bitrate {value!r}") from exc
    if not math.isfinite(numeric) or not 0 < numeric <= 16:
        raise ValueError(f"invalid EXL3 average bitrate {value!r}")
    return numeric


def _normalize_exl3_bitrate(value) -> int | float:
    """Validate one canonical per-tensor EXL3 bitrate."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid EXL3 bitrate {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or not (numeric * 2).is_integer():
        raise ValueError(f"invalid EXL3 bitrate {value!r}")
    doubled = int(numeric * 2)
    canonical = doubled // 2 if doubled % 2 == 0 else doubled / 2
    if not any(type(rate) is type(canonical) and rate == canonical for rate in _EXL3_DENSE_BITRATES):
        raise ValueError(f"unsupported EXL3 bitrate {value!r}")
    return canonical


def _parse_exl3_tensor_storage(tensor_storage) -> dict[str, int | float]:
    if not isinstance(tensor_storage, dict):
        raise ValueError("EXL3 tensor_storage must be a mapping")
    bitrates: dict[str, int | float] = {}
    for prefix, entry in tensor_storage.items():
        if not isinstance(prefix, str) or not isinstance(entry, dict):
            raise ValueError(f"invalid EXL3 tensor_storage entry for {prefix!r}")
        if "bits_per_weight" not in entry:
            continue
        bitrates[prefix] = _normalize_exl3_bitrate(entry["bits_per_weight"])
    return bitrates


def has_draft_checkpoint_files(directory: Path) -> bool:
    """Return True when ``directory`` contains a DFlash2 ``config.json`` and safetensors weights."""
    if not directory.is_dir() or not (directory / "config.json").is_file():
        return False
    return (
        (directory / "model.safetensors").is_file()
        or (directory / "model.safetensors.index.json").is_file()
        or any(directory.glob("model-*.safetensors"))
    )


def _extract_rope_theta(raw: dict) -> float:
    rope = raw.get("rope_parameters")
    if isinstance(rope, dict) and "rope_theta" in rope:
        return float(rope["rope_theta"])
    if "rope_theta" in raw:
        return float(raw["rope_theta"])
    raise ValueError("Muse-Glimmer DFlash2 config requires rope_parameters.rope_theta or rope_theta")


@dataclass(frozen=True)
class DraftConfig:
    """Validated DFlash2 block-diffusion drafter configuration for Muse Glimmer 1.5 30B."""

    raw: dict
    weights_format: str
    group_size: int | None = None
    exl3_default_bits: int | float | None = None
    exl3_tensor_bits: dict[str, int | float] | None = None
    exl3_header_bits: dict[str, int | float] | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.weights_format == "int4" and self.int4_group_size != 256:
            raise ValueError("Muse-Glimmer DFlash2 INT4 requires group_size=256")
        if self.weights_format == "exl3":
            quantization = self.raw.get("quantization_config")
            if not isinstance(quantization, dict):
                quantization = {}
            if "bits" in quantization:
                average_bits = _normalize_exl3_average_bitrate(quantization["bits"])
                if self.exl3_default_bits is None:
                    object.__setattr__(self, "exl3_default_bits", average_bits)
            if self.exl3_default_bits is not None:
                object.__setattr__(
                    self,
                    "exl3_default_bits",
                    _normalize_exl3_average_bitrate(self.exl3_default_bits),
                )
            if self.exl3_tensor_bits is None and "tensor_storage" in quantization:
                object.__setattr__(
                    self,
                    "exl3_tensor_bits",
                    _parse_exl3_tensor_storage(quantization["tensor_storage"]),
                )

    @classmethod
    def load(cls, snapshot: str | Path, target_config) -> DraftConfig:
        snap = Path(snapshot)
        raw = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        packed_path = snap / "packed_quant_config.json"
        packed_raw = (
            json.loads(packed_path.read_text(encoding="utf-8")) if packed_path.is_file() else None
        )
        quant_path = snap / "quantization_config.json"
        quant_raw = (
            json.loads(quant_path.read_text(encoding="utf-8")) if quant_path.is_file() else None
        )
        return cls.from_dict(raw, target_config, packed_quant=packed_raw, sidecar_quant=quant_raw)

    @classmethod
    def from_dict(
        cls,
        raw: dict,
        target_config,
        *,
        packed_quant: dict | None = None,
        sidecar_quant: dict | None = None,
    ) -> DraftConfig:
        d = raw.get("dflash_config")
        if not isinstance(d, dict):
            raise ValueError("Muse-Glimmer DFlash2 config missing dflash_config")
        dtype = raw.get("dtype", raw.get("torch_dtype"))
        required = {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 6656,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 19968,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "sliding_window": 2048,
            "use_sliding_window": True,
            "is_causal": False,
            "layer_types": ["sliding_attention"] * 5,
        }
        if dtype != "bfloat16" or any(raw.get(k) != v for k, v in required.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash2 decoder geometry or arithmetic")
        eps = float(raw.get("rms_norm_eps", -1.0))
        if eps not in (1e-5, 1e-6):
            raise ValueError(f"unsupported Muse-Glimmer DFlash2 rms_norm_eps={eps!r}")
        if _extract_rope_theta(raw) != 500000.0:
            raise ValueError("unsupported Muse-Glimmer DFlash2 rope_theta")
        if int(raw.get("vocab_size", 0)) != int(target_config.vocabulary):
            raise ValueError(
                f"Muse-Glimmer DFlash2 vocab_size {raw.get('vocab_size')} != target {target_config.vocabulary}"
            )
        if int(raw.get("num_target_layers", 0)) != int(target_config.layers):
            raise ValueError(
                f"Muse-Glimmer DFlash2 num_target_layers {raw.get('num_target_layers')} != target {target_config.layers}"
            )
        dflash_req = {
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "block_size": 16,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "mask_token_id": 201818,
        }
        if any(d.get(k) != v for k, v in dflash_req.items()):
            raise ValueError("unsupported Muse-Glimmer DFlash2 projector, selector, or context geometry")
        if d.get("output_multiplier", 1.0) != 1.0 or d.get("final_logit_softcapping") is not None:
            raise ValueError("Muse-Glimmer DFlash2 requires unscaled unsoftcapped draft logits")

        qcfg = raw.get("quantization_config")
        if not isinstance(qcfg, dict) and isinstance(sidecar_quant, dict):
            qcfg = sidecar_quant

        packed_is_int4 = (
            qcfg is None
            and isinstance(packed_quant, dict)
            and "fractional_q4" in str(packed_quant.get("format", "")).lower()
        )
        if isinstance(packed_quant, dict) and "fractional_q4" in str(
            packed_quant.get("format", "")
        ).lower():
            packed_group = packed_quant.get("group_size", 256)
            if type(packed_group) is not int or packed_group != 256:
                raise ValueError(
                    "Muse-Glimmer DFlash2 INT4 packed_quant_config.json "
                    f"group_size must be 256, got {packed_group!r}"
                )
        qcfg_is_int4 = (
            isinstance(qcfg, dict)
            and qcfg.get("quant_method") == "fractional_q4"
            and qcfg.get("bits", 4) == 4
        )
        int4_group_size = 256
        if qcfg_is_int4:
            int4_group_size = qcfg.get("group_size", 256)
            if type(int4_group_size) is not int or int4_group_size != 256:
                raise ValueError(
                    "Muse-Glimmer DFlash2 INT4 quantization_config "
                    f"group_size must be 256, got {int4_group_size!r}"
                )
        elif packed_is_int4:
            int4_group_size = packed_quant.get("group_size", 256)

        if qcfg_is_int4 or packed_is_int4:
            weights_format = "int4"
        elif isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).strip().lower() == "exl3":
            codebook = qcfg.get("codebook")
            if codebook is not None and str(codebook).strip().lower() != "mul1":
                raise ValueError(f"Muse-Glimmer DFlash2 EXL3 requires MUL1 codebook, got {codebook!r}")
            weights_format = "exl3"
        elif (
            isinstance(qcfg, dict)
            and qcfg.get("quant_method") == "modelopt"
            and qcfg.get("quant_algo") == "W4A16_NVFP4"
            and qcfg.get("group_size", 16) == 16
        ):
            weights_format = "nvfp4"
        elif qcfg is None:
            weights_format = "bf16"
        else:
            raise ValueError(f"unsupported Muse-Glimmer DFlash2 quantization_config: {qcfg!r}")

        exl3_default_bits = None
        exl3_tensor_bits = None
        if weights_format == "exl3":
            if isinstance(qcfg, dict) and "bits" in qcfg:
                exl3_default_bits = _normalize_exl3_average_bitrate(qcfg["bits"])
            merged_bits: dict[str, int | float] = {}
            for source in (qcfg, sidecar_quant):
                if not isinstance(source, dict) or "tensor_storage" not in source:
                    continue
                parsed = _parse_exl3_tensor_storage(source["tensor_storage"])
                for prefix, bitrate in parsed.items():
                    if prefix in merged_bits and merged_bits[prefix] != bitrate:
                        raise ValueError(f"conflicting EXL3 bitrate metadata for {prefix}")
                    merged_bits[prefix] = bitrate
            exl3_tensor_bits = merged_bits or None

        return cls(
            raw=raw,
            weights_format=weights_format,
            group_size=int4_group_size if weights_format == "int4" else None,
            exl3_default_bits=exl3_default_bits,
            exl3_tensor_bits=exl3_tensor_bits,
        )

    @property
    def int4_group_size(self) -> int:
        """Return the normalized fractional-Q4 group size used by the loader and byte math."""
        if self.group_size is not None:
            return self.group_size
        quantization = self.raw.get("quantization_config")
        if isinstance(quantization, dict):
            group_size = quantization.get("group_size", 256)
            if type(group_size) is not int or group_size <= 0:
                raise ValueError(f"invalid INT4 group_size={group_size!r}")
            return group_size
        return 256

    def fractional_q4_projection_bytes(
        self, shape_n: int, shape_k: int, *, rows=None, columns=None
    ) -> int:
        """Return packed weights plus BF16 scales and zero-points for one INT4 projection.

        ``DraftWeights.load`` reads ``weight_packed`` as one byte per two weights
        and ``weight_scale``/``weight_offset`` as one value per group.
        ``make_fractional_q4_humming_weight`` keeps both auxiliary tensors in
        BF16, so the planner counts four bytes per group in addition to packed
        weights. Optional row and column bounds describe one resident shard.
        """
        if rows is not None and columns is not None:
            raise ValueError("an INT4 projection cannot shard both rows and columns")
        group_size = self.int4_group_size
        if shape_n < 0 or shape_k < 0 or shape_k % group_size or shape_k % 8:
            raise ValueError(
                f"INT4 projection shape ({shape_n}, {shape_k}) does not fit group_size={group_size}"
            )
        local_n = shape_n
        local_k = shape_k

        def validate_bounds(bounds, extent: int, label: str, *, padded: bool) -> None:
            if len(bounds) != 2 or any(type(bound) is not int for bound in bounds):
                raise ValueError(f"{label} must be a [start, end) pair, got {bounds!r}")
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

        if rows is not None:
            validate_bounds(rows, shape_n, "INT4 output rows", padded=True)
            local_n = rows[1] - rows[0]
        if columns is not None:
            validate_bounds(columns, shape_k, "INT4 input columns", padded=False)
            local_k = columns[1] - columns[0]
        if local_n < 0 or local_k <= 0 or local_k % group_size or local_k % 8:
            raise ValueError(
                f"INT4 shard shape ({local_n}, {local_k}) does not fit group_size={group_size}"
            )
        groups = local_k // group_size
        return local_n * (local_k // 2) + 2 * local_n * groups * 2

    def int4_payload_bytes(self, vocabulary: int, shard=None) -> int:
        """Return the INT4 assistant payload read by one whole-model or TP rank.

        This excludes the fused context K/V load counted by ``context_kv_bytes``.
        Norms, selector tensors, and convolution tensors are whole reads on every
        rank; projection rows or input columns follow the draft TP partitions.
        """
        if self.weights_format != "int4":
            raise ValueError(f"INT4 draft payload requires weights_format='int4', got {self.weights_format!r}")
        if shard is not None and shard.world_size not in (1, 2):
            raise ValueError("Muse-Glimmer draft supports TP=1 or TP=2")
        sharded = shard is not None and shard.world_size > 1
        hidden = self.hidden
        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        inter = self.intermediate
        aux_dim = len(self.target_layer_ids) * hidden

        def rows(extent: int):
            return self._draft_output_rows(shard, extent) if sharded else None

        def columns(extent: int):
            return self._draft_input_columns(shard, extent) if sharded else None

        def projection(shape_n: int, shape_k: int, *, row_bounds=None, column_bounds=None) -> int:
            return self.fractional_q4_projection_bytes(
                shape_n, shape_k, rows=row_bounds, columns=column_bounds
            )

        def bf16(elements: int) -> int:
            return elements * 2

        payload = (
            projection(hidden, aux_dim, row_bounds=rows(hidden))
            + bf16(hidden)
            + bf16(hidden)
            + bf16(self.selector_rank * hidden)
            + 2 * bf16(vocabulary * self.selector_rank)
        )
        conv_projection_rows = 2 * self.conv_taps * (hidden // self.conv_group)
        for _ in range(self.layers):
            payload += (
                bf16(hidden)
                + bf16(hidden)
                + bf16(self.head_dim)
                + bf16(self.head_dim)
                + 2 * bf16(2 * self.conv_taps * hidden)
                + 2 * bf16(conv_projection_rows * hidden)
                + projection(q_dim, hidden, row_bounds=rows(q_dim))
                + 2 * projection(kv_dim, hidden, row_bounds=rows(kv_dim))
                + projection(hidden, q_dim, column_bounds=columns(q_dim))
                + 2 * projection(inter, hidden, row_bounds=rows(inter))
                + projection(hidden, inter, column_bounds=columns(inter))
            )
        return payload

    def context_kv_bytes(self, shard=None, *, bits=None, sentinel_bytes: int = 0) -> int:
        """Return the context K/V bytes read by one whole-model or TP rank.

        INT4 keeps one fused K/V projection group and partitions each member's
        output rows. EXL3 has no no-shard duplicate, but a TP2 shard reads a
        second, identically partitioned K/V copy.
        """
        if shard is not None and shard.world_size not in (1, 2):
            raise ValueError("Muse-Glimmer draft supports TP=1 or TP=2")
        sharded = shard is not None and shard.world_size > 1
        if sharded and self.weights_format not in ("int4", "exl3"):
            raise ValueError("Muse-Glimmer draft tensor parallelism requires INT4 or EXL3 weights")
        if self.weights_format == "int4":
            kv_dim = self.kv_heads * self.head_dim
            rows = self._draft_output_rows(shard, kv_dim) if sharded else None
            return self.layers * 2 * self.fractional_q4_projection_bytes(
                kv_dim, self.hidden, rows=rows
            )
        if self.weights_format != "exl3" or not sharded:
            return 0
        kv_dim = self.kv_heads * self.head_dim
        rows = self._exl3_output_rows(shard, kv_dim)
        total = 0
        for layer in range(self.layers):
            for kind in ("k", "v"):
                prefix = f"layers.{layer}.self_attn.{kind}_proj"
                total += self.exl3_projection_bytes(
                    kv_dim,
                    self.hidden,
                    rows=rows,
                    bits=bits,
                    prefix=prefix,
                    sentinel_bytes=sentinel_bytes,
                )
        return total

    @staticmethod
    def _draft_output_rows(shard, extent: int):
        if shard is None or shard.world_size == 1:
            return None
        if extent % (shard.world_size * 128) == 0:
            return shard.partition(extent, alignment=128)
        return shard.padded_partition(extent, alignment=128)

    @staticmethod
    def _draft_input_columns(shard, extent: int):
        if shard is None or shard.world_size == 1:
            return None
        return shard.partition(extent, alignment=128)

    @staticmethod
    def _exl3_output_rows(shard, extent: int):
        return DraftConfig._draft_output_rows(shard, extent)

    def _exl3_bitrate(self, bits, prefix: str | None = None) -> float:
        expected = (
            self.exl3_expected_bits(prefix)
            if prefix is not None
            else self.exl3_default_bits
        )
        canonical_tensor = prefix is not None and (
            (self.exl3_tensor_bits and prefix in self.exl3_tensor_bits)
            or (self.exl3_header_bits and prefix in self.exl3_header_bits)
        )
        if bits is not None:
            override = (
                _normalize_exl3_bitrate(bits)
                if canonical_tensor
                else _normalize_exl3_average_bitrate(bits)
            )
            if expected is not None and override != expected:
                if prefix is None:
                    raise ValueError(
                        f"EXL3 bitrate override {override} disagrees with validated "
                        f"global bitrate {expected}"
                    )
                raise ValueError(
                    f"EXL3 bitrate override {override} disagrees with validated "
                    f"metadata {expected} for {prefix}"
                )
        if expected is not None:
            return float(expected)
        if bits is not None:
            bits = (
                _normalize_exl3_bitrate(bits)
                if canonical_tensor
                else _normalize_exl3_average_bitrate(bits)
            )
        if bits is None:
            bits = self.exl3_default_bits
        if bits is None:
            quantization = self.raw.get("quantization_config")
            bits = quantization.get("bits") if isinstance(quantization, dict) else None
        if bits is None:
            raise ValueError("EXL3 byte accounting requires a positive numeric bitrate")
        return _normalize_exl3_average_bitrate(bits)

    def exl3_expected_bits(self, prefix: str) -> int | float | None:
        """Return exact tensor metadata or the pack-wide average fallback."""
        if self.weights_format != "exl3":
            raise ValueError("EXL3 bitrate lookup requires weights_format='exl3'")
        if self.exl3_tensor_bits and prefix in self.exl3_tensor_bits:
            return self.exl3_tensor_bits[prefix]
        if self.exl3_header_bits and prefix in self.exl3_header_bits:
            return self.exl3_header_bits[prefix]
        if self.exl3_default_bits is not None:
            return self.exl3_default_bits
        quantization = self.raw.get("quantization_config")
        bits = quantization.get("bits") if isinstance(quantization, dict) else None
        return None if bits is None else _normalize_exl3_average_bitrate(bits)

    def exl3_projection_bytes(
        self,
        shape_n: int,
        shape_k: int,
        *,
        rows=None,
        columns=None,
        bits=None,
        prefix: str | None = None,
        sentinel_bytes: int = 0,
    ) -> int:
        """Return the trellis, scale, and optional sentinel bytes for one read.

        ``shape_n`` is the logical output width and ``shape_k`` the exact input
        width. Output-row partitions may include a zero-filled resident tail;
        input-column partitions must be exact and 128-feature aligned. The
        optional ``sentinel_bytes`` value is the stored size of each MUL1
        validation tensor; the default excludes that metadata from resident
        weight bytes.
        """
        if self.weights_format != "exl3":
            raise ValueError("EXL3 projection accounting requires weights_format='exl3'")
        if rows is not None and columns is not None:
            raise ValueError("an EXL3 projection cannot shard both rows and columns")
        if type(shape_n) is not int or type(shape_k) is not int or shape_n <= 0 or shape_k <= 0:
            raise ValueError("EXL3 projection extents must be positive integers")
        if shape_k % 16:
            raise ValueError("EXL3 input features must be whole 16-feature blocks")
        if type(sentinel_bytes) is not int or sentinel_bytes < 0:
            raise ValueError("sentinel_bytes must be a nonnegative integer")
        padded_n = ((shape_n + 127) // 128) * 128
        local_k = shape_k
        local_n = padded_n
        if rows is not None:
            if len(rows) != 2:
                raise ValueError("EXL3 output rows must be a [start, end) pair")
            if rows[0] % 128 or rows[1] % 128:
                raise ValueError("EXL3 output rows must be 128-feature aligned")
            local_n = rows[1] - rows[0]
        if columns is not None:
            if len(columns) != 2:
                raise ValueError("EXL3 input columns must be a [start, end) pair")
            if columns[0] % 128 or columns[1] % 128:
                raise ValueError("EXL3 input columns must be 128-feature aligned")
            local_k = columns[1] - columns[0]
        if local_k <= 0 or local_n <= 0 or local_k % 16 or local_n % 16:
            raise ValueError("EXL3 shard extents must be positive whole 16-feature blocks")
        bitrate = self._exl3_bitrate(bits, prefix)
        canonical_tensor = prefix is not None and (
            (self.exl3_tensor_bits and prefix in self.exl3_tensor_bits)
            or (self.exl3_header_bits and prefix in self.exl3_header_bits)
        )
        if not canonical_tensor and float(bitrate) not in _EXL3_DENSE_BITRATES:
            raise ValueError(
                f"per-tensor EXL3 bitrate metadata required for {prefix or 'projection'} "
                "byte planning; load with tensor shapes or provide "
                "quantization_config.tensor_storage"
            )
        trellis_bytes = local_k * local_n * bitrate / 8
        if not trellis_bytes.is_integer():
            raise ValueError("EXL3 trellis byte count is not an integer")
        return int(trellis_bytes) + 2 * (local_k + local_n) + sentinel_bytes

    def exl3_payload_bytes(
        self,
        vocabulary: int,
        shard=None,
        *,
        bits=None,
        sentinel_bytes: int = 0,
    ) -> int:
        """Return primary EXL3 draft bytes read by one whole-model or TP rank.

        Norms, selector tensors, convolution tensors, and validation sentinels
        are whole reads on every rank. The optional second context K/V copy is
        accounted separately by :meth:`context_kv_bytes`.
        """
        if self.weights_format != "exl3":
            raise ValueError("EXL3 payload accounting requires weights_format='exl3'")
        if shard is not None and shard.world_size not in (1, 2):
            raise ValueError("Muse-Glimmer EXL3 draft supports TP=1 or TP=2")
        sharded = shard is not None and shard.world_size > 1
        h = self.hidden
        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        inter = self.intermediate
        aux_dim = len(self.target_layer_ids) * h

        def rows(extent: int):
            return self._exl3_output_rows(shard, extent) if sharded else None

        def columns(extent: int):
            return shard.partition(extent, alignment=128) if sharded else None

        def projection(
            prefix: str,
            shape_n: int,
            shape_k: int,
            *,
            row_bounds=None,
            column_bounds=None,
        ) -> int:
            return self.exl3_projection_bytes(
                shape_n,
                shape_k,
                rows=row_bounds,
                columns=column_bounds,
                bits=bits,
                prefix=prefix,
                sentinel_bytes=sentinel_bytes,
            )

        payload = projection("fc", h, aux_dim, row_bounds=rows(h))
        payload += 2 * h * 2
        payload += self.selector_rank * h * 2
        payload += 2 * vocabulary * self.selector_rank * 2
        conv_rows = 2 * self.conv_taps * (h // self.conv_group)
        for layer in range(self.layers):
            base = f"layers.{layer}"
            payload += 2 * h * 2 + 2 * self.head_dim * 2
            payload += 2 * (2 * self.conv_taps * h) * 2
            payload += 2 * conv_rows * h * 2
            payload += projection(
                f"{base}.self_attn.q_proj", q_dim, h, row_bounds=rows(q_dim)
            )
            payload += projection(
                f"{base}.self_attn.k_proj", kv_dim, h, row_bounds=rows(kv_dim)
            )
            payload += projection(
                f"{base}.self_attn.v_proj", kv_dim, h, row_bounds=rows(kv_dim)
            )
            payload += projection(
                f"{base}.self_attn.o_proj",
                h,
                q_dim,
                column_bounds=columns(q_dim),
            )
            payload += projection(
                f"{base}.mlp.gate_proj", inter, h, row_bounds=rows(inter)
            )
            payload += projection(
                f"{base}.mlp.up_proj", inter, h, row_bounds=rows(inter)
            )
            payload += projection(
                f"{base}.mlp.down_proj",
                h,
                inter,
                column_bounds=columns(inter),
            )
        return payload

    @property
    def dflash(self) -> dict:
        return self.raw["dflash_config"]

    @property
    def layers(self) -> int:
        return int(self.raw["num_hidden_layers"])

    @property
    def hidden(self) -> int:
        return int(self.raw["hidden_size"])

    @property
    def intermediate(self) -> int:
        return int(self.raw["intermediate_size"])

    @property
    def heads(self) -> int:
        return int(self.raw["num_attention_heads"])

    @property
    def kv_heads(self) -> int:
        return int(self.raw["num_key_value_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.raw["head_dim"])

    @property
    def window(self) -> int:
        return int(self.raw["sliding_window"])

    @property
    def eps(self) -> float:
        return float(self.raw["rms_norm_eps"])

    @property
    def rope_theta(self) -> float:
        return _extract_rope_theta(self.raw)

    @property
    def block_size(self) -> int:
        return int(self.dflash["block_size"])

    @property
    def mask_token_id(self) -> int:
        return int(self.dflash["mask_token_id"])

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(int(i) for i in self.dflash["target_layer_ids"])

    @property
    def conv_taps(self) -> int:
        return int(self.dflash["conv_kernel_size"])

    @property
    def conv_group(self) -> int:
        return int(self.dflash["conv_group_size"])

    @property
    def selector_rank(self) -> int:
        return int(self.dflash["selector_rank"])

    @property
    def selector_top_k(self) -> int:
        return int(self.dflash["selector_top_k"])


def _exl3_header_bitrate_metadata(tensors) -> tuple[dict[str, int | float], float]:
    """Derive canonical projection rates and their weight-weighted average from header shapes."""
    bitrates: dict[str, int | float] = {}
    weighted_bits = 0.0
    weight_count = 0
    for name, tensor in tensors.items():
        if not name.endswith(".trellis"):
            continue
        shape = tuple(tensor.shape)
        if len(shape) != 3 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"{name}: invalid EXL3 trellis shape {shape!r}")
        bitrate = _normalize_exl3_bitrate(shape[2] / 16)
        bitrates[name[: -len(".trellis")]] = bitrate
        # A trellis tile has 16 by 16 weights; its third dimension stores
        # 16 times the per-tensor bitrate in int16 words.
        weights = shape[0] * shape[1] * 256
        weight_count += weights
        weighted_bits += weights * float(bitrate)
    if not bitrates or weight_count == 0:
        raise ValueError("EXL3 tensor metadata requires nonempty trellis tensors")
    return bitrates, weighted_bits / weight_count


def _with_exl3_header_bits(cfg: DraftConfig, tensors) -> DraftConfig:
    """Attach header-derived rates used for exact loader and planner accounting.

    The config.json bitrate is a pack-wide average. When no explicit per-tensor
    bitrate metadata exists, it is only a loose consistency check; the safetensors
    shapes supply the canonical rate for each projection.
    """
    if cfg.weights_format != "exl3":
        return cfg
    header_bits, average_bits = _exl3_header_bitrate_metadata(tensors)
    if cfg.exl3_default_bits is not None and not cfg.exl3_tensor_bits:
        if abs(average_bits - float(cfg.exl3_default_bits)) > _EXL3_AVERAGE_BIT_TOLERANCE:
            raise ValueError(
                f"EXL3 average bitrate {cfg.exl3_default_bits} is inconsistent "
                f"with tensor metadata average {average_bits:.6g}"
            )
    return replace(cfg, exl3_header_bits=header_bits)


def _int4_tensor_metadata(
    cfg: DraftConfig, vocabulary: int
) -> dict[str, tuple[tuple[int, ...], tuple[str, ...]]]:
    """Return the INT4 tensor names, shapes, and supported storage dtypes read by the loader."""
    if cfg.weights_format != "int4":
        raise ValueError(f"INT4 tensor metadata requires weights_format='int4', got {cfg.weights_format!r}")
    hidden = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    group_size = cfg.int4_group_size
    metadata: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {}

    def bf16(name: str, shape: tuple[int, ...]) -> None:
        metadata[name] = (shape, ("BF16",))

    def linear(prefix: str, shape_n: int, shape_k: int) -> None:
        metadata[f"{prefix}.weight_packed"] = ((shape_n, shape_k // 2), ("U8",))
        metadata[f"{prefix}.weight_scale"] = (
            (shape_n, shape_k // group_size),
            ("F16", "BF16", "F32"),
        )
        metadata[f"{prefix}.weight_offset"] = (
            (shape_n, shape_k // group_size),
            ("F16", "BF16", "F32"),
        )

    linear("fc", hidden, len(cfg.target_layer_ids) * hidden)
    bf16("hidden_norm.weight", (hidden,))
    bf16("norm.weight", (hidden,))
    bf16("candidate_selector.hidden_projection.weight", (cfg.selector_rank, hidden))
    bf16("candidate_selector.predecessor_codebook", (vocabulary, cfg.selector_rank))
    bf16("candidate_selector.successor_codebook", (vocabulary, cfg.selector_rank))
    conv_projection_rows = 2 * cfg.conv_taps * (hidden // cfg.conv_group)
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        bf16(f"{base}.input_layernorm.weight", (hidden,))
        bf16(f"{base}.post_attention_layernorm.weight", (hidden,))
        for conv in ("attention_conv", "mlp_conv"):
            bf16(f"{base}.{conv}.base_kernel", (2, cfg.conv_taps, hidden))
            bf16(f"{base}.{conv}.kernel_projection.weight", (conv_projection_rows, hidden))
        bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,))
        bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,))
        linear(f"{base}.self_attn.q_proj", q_dim, hidden)
        linear(f"{base}.self_attn.k_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.v_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.o_proj", hidden, q_dim)
        linear(f"{base}.mlp.gate_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.up_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.down_proj", hidden, cfg.intermediate)
    return metadata


def _draft_tensor_metadata(
    cfg: DraftConfig, vocabulary: int, tensors=None
) -> tuple[
    dict[str, tuple[tuple[int, ...], tuple[str, ...]]],
    dict[str, tuple[tuple[int, ...], tuple[str, ...]]],
]:
    """Return required and optional tensor shapes and storage dtypes for a draft."""
    if cfg.weights_format == "int4":
        return _int4_tensor_metadata(cfg, vocabulary), {}
    required: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {}
    optional: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {}
    raw_dtypes = ("BF16", "F16") if cfg.weights_format == "exl3" else ("BF16",)

    def bf16(name: str, shape: tuple[int, ...]) -> None:
        required[name] = (shape, raw_dtypes)

    def linear(prefix: str, shape_n: int, shape_k: int) -> None:
        if cfg.weights_format == "bf16":
            required[f"{prefix}.weight"] = ((shape_n, shape_k), ("BF16",))
        elif cfg.weights_format == "nvfp4":
            if shape_k % 16:
                raise ValueError(f"{prefix}: NVFP4 input width must be 16-aligned")
            required[f"{prefix}.weight"] = ((shape_n, shape_k // 2), ("U8",))
            required[f"{prefix}.weight_scale"] = (
                (shape_n, shape_k // 16),
                ("F8_E4M3",),
            )
            required[f"{prefix}.weight_scale_2"] = ((), ("F32",))
        elif cfg.weights_format == "exl3":
            if shape_k % 16:
                raise ValueError(f"{prefix}: EXL3 input width must be 16-aligned")
            bits = (
                cfg.exl3_tensor_bits.get(prefix)
                if cfg.exl3_tensor_bits
                else None
            )
            if bits is None and tensors is not None:
                trellis = tensors.get(f"{prefix}.trellis")
                if trellis is not None and len(trellis.shape) == 3:
                    # Without explicit per-tensor metadata, the header shape,
                    # not the pack-wide average, defines the storage width.
                    bits = _normalize_exl3_bitrate(trellis.shape[2] / 16)
            if bits is None and cfg.exl3_header_bits:
                bits = cfg.exl3_header_bits.get(prefix)
            if bits is None:
                bits = cfg.exl3_default_bits
            if bits is None:
                quantization = cfg.raw.get("quantization_config")
                bits = quantization.get("bits") if isinstance(quantization, dict) else None
            if bits is None:
                raise ValueError(f"{prefix}: EXL3 tensor metadata requires a bitrate")
            # Shape derivation is only possible for a canonical tensor rate.
            # An average bitrate must first be resolved from safetensors shapes.
            bits = _normalize_exl3_bitrate(bits)
            padded_n = ((shape_n + 127) // 128) * 128
            required[f"{prefix}.trellis"] = (
                (shape_k // 16, padded_n // 16, int(bits * 16)),
                ("I16",),
            )
            required[f"{prefix}.suh"] = ((shape_k,), ("F16",))
            required[f"{prefix}.svh"] = ((padded_n,), ("F16",))
            optional[f"{prefix}.mul1"] = ((), ("I32", "U32", "I64"))
        else:
            raise ValueError(f"unsupported draft format {cfg.weights_format!r}")

    linear("fc", cfg.hidden, len(cfg.target_layer_ids) * cfg.hidden)
    bf16("hidden_norm.weight", (cfg.hidden,))
    bf16("norm.weight", (cfg.hidden,))
    bf16("candidate_selector.hidden_projection.weight", (cfg.selector_rank, cfg.hidden))
    bf16("candidate_selector.predecessor_codebook", (vocabulary, cfg.selector_rank))
    bf16("candidate_selector.successor_codebook", (vocabulary, cfg.selector_rank))
    conv_projection_rows = 2 * cfg.conv_taps * (cfg.hidden // cfg.conv_group)
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        bf16(f"{base}.input_layernorm.weight", (cfg.hidden,))
        bf16(f"{base}.post_attention_layernorm.weight", (cfg.hidden,))
        for conv in ("attention_conv", "mlp_conv"):
            bf16(f"{base}.{conv}.base_kernel", (2, cfg.conv_taps, cfg.hidden))
            bf16(f"{base}.{conv}.kernel_projection.weight", (conv_projection_rows, cfg.hidden))
        bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,))
        bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,))
        linear(f"{base}.self_attn.q_proj", q_dim, cfg.hidden)
        linear(f"{base}.self_attn.k_proj", kv_dim, cfg.hidden)
        linear(f"{base}.self_attn.v_proj", kv_dim, cfg.hidden)
        linear(f"{base}.self_attn.o_proj", cfg.hidden, q_dim)
        linear(f"{base}.mlp.gate_proj", cfg.intermediate, cfg.hidden)
        linear(f"{base}.mlp.up_proj", cfg.intermediate, cfg.hidden)
        linear(f"{base}.mlp.down_proj", cfg.hidden, cfg.intermediate)
    return required, optional


# These are the only draft geometry values accepted by ``DraftConfig.from_dict``.
_DEFAULT_DRAFT_CONFIG = DraftConfig(
    raw={
        "num_hidden_layers": 5,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "dflash_config": {
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "block_size": 16,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "mask_token_id": 201818,
        },
    },
    weights_format="int4",
)
_DEFAULT_TARGET_VOCABULARY = 202_048

INT4_ASSISTANT_BYTES = _DEFAULT_DRAFT_CONFIG.int4_payload_bytes(_DEFAULT_TARGET_VOCABULARY)
INT4_CONTEXT_KV_EXTRA_BYTES = _DEFAULT_DRAFT_CONFIG.context_kv_bytes()
DEFAULT_DRAFT_BYTES = INT4_ASSISTANT_BYTES
DEFAULT_DRAFT_CONTEXT_BYTES = INT4_CONTEXT_KV_EXTRA_BYTES


__all__ = [
    "DEFAULT_DRAFT_BYTES",
    "DEFAULT_DRAFT_CONTEXT_BYTES",
    "DEFAULT_DRAFT_REPOSITORY",
    "DEFAULT_DRAFT_REVISION",
    "DRAFT_ALLOW_PATTERNS",
    "DraftConfig",
    "INT4_ASSISTANT_BYTES",
    "INT4_ASSISTANT_REPOSITORY",
    "INT4_ASSISTANT_REVISION",
    "INT4_CONTEXT_KV_EXTRA_BYTES",
    "has_draft_checkpoint_files",
]
