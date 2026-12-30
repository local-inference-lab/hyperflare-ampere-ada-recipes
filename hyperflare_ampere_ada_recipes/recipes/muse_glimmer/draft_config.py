# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable Muse-Glimmer-1.5-30B DFlash2 draft geometry and checkpoint metadata.

Keep this module free of PyTorch, Triton, FlashInfer, and CUDA imports so CLI
help, checkpoint resolution, and offline planning run without a GPU runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
    sidecar_describes_modules,
    validate_exl3_modules,
)

INT4_ASSISTANT_REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"
INT4_ASSISTANT_REVISION = "1966a87abdb368b106ae19d1382667ecf6d0b928"
INT4_ASSISTANT_BYTES = 1_750_399_488
INT4_CONTEXT_KV_EXTRA_BYTES = 35_232_154

DEFAULT_DRAFT_REPOSITORY = INT4_ASSISTANT_REPOSITORY
DEFAULT_DRAFT_REVISION = INT4_ASSISTANT_REVISION
DEFAULT_DRAFT_BYTES = INT4_ASSISTANT_BYTES + INT4_CONTEXT_KV_EXTRA_BYTES

DRAFT_ALLOW_PATTERNS = (
    "config.json",
    "packed_quant_config.json",
    "quantization_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)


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

        if (
            isinstance(qcfg, dict)
            and qcfg.get("quant_method") == "fractional_q4"
            and qcfg.get("bits", 4) == 4
            and qcfg.get("group_size", 256) == 256
        ) or (
            qcfg is None
            and isinstance(packed_quant, dict)
            and "fractional_q4" in str(packed_quant.get("format", "")).lower()
        ):
            weights_format = "int4"
        elif isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).strip().lower() == "exl3":
            codebook = qcfg.get("codebook")
            if codebook is not None and str(codebook).strip().lower() != "mul1":
                raise ValueError(f"Muse-Glimmer DFlash2 EXL3 requires MUL1 codebook, got {codebook!r}")
            # A null or empty tensor_storage in config.json does not shadow a
            # complete sidecar; a byte-only mapping is not validated.
            tensor_storage = qcfg.get("tensor_storage")
            if not isinstance(tensor_storage, dict) or not tensor_storage:
                tensor_storage = (
                    sidecar_quant.get("tensor_storage") if isinstance(sidecar_quant, dict) else None
                )
            if (
                isinstance(tensor_storage, dict)
                and tensor_storage
                and sidecar_describes_modules(tensor_storage)
            ):
                found = set(
                    validate_exl3_modules(
                        tensor_storage, default_codebook=qcfg.get("codebook")
                    )
                )
                layers = int(raw["num_hidden_layers"])
                expected = {"fc"} | {
                    f"layers.{layer}.{group}.{projection}_proj"
                    for layer in range(layers)
                    for group, projection in (
                        ("self_attn", "q"), ("self_attn", "k"), ("self_attn", "v"),
                        ("self_attn", "o"), ("mlp", "gate"), ("mlp", "up"), ("mlp", "down"),
                    )
                }
                if found != expected:
                    missing = sorted(expected - found)
                    unexpected = sorted(found - expected)
                    raise ValueError(
                        "Muse-Glimmer DFlash2 EXL3 sidecar modules do not match the draft layout: "
                        f"missing {missing}, unexpected {unexpected}"
                    )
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

        return cls(raw=raw, weights_format=weights_format)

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


__all__ = [
    "DEFAULT_DRAFT_BYTES",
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
