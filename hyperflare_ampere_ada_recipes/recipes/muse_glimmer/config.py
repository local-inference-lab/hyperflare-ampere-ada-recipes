# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# The vision geometry constants and the vision_config field checks are derived
# from the Muse Glimmer recipe in the WynnD/hyperflare-recipes repository on
# GitHub, commit 3c0835afc7c78c0469ebac6151eb8f96f9cf0d8e, Apache-2.0. The EXL3
# vision bitrate check and the numeric type checks were written for this
# repository.

"""Offline configuration for Muse Glimmer 1.5 30B text, images, and quantization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path

from ignition.preparation.quantization import quantized_layers

PAGE_TOKENS = 128
PREFIX = "model.language_model"
WEIGHTS_FORMATS = ("int4", "nvfp4", "exl3")
VISION_PATCH_CAPACITIES = (1024, 4096, 16384)
VISION_MAX_IMAGES = 4
VISION_FEATURES = 16384
VISION_WIDTH = 6656
VISION_PIXEL_WIDTH = 1176
VISION_PATCHES_PER_FEATURE = 4
EXL3_VISION_BITS = 6
EXL3_VISION_WORD_WIDTH = 16 * EXL3_VISION_BITS
VISION_TOWER_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


def _exl3_vision_bits(quant_cfg: Mapping) -> int:
    """Return the EXL3 vision bitrate; the only accepted declared value is 6 bits."""
    raw = quant_cfg.get("vision_bits")
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(raw)
        or float(raw) != EXL3_VISION_BITS
    ):
        raise ValueError(
            "Muse-Glimmer EXL3 requires quantization_config.vision_bits="
            f"{EXL3_VISION_BITS}, got {raw!r}"
        )
    return EXL3_VISION_BITS


def _vision_config(config: Mapping) -> dict | None:
    """Return validated image geometry, or None when image geometry is absent."""
    raw = config.get("vision_config")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("Muse-Glimmer vision_config requires a mapping")
    vision = dict(raw)
    if (
        config.get("image_token_id") != 200092
        or config.get("video_token_id") != 200091
        or config.get("out_hidden_size") != 6144
        or config.get("projector_hidden_size") != 4096
        or config.get("projector_hidden_act") != "gelu"
    ):
        raise ValueError("unsupported Muse-Glimmer image projection or media token geometry")
    expected = {
        "model_type": "muse_glimmer_vision",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 16,
        "num_hidden_layers": 50,
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "hidden_act": "gelu",
    }
    for key, value in expected.items():
        if vision.get(key) != value or (type(value) is int and type(vision.get(key)) is not int):
            raise ValueError(f"Muse Glimmer 1.5 vision geometry requires {key}={value!r}")
    layer_types = vision.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != expected["num_hidden_layers"]
        or any(kind not in ("window_attention", "full_attention") for kind in layer_types)
    ):
        raise ValueError("Muse-Glimmer vision layer_types must declare 50 attention layers")
    eps = vision.get("layer_norm_eps")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Muse-Glimmer vision normalization requires positive finite layer_norm_eps")
    rope = vision.get("rope_parameters", {})
    if not isinstance(rope, Mapping):
        raise ValueError("Muse-Glimmer vision rope requires positive rope_parameters.rope_theta")
    theta = rope.get("rope_theta", -1)
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0:
        raise ValueError("Muse-Glimmer vision rope requires positive rope_parameters.rope_theta")
    return vision


@dataclass(frozen=True)
class AttentionGeometry:
    """Per-layer GQA and sliding-window geometry for Muse Glimmer 1.5 30B."""

    heads: int
    kv_heads: int
    key_dim: int
    value_dim: int
    rotary_dim: int
    theta: float
    window: int


@dataclass(frozen=True)
class ModelConfig:
    """Validated Muse Glimmer 1.5 30B text and image configuration."""

    text: dict
    quantization: dict
    weights_format: str
    vision: dict | None = None
    vision_bits: int | None = None

    @classmethod
    def load(cls, snapshot: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, config: Mapping) -> ModelConfig:
        if (
            config.get("model_type") != "muse_glimmer"
            or config.get("architectures") != ["MuseGlimmerForConditionalGeneration"]
        ):
            raise ValueError("Muse-Glimmer requires MuseGlimmerForConditionalGeneration")
        c = config.get("text_config")
        if not isinstance(c, Mapping):
            raise ValueError("Muse-Glimmer config.json requires a text_config mapping")
        c = dict(c)
        if (
            c.get("model_type") != "muse_glimmer_text"
            or c.get("hidden_activation") != "silu"
            or c.get("attention_bias", False)
            or c.get("tie_word_embeddings", False)
        ):
            raise ValueError("unsupported Muse-Glimmer text projection or embedding arithmetic")
        geometry = dict(
            hidden_size=6656,
            intermediate_size=19968,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            num_hidden_layers=52,
            vocab_size=202048,
            sliding_window=2048,
        )
        for key, expected in geometry.items():
            if type(c.get(key)) is not int or c[key] != expected:
                raise ValueError(f"Muse Glimmer 1.5 30B requires {key}={expected}")
        if c.get("layer_types") != (["sliding_attention"] * 3 + ["full_attention"]) * 13:
            raise ValueError("Muse Glimmer 1.5 requires a full attention layer after each three sliding layers")
        if c.get("layer_rope_theta") != [500000.0, 500000.0, 500000.0, 0] * 13:
            raise ValueError("Muse Glimmer 1.5 uses rotary positions only on the sliding layers")
        rope_params = c.get("rope_parameters", {})
        if rope_params and rope_params.get("rope_type") != "default":
            raise ValueError(f"unsupported Muse-Glimmer rope_type {rope_params.get('rope_type')!r}")
        for scalar in (
            "rms_norm_eps",
            "post_norm_eps",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
        ):
            val = c.get(scalar)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"Muse-Glimmer requires positive finite {scalar}, got {val!r}")

        quant_cfg = config.get("quantization_config")
        if isinstance(quant_cfg, Mapping) and quant_cfg.get("quant_method") == "fractional_q4":
            group_size = quant_cfg.get("group_size", 256)
            if type(group_size) is not int or group_size != 256:
                raise ValueError(f"Muse-Glimmer fractional_q4 requires group_size=256, got {group_size!r}")
            bits = quant_cfg.get("bits", 4)
            if type(bits) is not int or bits != 4:
                raise ValueError(f"Muse-Glimmer fractional_q4 requires bits=4, got {bits!r}")
            return cls(
                text=c,
                quantization=dict(quant_cfg),
                weights_format="int4",
                vision=_vision_config(config),
            )

        if isinstance(quant_cfg, Mapping) and str(quant_cfg.get("quant_method", "")).strip().lower() == "exl3":
            codebook = quant_cfg.get("codebook")
            if codebook is not None and str(codebook).strip().lower() != "mul1":
                raise ValueError(f"Muse-Glimmer EXL3 requires MUL1 codebook, got {codebook!r}")
            return cls(
                text=c,
                quantization=dict(quant_cfg),
                weights_format="exl3",
                vision=_vision_config(config),
                vision_bits=_exl3_vision_bits(quant_cfg),
            )

        quant = quantized_layers(dict(config))
        expected = {PREFIX + ".embed_tokens": "W4A16_NVFP4", "lm_head": "W4A16_NVFP4"}
        for layer in range(c["num_hidden_layers"]):
            base = f"{PREFIX}.layers.{layer}"
            for name in ("q", "k", "v", "gate", "o"):
                expected[f"{base}.self_attn.{name}_proj"] = "W4A16_NVFP4"
            for name in ("gate", "up", "down"):
                expected[f"{base}.mlp.{name}_proj"] = "NVFP4"
        for name, algo in expected.items():
            if quant.get(name) != {"quant_algo": algo, "group_size": 16}:
                raise ValueError(f"{name} requires ModelOpt {algo} with group size 16")
        return cls(
            text=c,
            quantization=quant,
            weights_format="nvfp4",
            vision=_vision_config(config),
        )

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def intermediate(self) -> int:
        return self.text["intermediate_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    def attention(self, layer: int) -> AttentionGeometry:
        c = self.text
        theta = float(c["layer_rope_theta"][layer])
        return AttentionGeometry(
            heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"],
            key_dim=c["head_dim"],
            value_dim=c["head_dim"],
            rotary_dim=c["head_dim"] if theta > 0.0 else 0,
            theta=theta,
            window=c["sliding_window"] if c["layer_types"][layer] == "sliding_attention" else -1,
        )
