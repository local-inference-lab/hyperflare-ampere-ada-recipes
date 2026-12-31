# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable text geometry and quantization config for Muse Glimmer 1.5 30B."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path

from ignition.preparation.quantization import quantized_layers

from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

PAGE_TOKENS = 128
PREFIX = "model.language_model"
WEIGHTS_FORMATS = ("int4", "nvfp4", "exl3")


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

    def local(self, shard=None) -> tuple[int, int]:
        """Return this rank's query-head and key/value-head counts."""
        shard = TensorParallelShard(0, 1) if shard is None else shard
        if shard.world_size == 1:
            return self.heads, self.kv_heads
        shard.partition(self.heads)
        first, last = shard.replicated_partition(self.kv_heads)
        return self.heads // shard.world_size, last - first


@dataclass(frozen=True)
class ModelConfig:
    """Validated Muse Glimmer 1.5 30B language-model configuration."""

    text: dict
    quantization: dict
    weights_format: str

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
            return cls(text=c, quantization=dict(quant_cfg), weights_format="int4")

        if isinstance(quant_cfg, Mapping) and str(quant_cfg.get("quant_method", "")).strip().lower() == "exl3":
            codebook = quant_cfg.get("codebook")
            if codebook is not None and str(codebook).strip().lower() != "mul1":
                raise ValueError(f"Muse-Glimmer EXL3 requires MUL1 codebook, got {codebook!r}")
            return cls(text=c, quantization=dict(quant_cfg), weights_format="exl3")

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
        return cls(text=c, quantization=quant, weights_format="nvfp4")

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

    def vocabulary_partition(self, shard=None) -> tuple[int, int, int]:
        """Return valid row bounds and the padded width owned by one rank."""
        shard = TensorParallelShard(0, 1) if shard is None else shard
        alignment = 128 if self.weights_format == "exl3" else 64
        first, last = shard.padded_partition(self.vocabulary, alignment=alignment)
        return first, min(last, self.vocabulary), last - first
