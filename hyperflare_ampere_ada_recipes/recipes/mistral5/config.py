# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline Mistral 5 configuration parsing and hybrid layer-pattern decoding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from .exl3 import is_exl3_quantization

PAGE_TOKENS = 64

MixerType = Literal["gdp", "sparse_mqa"]
FFNType = Literal["none", "dense_ffn", "moe"]

_MIXER_SYMBOLS: dict[str, MixerType] = {
    "M": "gdp",
    "*": "sparse_mqa",
}
_FFN_SYMBOLS: dict[str, FFNType] = {
    "-": "dense_ffn",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[MixerType], list[FFNType]]:
    """Split a hybrid layer pattern into blocks of one mixer and at most one FFN.

    Each character represents one sublayer: ``M`` is a Gated DeltaProduct mixer,
    ``*`` is a sparse multi-query attention mixer, ``-`` is a dense FFN, and
    ``E`` is a shortcut latent MoE FFN. Each FFN belongs to the mixer immediately
    preceding it; a mixer followed by another mixer receives ``"none"``.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("hybrid_layer_pattern must be a nonempty string")
    mixers: list[MixerType] = []
    ffns: list[FFNType] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks require a mixer (M or *) followed by at most one FFN (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each character position in ``pattern`` to its zero-based fused block index."""
    parse_hybrid_layer_pattern(pattern)
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _require_pos_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Mistral 5 config requires positive integer {key}, got {value!r}")
    return value


def _require_nonneg_int(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Mistral 5 config requires nonnegative integer {key}, got {value!r}")
    return value


def _require_float(mapping: Mapping[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Mistral 5 config requires numeric {key}, got {value!r}")
    return float(value)


def _require_bool(mapping: Mapping[str, Any], key: str, default: bool | None = None) -> bool:
    if key not in mapping:
        if default is not None:
            return default
        raise ValueError(f"Mistral 5 config requires boolean {key}")
    value = mapping[key]
    if type(value) is not bool:
        raise ValueError(f"Mistral 5 config requires boolean {key}, got {value!r}")
    return value


@dataclass(frozen=True)
class GDPConfig:
    """Gated DeltaProduct linear-attention mixer geometry."""

    n_qk_heads: int
    n_v_heads: int
    qk_head_dim: int
    v_head_dim: int
    conv_kernel_size: int
    output_gate: str
    decay_activation: str
    decay_lower_bound: float | None
    num_householder: int

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GDPConfig:
        decay = raw.get("decay")
        if not isinstance(decay, Mapping):
            raise ValueError("Mistral 5 gdp config requires a decay mapping")
        activation = decay.get("activation")
        if activation != "softplus":
            raise ValueError(f"Unsupported Mistral 5 GDP decay activation: {activation!r}")
        lower_bound = decay.get("lower_bound")
        if lower_bound is not None and (not isinstance(lower_bound, (int, float)) or isinstance(lower_bound, bool)):
            raise ValueError(f"Invalid Mistral 5 GDP decay lower_bound: {lower_bound!r}")
        output_gate = raw.get("output_gate")
        if output_gate != "mamba2":
            raise ValueError(f"Unsupported Mistral 5 GDP output_gate: {output_gate!r}")
        cfg = cls(
            n_qk_heads=_require_pos_int(raw, "n_qk_heads"),
            n_v_heads=_require_pos_int(raw, "n_v_heads"),
            qk_head_dim=_require_pos_int(raw, "qk_head_dim"),
            v_head_dim=_require_pos_int(raw, "v_head_dim"),
            conv_kernel_size=_require_pos_int(raw, "conv_kernel_size"),
            output_gate=output_gate,
            decay_activation=activation,
            decay_lower_bound=None if lower_bound is None else float(lower_bound),
            num_householder=_require_pos_int(raw, "num_householder"),
        )
        if cfg.n_qk_heads != cfg.n_v_heads:
            raise ValueError(f"Mistral 5 GDP expects equal QK and V heads, got {cfg.n_qk_heads} vs {cfg.n_v_heads}")
        return cfg

    @property
    def q_dim(self) -> int:
        return self.n_qk_heads * self.qk_head_dim

    @property
    def k_dim(self) -> int:
        return self.n_qk_heads * self.num_householder * self.qk_head_dim

    @property
    def v_dim(self) -> int:
        return self.n_v_heads * self.num_householder * self.v_head_dim

    @property
    def output_dim(self) -> int:
        return self.n_v_heads * self.v_head_dim

    @property
    def conv_dim(self) -> int:
        return self.q_dim + self.k_dim + self.v_dim

    @property
    def decay_dim(self) -> int:
        return self.n_v_heads

    @property
    def beta_dim(self) -> int:
        return self.n_v_heads * self.num_householder


@dataclass(frozen=True)
class DSAConfig:
    """Dynamic Sparse Attention lightning indexer and KV-cache settings."""

    topk: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    match_nope: bool
    ssmax_scaling: bool
    norm_eps: float
    sharing: tuple[str, ...] | None
    fp8_indexer: bool
    fp8_kv_cache: bool

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DSAConfig:
        raw_sharing = raw.get("sharing")
        sharing: tuple[str, ...] | None
        if raw_sharing is None:
            sharing = None
        elif isinstance(raw_sharing, str):
            sharing = tuple(part.strip() for part in raw_sharing.split(","))
        elif isinstance(raw_sharing, (list, tuple)):
            sharing = tuple(str(part).strip() for part in raw_sharing)
        else:
            raise ValueError(f"Invalid Mistral 5 dsa.sharing value: {raw_sharing!r}")
        if sharing is not None and any(mode not in ("off", "full", "shared") for mode in sharing):
            raise ValueError(f"Unsupported Mistral 5 dsa.sharing mode in {sharing!r}")
        return cls(
            topk=_require_pos_int(raw, "topk"),
            n_heads=_require_pos_int(raw, "n_heads"),
            head_dim=_require_pos_int(raw, "head_dim"),
            rope_head_dim=_require_nonneg_int(raw, "rope_head_dim"),
            match_nope=_require_bool(raw, "match_nope", default=True),
            ssmax_scaling=_require_bool(raw, "ssmax_scaling", default=False),
            norm_eps=_require_float(raw, "norm_eps"),
            sharing=sharing,
            fp8_indexer=_require_bool(raw, "fp8_indexer", default=True),
            fp8_kv_cache=_require_bool(raw, "fp8_kv_cache", default=True),
        )

    @property
    def weights_scale(self) -> float:
        return (self.head_dim**-0.5) * (self.n_heads**-0.5)


@dataclass(frozen=True)
class MoEConfig:
    """Shortcut latent Mixture-of-Experts geometry and routing parameters."""

    num_experts: int
    num_experts_per_tok: int
    num_expert_groups: int
    num_expert_groups_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: int
    expert_latent_dim: int
    expert_latent_rms_norm: bool
    shortcut_moe_pos1: bool
    experts_fake_quant: str | None
    renorm_strategy: str
    use_load_balancing_bias: bool
    router_bias_space: str
    route_every_n: int
    first_k_dense_replace: int

    def __post_init__(self) -> None:
        if not self.shortcut_moe_pos1:
            raise ValueError("Mistral 5 MoE requires moe_shortcut_pos1=True")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MoEConfig:
        renorm = raw.get("renorm_strategy")
        if renorm != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported Mistral 5 MoE renorm_strategy: {renorm!r}")
        bias_space = raw.get("router_bias_space", "score")
        if bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported Mistral 5 MoE router_bias_space: {bias_space!r}")
        cfg = cls(
            num_experts=_require_pos_int(raw, "num_experts"),
            num_experts_per_tok=_require_pos_int(raw, "num_experts_per_tok"),
            num_expert_groups=_require_pos_int(raw, "num_expert_groups"),
            num_expert_groups_per_tok=_require_pos_int(raw, "num_expert_groups_per_tok"),
            routed_scale=_require_float(raw, "routed_scale"),
            expert_hidden_dim=_require_pos_int(raw, "expert_hidden_dim"),
            num_shared_experts=_require_nonneg_int(raw, "num_shared_experts"),
            expert_latent_dim=_require_pos_int(raw, "expert_latent_dim"),
            expert_latent_rms_norm=_require_bool(raw, "expert_latent_rms_norm", default=True),
            shortcut_moe_pos1=_require_bool(raw, "shortcut_moe_pos1", default=True),
            experts_fake_quant=raw.get("experts_fake_quant"),
            renorm_strategy=renorm,
            use_load_balancing_bias=_require_bool(raw, "use_load_balancing_bias", default=True),
            router_bias_space=bias_space,
            route_every_n=_require_pos_int(raw, "route_every_n"),
            first_k_dense_replace=_require_nonneg_int(raw, "first_k_dense_replace"),
        )
        if cfg.num_experts_per_tok > cfg.num_experts:
            raise ValueError("Mistral 5 MoE num_experts_per_tok must not exceed num_experts")
        return cfg

    @property
    def shared_intermediate_dim(self) -> int:
        return self.expert_hidden_dim * self.num_shared_experts


@dataclass(frozen=True)
class WideResidualConfig:
    """Multi-stream static-logit wide residual configuration."""

    num_residuals: int
    wide_embedding: bool
    write_init_scale: float
    retention_init: float
    max_forget: float

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WideResidualConfig:
        wr = raw.get("wide_residual") if "wide_residual" in raw else raw
        if not isinstance(wr, Mapping):
            raise ValueError("Mistral 5 residual config requires a wide_residual mapping")
        retention = wr.get("retention")
        if not isinstance(retention, Mapping):
            raise ValueError("Mistral 5 wide_residual config requires a retention mapping")
        cfg = cls(
            num_residuals=_require_pos_int(wr, "num_residuals"),
            wide_embedding=_require_bool(wr, "wide_embedding", default=False),
            write_init_scale=_require_float(wr, "write_init_scale"),
            retention_init=_require_float(retention, "init"),
            max_forget=_require_float(retention, "max_forget"),
        )
        if cfg.wide_embedding:
            raise ValueError("Mistral 5 wide_embedding=True is not supported")
        return cfg


@dataclass(frozen=True)
class MTPConfig:
    """Multi-token prediction speculative drafter configuration."""

    n_layers: int
    depth: int
    target_activation_layers: str
    norm_strategy: str
    is_moe: bool
    nope: str | None
    shortcut_moe: bool
    dsa: DSAConfig | None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MTPConfig:
        norm_strategy = str(raw.get("norm_strategy", "megatron"))
        if norm_strategy not in ("megatron", "eagle"):
            raise ValueError(f"Unsupported Mistral 5 MTP norm_strategy: {norm_strategy!r}")
        raw_dsa = raw.get("dsa")
        return cls(
            n_layers=_require_pos_int(raw, "n_layers"),
            depth=_require_pos_int(raw, "depth"),
            target_activation_layers=str(raw.get("target_activation_layers", "-1")),
            norm_strategy=norm_strategy,
            is_moe=_require_bool(raw, "is_moe", default=True),
            nope=raw.get("nope"),
            shortcut_moe=_require_bool(raw, "shortcut_moe", default=False),
            dsa=None if raw_dsa is None else DSAConfig.from_dict(raw_dsa),
        )


@dataclass(frozen=True)
class FusedBlockSpec:
    """One fused decoder block pairing a mixer with an optional FFN or shortcut MoE.

    In Mistral's consolidated Megatron-numbered safetensors layout:
    - Mixer tensors reside under ``layers.<mixer_sublayer_idx>.*``.
    - Dense FFN tensors (``ffn_type == "dense_ffn"``) reside under
      ``layers.<ffn_sublayer_idx>.*`` (``mixer_sublayer_idx + 1``).
    - Shortcut MoE tensors (``ffn_type == "moe"``) reside under the paired
      mixer's layer index ``layers.<mixer_sublayer_idx>.*``; sublayer
      ``ffn_sublayer_idx`` holds no checkpoint tensors.
    """

    block_idx: int
    mixer_sublayer_idx: int
    ffn_sublayer_idx: int | None
    ffn_weight_layer_idx: int | None
    mixer_type: MixerType
    ffn_type: FFNType
    use_sparse: bool
    has_indexer: bool
    has_shortcut_moe: bool

    @property
    def is_gdp(self) -> bool:
        return self.mixer_type == "gdp"

    @property
    def is_sparse_mqa(self) -> bool:
        return self.mixer_type == "sparse_mqa"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def is_dense_ffn(self) -> bool:
        return self.ffn_type == "dense_ffn"

    @property
    def mixer_prefix(self) -> str:
        return f"layers.{self.mixer_sublayer_idx}"

    @property
    def ffn_prefix(self) -> str | None:
        return None if self.ffn_weight_layer_idx is None else f"layers.{self.ffn_weight_layer_idx}"


def _build_fused_blocks(
    pattern: str,
    dsa: DSAConfig,
    moe: MoEConfig,
) -> tuple[FusedBlockSpec, ...]:
    """Decode ``hybrid_layer_pattern`` and ``dsa.sharing`` into fused block specs."""
    if dsa.sharing is not None and len(dsa.sharing) != len(pattern):
        raise ValueError(
            f"dsa.sharing length {len(dsa.sharing)} differs from hybrid_layer_pattern length {len(pattern)}"
        )
    parse_hybrid_layer_pattern(pattern)

    specs: list[FusedBlockSpec] = []
    pos = 0
    block_idx = 0
    while pos < len(pattern):
        mixer_symbol = pattern[pos]
        if mixer_symbol not in _MIXER_SYMBOLS:
            raise ValueError(f"Expected mixer symbol at sublayer {pos}, got {mixer_symbol!r}")
        mixer_type = _MIXER_SYMBOLS[mixer_symbol]
        mixer_sublayer_idx = pos
        pos += 1

        ffn_type: FFNType = "none"
        ffn_sublayer_idx: int | None = None
        ffn_weight_layer_idx: int | None = None
        if pos < len(pattern) and pattern[pos] in _FFN_SYMBOLS:
            ffn_type = _FFN_SYMBOLS[pattern[pos]]
            ffn_sublayer_idx = pos
            ffn_weight_layer_idx = mixer_sublayer_idx if ffn_type == "moe" else ffn_sublayer_idx
            pos += 1

        if mixer_type == "sparse_mqa":
            if dsa.sharing is not None:
                mode = dsa.sharing[mixer_sublayer_idx]
                use_sparse = mode in ("full", "shared")
                has_indexer = mode == "full"
            else:
                use_sparse = True
                has_indexer = True
        else:
            if dsa.sharing is not None and dsa.sharing[mixer_sublayer_idx] != "off":
                raise ValueError(
                    f"GDP sublayer {mixer_sublayer_idx} cannot declare dsa.sharing={dsa.sharing[mixer_sublayer_idx]!r}"
                )
            use_sparse = False
            has_indexer = False

        specs.append(
            FusedBlockSpec(
                block_idx=block_idx,
                mixer_sublayer_idx=mixer_sublayer_idx,
                ffn_sublayer_idx=ffn_sublayer_idx,
                ffn_weight_layer_idx=ffn_weight_layer_idx,
                mixer_type=mixer_type,
                ffn_type=ffn_type,
                use_sparse=use_sparse,
                has_indexer=has_indexer,
                has_shortcut_moe=(ffn_type == "moe" and moe.shortcut_moe_pos1),
            )
        )
        block_idx += 1
    return tuple(specs)


@dataclass(frozen=True)
class Mistral5Config:
    """Typed language-model configuration parsed from Mistral 5 ``config.json`` or ``params.json``."""

    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    rope_theta: float
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    nope: str | None
    hybrid_layer_pattern: str
    layer_naming_convention: str
    ffn_type: str
    squared_relu_tanh_clamp_scale: float
    unemb_logits_in_fp32: bool
    gdp: GDPConfig
    dsa: DSAConfig
    moe: MoEConfig
    wide_residual: WideResidualConfig
    mtp: MTPConfig | None
    blocks: tuple[FusedBlockSpec, ...]
    is_hf_exl3: bool = False

    @classmethod
    def load(cls, snapshot: str | Path) -> Mistral5Config:
        path = Path(snapshot)
        if path.is_dir():
            params_path = path / "params.json"
            if params_path.is_file():
                return cls.from_dict(json.loads(params_path.read_text(encoding="utf-8")))
            config_path = path / "config.json"
            if config_path.is_file():
                return cls.from_hf_dict(json.loads(config_path.read_text(encoding="utf-8")))
            raise FileNotFoundError(f"{path}: missing params.json or config.json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "text_config" in raw and raw.get("model_type") == "nemochonk":
            return cls.from_hf_dict(raw)
        return cls.from_dict(raw)

    @classmethod
    def from_hf_dict(cls, raw: Mapping[str, Any]) -> Mistral5Config:
        """Parse Hugging Face NemoChonk ``config.json`` (including EXL3 checkpoints)."""
        text = raw.get("text_config", raw)
        if not isinstance(text, Mapping):
            raise ValueError("HF NemoChonk config requires text_config mapping")
        pattern = text.get("hybrid_layer_pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("HF NemoChonk config requires a nonempty hybrid_layer_pattern")
        mixers, _ = parse_hybrid_layer_pattern(pattern)
        if "num_hidden_layers" in text:
            declared_layers = _require_pos_int(text, "num_hidden_layers")
            if declared_layers not in (len(mixers), len(pattern)):
                raise ValueError(
                    f"hybrid_layer_pattern has {len(mixers)} blocks ({len(pattern)} sublayers), "
                    f"which disagrees with num_hidden_layers={declared_layers}"
                )
        is_exl3 = is_exl3_quantization(raw.get("quantization_config"))

        ffn_type = str(text.get("ffn_type", "squared_relu"))
        if ffn_type != "squared_relu":
            raise ValueError(f"Unsupported Mistral 5 ffn_type: {ffn_type!r}")
        tied_embeddings = _require_bool(text, "tie_word_embeddings", default=False)
        if tied_embeddings:
            raise ValueError("Mistral 5 tied_embeddings=True is not supported")
        router_bias_space = str(text.get("moe_router_bias_space", "score"))
        if router_bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported Mistral 5 MoE router_bias_space: {router_bias_space!r}")
        renorm_strategy = text.get("moe_renorm_strategy", "NORMALIZED_SIGMOID")
        if renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported Mistral 5 MoE renorm_strategy: {renorm_strategy!r}")
        output_gate = text.get("gdp_output_gate", "mamba2")
        if output_gate != "mamba2":
            raise ValueError(f"Unsupported Mistral 5 GDP output_gate: {output_gate!r}")
        decay_activation = text.get("gdp_decay_activation", "softplus")
        if decay_activation != "softplus":
            raise ValueError(f"Unsupported Mistral 5 GDP decay activation: {decay_activation!r}")
        decay_lower_bound = (
            None
            if text.get("gdp_decay_lower_bound") is None
            else _require_float(text, "gdp_decay_lower_bound")
        )
        dsa_sharing = text.get("dsa_sharing")
        if dsa_sharing is not None:
            raise ValueError(f"Unsupported Mistral 5 HF dsa_sharing: {dsa_sharing!r}")
        wide_embedding = _require_bool(text, "wide_residual_wide_embedding", default=False)
        if wide_embedding:
            raise ValueError("Mistral 5 wide_embedding=True is not supported")
        rope_theta = (
            1_000_000.0
            if text.get("rope_theta") is None
            else _require_float(text, "rope_theta")
        )

        gdp = GDPConfig(
            n_qk_heads=_require_pos_int(text, "gdp_n_qk_heads"),
            n_v_heads=_require_pos_int(text, "gdp_n_v_heads"),
            qk_head_dim=_require_pos_int(text, "gdp_qk_head_dim"),
            v_head_dim=_require_pos_int(text, "gdp_v_head_dim"),
            conv_kernel_size=_require_pos_int(text, "gdp_conv_kernel_size"),
            output_gate=output_gate,
            decay_activation=decay_activation,
            decay_lower_bound=decay_lower_bound,
            num_householder=_require_pos_int(text, "gdp_num_householder"),
        )
        if gdp.n_qk_heads != gdp.n_v_heads:
            raise ValueError(
                f"Mistral 5 GDP expects equal QK and V heads, got {gdp.n_qk_heads} vs {gdp.n_v_heads}"
            )
        dsa = DSAConfig(
            topk=_require_pos_int(text, "dsa_topk"),
            n_heads=_require_pos_int(text, "dsa_n_heads"),
            head_dim=_require_pos_int(text, "dsa_head_dim"),
            rope_head_dim=0,
            match_nope=True,
            ssmax_scaling=False,
            norm_eps=_require_float(text, "dsa_norm_eps"),
            sharing=None,
            fp8_indexer=True,
            # Block-128 FP8 E4M3FN KV cache executes natively on SM89 and via software E4M3FN->BF16 on SM80/SM86.
            fp8_kv_cache=True,
        )
        moe = MoEConfig(
            num_experts=_require_pos_int(text, "moe_num_experts"),
            num_experts_per_tok=_require_pos_int(text, "moe_num_experts_per_tok"),
            num_expert_groups=1,
            num_expert_groups_per_tok=1,
            routed_scale=_require_float(text, "moe_routed_scale"),
            expert_hidden_dim=_require_pos_int(text, "moe_expert_hidden_dim"),
            num_shared_experts=_require_nonneg_int(text, "moe_num_shared_experts"),
            expert_latent_dim=_require_pos_int(text, "moe_expert_latent_dim"),
            expert_latent_rms_norm=_require_bool(text, "moe_expert_latent_rms_norm", default=True),
            shortcut_moe_pos1=_require_bool(text, "moe_shortcut_pos1", default=True),
            experts_fake_quant=None,
            renorm_strategy=renorm_strategy,
            use_load_balancing_bias=_require_bool(text, "moe_use_load_balancing_bias", default=True),
            router_bias_space=router_bias_space,
            route_every_n=1,
            first_k_dense_replace=0,
        )
        if moe.num_experts_per_tok > moe.num_experts:
            raise ValueError(
                f"Mistral 5 MoE num_experts_per_tok ({moe.num_experts_per_tok}) exceeds "
                f"num_experts ({moe.num_experts})"
            )
        wide_residual = WideResidualConfig(
            num_residuals=_require_pos_int(text, "wide_residual_num_streams"),
            wide_embedding=wide_embedding,
            write_init_scale=1.0,
            retention_init=1.0,
            max_forget=_require_float(text, "wide_residual_max_forget"),
        )
        mtp: MTPConfig | None = None
        raw_mtp_layers = text.get("mtp_num_hidden_layers")
        if raw_mtp_layers is not None:
            mtp_n_layers = _require_nonneg_int(text, "mtp_num_hidden_layers")
        else:
            mtp_n_layers = 0
        if mtp_n_layers > 0:
            mtp_norm_strategy = str(text.get("mtp_norm_strategy", "megatron"))
            if mtp_norm_strategy not in ("megatron", "eagle"):
                raise ValueError(f"Unsupported Mistral 5 MTP norm_strategy: {mtp_norm_strategy!r}")
            mtp_is_moe = _require_bool(text, "mtp_is_moe", default=True)
            if is_exl3 and not mtp_is_moe:
                raise ValueError("Mistral 5 EXL3 MTP requires mtp_is_moe=True")
            mtp_dsa = DSAConfig(
                topk=dsa.topk if text.get("mtp_dsa_topk") is None else _require_pos_int(text, "mtp_dsa_topk"),
                n_heads=dsa.n_heads
                if text.get("mtp_dsa_n_heads") is None
                else _require_pos_int(text, "mtp_dsa_n_heads"),
                head_dim=dsa.head_dim
                if text.get("mtp_dsa_head_dim") is None
                else _require_pos_int(text, "mtp_dsa_head_dim"),
                rope_head_dim=0,
                match_nope=True,
                ssmax_scaling=False,
                norm_eps=dsa.norm_eps
                if text.get("mtp_dsa_norm_eps") is None
                else _require_float(text, "mtp_dsa_norm_eps"),
                sharing=None,
                fp8_indexer=True,
                fp8_kv_cache=False,
            )
            mtp = MTPConfig(
                n_layers=mtp_n_layers,
                depth=_require_pos_int(text, "mtp_depth"),
                target_activation_layers="-1",
                norm_strategy=mtp_norm_strategy,
                is_moe=mtp_is_moe,
                nope="nope",
                shortcut_moe=_require_bool(text, "mtp_shortcut_moe", default=True),
                dsa=mtp_dsa,
            )
        blocks = _build_fused_blocks(pattern, dsa, moe)
        cfg = cls(
            dim=_require_pos_int(text, "hidden_size"),
            n_layers=len(pattern),
            head_dim=_require_pos_int(text, "head_dim"),
            hidden_dim=_require_pos_int(text, "intermediate_size"),
            n_heads=_require_pos_int(text, "num_attention_heads"),
            n_kv_heads=_require_pos_int(text, "num_key_value_heads"),
            rope_theta=rope_theta,
            norm_eps=_require_float(text, "rms_norm_eps"),
            vocab_size=_require_pos_int(text, "vocab_size"),
            tied_embeddings=tied_embeddings,
            max_position_embeddings=_require_pos_int(text, "max_position_embeddings"),
            nope="nope",
            hybrid_layer_pattern=pattern,
            layer_naming_convention="hf_nemochonk",
            ffn_type=ffn_type,
            squared_relu_tanh_clamp_scale=_require_float(text, "squared_relu_tanh_clamp_scale"),
            unemb_logits_in_fp32=_require_bool(text, "unemb_logits_in_fp32", default=True),
            gdp=gdp,
            dsa=dsa,
            moe=moe,
            wide_residual=wide_residual,
            mtp=mtp,
            blocks=blocks,
            is_hf_exl3=is_exl3,
        )
        if cfg.n_kv_heads != 1:
            raise ValueError(f"Mistral 5 sparse MQA requires n_kv_heads=1, got {cfg.n_kv_heads}")
        return cfg

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Mistral5Config:
        """Parse consolidated Mistral 5 ``params.json`` metadata."""
        pattern = raw.get("hybrid_layer_pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("Mistral 5 params.json requires a nonempty hybrid_layer_pattern")
        n_layers = _require_pos_int(raw, "n_layers")
        if len(pattern) != n_layers:
            raise ValueError(
                f"hybrid_layer_pattern length {len(pattern)} disagrees with n_layers={n_layers}"
            )
        ffn_type = str(raw.get("ffn_type", ""))
        if ffn_type != "squared_relu":
            raise ValueError(f"Unsupported Mistral 5 ffn_type: {ffn_type!r}")
        naming = str(raw.get("layer_naming_convention", "megatron"))
        if naming != "megatron":
            raise ValueError(f"Unsupported Mistral 5 layer_naming_convention: {naming!r}")
        if raw.get("nope") != "nope":
            raise ValueError(f"Mistral 5 requires NoPE attention ('nope'), got {raw.get('nope')!r}")
        if raw.get("tied_embeddings", False) is not False:
            raise ValueError("Mistral 5 tied_embeddings=True is not supported")

        gdp = GDPConfig.from_dict(raw["gdp"])
        dsa = DSAConfig.from_dict(raw["dsa"])
        moe = MoEConfig.from_dict(raw["moe"])
        wide_residual = WideResidualConfig.from_dict(raw["residual"])
        mtp_raw = raw.get("mtp")
        mtp = None if mtp_raw is None else MTPConfig.from_dict(mtp_raw)
        blocks = _build_fused_blocks(pattern, dsa, moe)

        cfg = cls(
            dim=_require_pos_int(raw, "dim"),
            n_layers=n_layers,
            head_dim=_require_pos_int(raw, "head_dim"),
            hidden_dim=_require_pos_int(raw, "hidden_dim"),
            n_heads=_require_pos_int(raw, "n_heads"),
            n_kv_heads=_require_pos_int(raw, "n_kv_heads"),
            rope_theta=_require_float(raw, "rope_theta"),
            norm_eps=_require_float(raw, "norm_eps"),
            vocab_size=_require_pos_int(raw, "vocab_size"),
            tied_embeddings=_require_bool(raw, "tied_embeddings", default=False),
            max_position_embeddings=_require_pos_int(raw, "max_position_embeddings"),
            nope=raw.get("nope"),
            hybrid_layer_pattern=pattern,
            layer_naming_convention=naming,
            ffn_type=ffn_type,
            squared_relu_tanh_clamp_scale=_require_float(raw, "squared_relu_tanh_clamp_scale"),
            unemb_logits_in_fp32=_require_bool(raw, "unemb_logits_in_fp32", default=True),
            gdp=gdp,
            dsa=dsa,
            moe=moe,
            wide_residual=wide_residual,
            mtp=mtp,
            blocks=blocks,
        )
        if cfg.n_kv_heads != 1:
            raise ValueError(f"Mistral 5 sparse MQA requires n_kv_heads=1, got {cfg.n_kv_heads}")
        return cfg

    @property
    def hidden_size(self) -> int:
        return self.dim

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def num_gdp_blocks(self) -> int:
        return sum(block.is_gdp for block in self.blocks)

    @property
    def num_sparse_mqa_blocks(self) -> int:
        return sum(block.is_sparse_mqa for block in self.blocks)

    @property
    def num_moe_blocks(self) -> int:
        return sum(block.is_moe for block in self.blocks)

    @property
    def num_dense_ffn_blocks(self) -> int:
        return sum(block.is_dense_ffn for block in self.blocks)

    def sublayer_to_block(self) -> list[int]:
        """Map each pattern sublayer index ``0..n_layers-1`` to its fused block index."""
        return blocks_of_sublayers(self.hybrid_layer_pattern)


__all__ = [
    "DSAConfig",
    "FFNType",
    "FusedBlockSpec",
    "GDPConfig",
    "Mistral5Config",
    "MixerType",
    "MoEConfig",
    "MTPConfig",
    "PAGE_TOKENS",
    "WideResidualConfig",
    "blocks_of_sublayers",
    "parse_hybrid_layer_pattern",
]
