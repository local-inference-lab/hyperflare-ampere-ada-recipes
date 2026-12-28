# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 DFlash2 draft weight loader supporting INT4, NVFP4, EXL3, and BF16."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight
from hyperflare_ampere_ada_recipes.components.linear import (
    DenseLinearWeight,
    HummingLinearWeight,
    PreparedDenseLinear,
    PreparedHummingLinear,
)
from .draft_config import DraftConfig
from .weights import (
    _CheckpointReader,
    _load_exl3_linear,
    _load_int4_linear,
    _load_nvfp4_linear,
)

DraftDenseLinear = PreparedDenseLinear | DenseLinearWeight
DraftLinear = PreparedHummingLinear | HummingLinearWeight | EXL3TrellisWeight | DraftDenseLinear


@weight_container(("base_kernel", "kernel_projection"))
@dataclass(frozen=True)
class DraftConvWeights:
    """Dynamic block-local depthwise grouped convolution weights for one sublayer."""

    base_kernel: torch.Tensor
    kernel_projection: DraftDenseLinear


@weight_container(("hidden_projection", "predecessor_codebook", "successor_codebook"))
@dataclass(frozen=True)
class DraftSelectorWeights:
    """Predecessor-conditioned candidate selector weights."""

    hidden_projection: DraftDenseLinear
    predecessor_codebook: torch.Tensor
    successor_codebook: torch.Tensor


@weight_container(
    (
        "input_layernorm",
        "post_attention_layernorm",
        "attention_conv",
        "mlp_conv",
        "q_norm",
        "k_norm",
        "qkv",
        "o_proj",
        "mlp_gate_up",
        "mlp_down",
    )
)
@dataclass(frozen=True)
class DraftLayerWeights:
    """Weights for one DFlash2 non-causal SWA-2048 decoder layer."""

    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    attention_conv: DraftConvWeights
    mlp_conv: DraftConvWeights
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    qkv: DraftLinear | tuple[DraftLinear, DraftLinear, DraftLinear]
    o_proj: DraftLinear
    mlp_gate_up: DraftLinear | tuple[DraftLinear, DraftLinear]
    mlp_down: DraftLinear

    @property
    def k_proj(self) -> DraftLinear | None:
        return self.qkv[1] if isinstance(self.qkv, tuple) else None

    @property
    def v_proj(self) -> DraftLinear | None:
        return self.qkv[2] if isinstance(self.qkv, tuple) else None


@weight_container(("fc", "hidden_norm", "norm", "selector", "layers", "context_kv"))
@dataclass(frozen=True)
class DraftWeights:
    """Complete DFlash2 draft model weights resident on one Ampere/Ada GPU."""

    config: DraftConfig
    fc: DraftLinear
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    selector: DraftSelectorWeights
    layers: tuple[DraftLayerWeights, ...]
    context_kv: DraftLinear | None
    allocated_bytes: int = 0

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        target_config,
        device: torch.device | str,
        *,
        locks: torch.Tensor | None = None,
        progress=None,
    ) -> DraftWeights:
        snap = Path(snapshot).resolve()
        dev = torch.device(device)
        cfg = DraftConfig.load(snap, target_config)
        manifest = inspect_indexed_checkpoint(snap)
        fmt = cfg.weights_format
        h = cfg.hidden
        inter = cfg.intermediate
        q_dim = cfg.heads * cfg.head_dim
        kv_dim = cfg.kv_heads * cfg.head_dim
        aux_dim = len(cfg.target_layer_ids) * h

        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        with _CheckpointReader(manifest) as reader:
            def _bf16(name: str) -> torch.Tensor:
                t = reader.get(name).to(dtype=torch.bfloat16, device=dev)
                out = persistent_copy(t) if dev.type == "cuda" else t.contiguous()
                record_numeric_tensor(out)
                return out

            def _dense(name: str, shape_n: int, shape_k: int) -> DraftDenseLinear:
                raw_w = reader.get(f"{name}.weight").to(dtype=torch.bfloat16, device=dev)
                if tuple(raw_w.shape) != (shape_n, shape_k):
                    raise ValueError(f"{name}.weight: expected {(shape_n, shape_k)}, got {tuple(raw_w.shape)}")
                if dev.type == "cuda":
                    # Pre-transpose and persist once here so all speculative rounds share one GPU copy.
                    prepared = PreparedDenseLinear(DenseLinearWeight(weight=raw_w), persist=True)
                    record_numeric_tensor(prepared.weight_t)
                    return prepared
                out_w = raw_w.contiguous()
                record_numeric_tensor(out_w)
                return DenseLinearWeight(weight=out_w)

            def _linear(prefix: str, shape_n: int, shape_k: int) -> DraftLinear:
                if fmt == "int4":
                    return _load_int4_linear(
                        reader, (prefix,), shape_k=shape_k, expected_ns=(shape_n,), device=dev, locks=locks
                    )
                if fmt == "nvfp4":
                    return _load_nvfp4_linear(
                        reader, prefix, shape_n=shape_n, shape_k=shape_k, device=dev, locks=locks
                    )
                if fmt == "exl3":
                    return _load_exl3_linear(
                        reader,
                        prefix,
                        shape_n=shape_n,
                        shape_k=shape_k,
                        device=dev,
                        default_codebook="mul1",
                    )
                return _dense(prefix, shape_n, shape_k)

            def _conv(prefix: str) -> DraftConvWeights:
                base = _bf16(f"{prefix}.base_kernel")
                proj_rows = 2 * cfg.conv_taps * (h // cfg.conv_group)
                if tuple(base.shape) != (2, cfg.conv_taps, h):
                    raise ValueError(
                        f"{prefix}.base_kernel: expected {(2, cfg.conv_taps, h)}, got {tuple(base.shape)}"
                    )
                return DraftConvWeights(
                    base_kernel=base,
                    kernel_projection=_dense(f"{prefix}.kernel_projection", proj_rows, h),
                )

            def _checked_bf16(name: str, expected: tuple[int, ...]) -> torch.Tensor:
                t = _bf16(name)
                if tuple(t.shape) != expected:
                    raise ValueError(f"{name}: expected {expected}, got {tuple(t.shape)}")
                return t

            vocab = int(target_config.vocabulary)
            fc = _linear("fc", h, aux_dim)
            hidden_norm = _checked_bf16("hidden_norm.weight", (h,))
            norm = _checked_bf16("norm.weight", (h,))
            selector = DraftSelectorWeights(
                hidden_projection=_dense("candidate_selector.hidden_projection", cfg.selector_rank, h),
                predecessor_codebook=_checked_bf16(
                    "candidate_selector.predecessor_codebook", (vocab, cfg.selector_rank)
                ),
                successor_codebook=_checked_bf16(
                    "candidate_selector.successor_codebook", (vocab, cfg.selector_rank)
                ),
            )

            # For INT4 fractional_q4 (no per-matrix global scalar), fuse all 5 context K/V projections into 1 GEMM.
            context_kv: DraftLinear | None = None
            if fmt == "int4":
                kv_prefixes = tuple(
                    key
                    for i in range(cfg.layers)
                    for key in (f"layers.{i}.self_attn.k_proj", f"layers.{i}.self_attn.v_proj")
                )
                context_kv = _load_int4_linear(
                    reader,
                    kv_prefixes,
                    shape_k=h,
                    expected_ns=(kv_dim,) * (cfg.layers * 2),
                    device=dev,
                    locks=locks,
                )

            layers: list[DraftLayerWeights] = []
            for i in range(cfg.layers):
                base = f"layers.{i}"
                if fmt == "int4":
                    qkv: DraftLinear | tuple[DraftLinear, DraftLinear, DraftLinear] = _load_int4_linear(
                        reader,
                        (f"{base}.self_attn.q_proj", f"{base}.self_attn.k_proj", f"{base}.self_attn.v_proj"),
                        shape_k=h,
                        expected_ns=(q_dim, kv_dim, kv_dim),
                        device=dev,
                        locks=locks,
                    )
                    mlp_gate_up: DraftLinear | tuple[DraftLinear, DraftLinear] = _load_int4_linear(
                        reader,
                        (f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"),
                        shape_k=h,
                        expected_ns=(inter, inter),
                        device=dev,
                        locks=locks,
                    )
                else:
                    q_w = _linear(f"{base}.self_attn.q_proj", q_dim, h)
                    k_w = _linear(f"{base}.self_attn.k_proj", kv_dim, h)
                    v_w = _linear(f"{base}.self_attn.v_proj", kv_dim, h)
                    qkv = (q_w, k_w, v_w)
                    mlp_gate_up = (
                        _linear(f"{base}.mlp.gate_proj", inter, h),
                        _linear(f"{base}.mlp.up_proj", inter, h),
                    )
                layers.append(
                    DraftLayerWeights(
                        input_layernorm=_checked_bf16(f"{base}.input_layernorm.weight", (h,)),
                        post_attention_layernorm=_checked_bf16(f"{base}.post_attention_layernorm.weight", (h,)),
                        attention_conv=_conv(f"{base}.attention_conv"),
                        mlp_conv=_conv(f"{base}.mlp_conv"),
                        q_norm=_checked_bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,)),
                        k_norm=_checked_bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,)),
                        qkv=qkv,
                        o_proj=_linear(f"{base}.self_attn.o_proj", h, q_dim),
                        mlp_gate_up=mlp_gate_up,
                        mlp_down=_linear(f"{base}.mlp.down_proj", h, inter),
                    )
                )
                if progress is not None and hasattr(progress, "advance"):
                    progress.advance(1)
        after = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        return cls(
            config=cfg,
            fc=fc,
            hidden_norm=hidden_norm,
            norm=norm,
            selector=selector,
            layers=tuple(layers),
            context_kv=context_kv,
            allocated_bytes=max(0, after - before),
        )


__all__ = [
    "DraftConvWeights",
    "DraftLayerWeights",
    "DraftSelectorWeights",
    "DraftWeights",
]
