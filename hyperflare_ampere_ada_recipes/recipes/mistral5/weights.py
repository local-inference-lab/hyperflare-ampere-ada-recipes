# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP=1 EXL3 MUL1 and BF16 streaming safetensors weight loader for Mistral 5 on Ampere and Ada."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol

from safetensors import safe_open
import torch

from ignition.preparation import provenance
from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    _parse_json,
    _read_header,
    parse_safetensors_index,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_empty,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3_DENSE_BITS,
    EXL3EmbeddingWeight,
    EXL3MixedRateRoutedExpertsWeight,
    EXL3RoutedExpertsWeight,
    EXL3TrellisWeight,
    exl3_bits_from_trellis,
    validate_mul1_sentinel,
)

from .config import DSAConfig, FusedBlockSpec, Mistral5Config
from .mlp import GroupedLinearWeights, UngatedMLPWeights

_BF16_EMBED_KEY = "model.language_model.embed_tokens.weight"
_EXL3_EMBED_TRELLIS_KEY = "model.language_model.embed_tokens.trellis"
_EXL3_EMBED_SIGNS_KEY = "model.language_model.embed_tokens.signs"


def transient_storage_context(core_storage):
    """Return a ``CoreStorage.transient()`` context when ``core_storage`` is active."""
    return nullcontext() if core_storage is None else core_storage.transient()


@dataclass(frozen=True)
class Mistral5Checkpoint(IndexedCheckpoint):
    """Indexed Hugging Face EXL3 safetensors checkpoint paired with parsed ``Mistral5Config``."""

    config: Mistral5Config
    index_filename: str | None = "model.safetensors.index.json"

    @property
    def index_path(self) -> Path | None:
        if self.index_filename is not None:
            candidate = self.snapshot / self.index_filename
            if candidate.is_file():
                return candidate
        return super().index_path


def inspect_mistral5_checkpoint(snapshot: str | Path) -> Mistral5Checkpoint:
    """Inspect a Hugging Face NemoChonk EXL3 safetensors snapshot without initializing CUDA."""
    snapshot_path = Path(snapshot).expanduser().absolute()
    config = Mistral5Config.load(snapshot_path)

    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        index_path = snapshot_path / index_name
        if index_path.is_file():
            index = _parse_json(index_path.read_bytes(), index_name)
            declared, shard_names = parse_safetensors_index(
                index,
                index_name,
                require_shards=True,
                require_positive_total_size=False,
                require_tensor_names=True,
                shard_label="indexed shard",
            )
            weight_map = index["weight_map"]
            tensors = {}
            shards = []
            for shard in shard_names:
                record, entries = _read_header(snapshot_path / shard, shard)
                for name in entries:
                    if name in tensors:
                        raise CheckpointError(f"duplicate tensor across shards: {name}")
                    if weight_map.get(name) != shard:
                        raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
                tensors.update(entries)
                shards.append(record)
            missing = weight_map.keys() - tensors.keys()
            if missing:
                raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
            total = sum(tensor.nbytes for tensor in tensors.values())
            if declared is not None and declared < total:
                raise CheckpointError(
                    f"{index_name}: total_size {declared} is smaller than payload bytes {total}"
                )
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=tuple(shards),
                config=config,
                index_filename=index_name,
            )

    for single_name in ("model.safetensors", "consolidated.safetensors"):
        single_path = snapshot_path / single_name
        if single_path.is_file():
            shard, tensors = _read_header(single_path, single_name)
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=(shard,),
                config=config,
                index_filename=None,
            )

    raise CheckpointError(f"{snapshot_path}: missing model safetensors index or single shard")


def validate_checkpoint_inventory(
    manifest: Mistral5Checkpoint,
    *,
    include_mtp: bool = True,
) -> dict[str, int]:
    """Verify required language-model and optional MTP EXL3 tensors are present in ``manifest``."""
    if not manifest.config.is_hf_exl3:
        raise CheckpointError(
            "Ampere/Ada Mistral 5 loader requires a Hugging Face EXL3 MUL1 checkpoint "
            "(quantization_config.quant_method == 'exl3')"
        )
    has_exl3_embed = (
        _EXL3_EMBED_TRELLIS_KEY in manifest.tensors and _EXL3_EMBED_SIGNS_KEY in manifest.tensors
    )
    has_bf16_embed = _BF16_EMBED_KEY in manifest.tensors
    if not (has_exl3_embed or has_bf16_embed):
        raise CheckpointError(
            "Mistral 5 EXL3 checkpoint must provide either "
            f"({_EXL3_EMBED_TRELLIS_KEY}, {_EXL3_EMBED_SIGNS_KEY}) or {_BF16_EMBED_KEY}"
        )
    required = (
        "model.language_model.wide_residual_readout.read_logit",
        "model.language_model.norm.weight",
        "lm_head.trellis",
        "lm_head.suh",
        "lm_head.svh",
        "lm_head.mul1",
    )
    missing = [name for name in required if name not in manifest.tensors]
    if missing:
        raise CheckpointError(f"Mistral 5 EXL3 checkpoint missing required tensors: {missing}")
    if include_mtp and "mtp.fc.trellis" not in manifest.tensors:
        raise CheckpointError("Mistral 5 EXL3 checkpoint missing mtp.fc.trellis for MTP")
    backbone_n = sum(1 for k in manifest.tensors if k.startswith(("model.language_model.", "lm_head.")))
    mtp_n = sum(1 for k in manifest.tensors if k.startswith("mtp.")) if include_mtp else 0
    return {"total": backbone_n + mtp_n, "backbone": backbone_n, "mtp": mtp_n}


@weight_container(("read_logit", "write_logit", "retention_logit"))
@dataclass(frozen=True)
class WideResidualWeights:
    """FP32 static logits for one wide-residual branch connection."""

    read_logit: torch.Tensor
    write_logit: torch.Tensor
    retention_logit: torch.Tensor


@weight_container(("wqkv_gate", "w_decay_beta", "wo", "conv1d", "A_log", "dt_bias", "o_norm"))
@dataclass(frozen=True)
class GDPWeights:
    """TP=1 weights for one Gated DeltaProduct linear-attention mixer."""

    wqkv_gate: GroupedLinearWeights | EXL3TrellisWeight | torch.Tensor
    w_decay_beta: torch.Tensor
    wo: EXL3TrellisWeight | torch.Tensor
    conv1d: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    o_norm: torch.Tensor
    q_dim: int
    k_dim: int
    v_dim: int
    output_dim: int
    local_heads: int


@weight_container(
    ("q_input_norm_weight", "q_input_norm_bias", "wq_b", "wk_weights_proj", "k_norm_weight", "k_norm_bias")
)
@dataclass(frozen=True)
class DSAIndexerWeights:
    """Weights for one DSA lightning indexer."""

    q_input_norm_weight: torch.Tensor
    q_input_norm_bias: torch.Tensor
    wq_b: torch.Tensor
    wk_weights_proj: torch.Tensor
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    head_dim: int
    n_heads: int


@weight_container(("qkv_proj", "wo", "indexer"))
@dataclass(frozen=True)
class SparseMQAWeights:
    """TP=1 weights for one Sparse MQA attention mixer with optional DSA indexer."""

    qkv_proj: GroupedLinearWeights | EXL3TrellisWeight | torch.Tensor
    wo: EXL3TrellisWeight | torch.Tensor
    indexer: DSAIndexerWeights | None
    q_size: int
    kv_size: int
    local_q_heads: int


@weight_container(
    (
        "shortcut_read_logit",
        "shortcut_norm",
        "gate",
        "router_biases",
        "routed_expert_down_proj",
        "routed_expert_norm",
        "routed_expert_up_proj",
        "experts",
        "shared_experts",
    )
)
@dataclass(frozen=True)
class LatentMoEWeights:
    """TP=1 weights for one shortcut latent MoE block."""

    shortcut_read_logit: torch.Tensor | None
    shortcut_norm: torch.Tensor | None
    gate: torch.Tensor
    router_biases: torch.Tensor | None
    routed_expert_down_proj: EXL3TrellisWeight | torch.Tensor
    routed_expert_norm: torch.Tensor
    routed_expert_up_proj: EXL3TrellisWeight | torch.Tensor
    experts: EXL3RoutedExpertsWeight | EXL3MixedRateRoutedExpertsWeight
    shared_experts: UngatedMLPWeights


@weight_container(("attention_norm", "attention_connection", "mixer", "ffn_norm", "ffn_connection", "ffn"))
@dataclass(frozen=True)
class BlockWeights:
    """Complete TP=1 weights for one fused Mistral 5 decoder block."""

    spec: FusedBlockSpec
    attention_norm: torch.Tensor
    attention_connection: WideResidualWeights
    mixer: GDPWeights | SparseMQAWeights
    ffn_norm: torch.Tensor | None
    ffn_connection: WideResidualWeights | None
    ffn: UngatedMLPWeights | LatentMoEWeights | None


@weight_container(
    ("norm_e", "norm_h", "linear", "norm", "attention_norm", "attention", "ffn_norm", "ffn")
)
@dataclass(frozen=True)
class MTPWeights:
    """Complete TP=1 weights for the 1-layer Mistral 5 EXL3 MTP speculative drafter."""

    norm_e: torch.Tensor | None
    norm_h: torch.Tensor | None
    linear: EXL3TrellisWeight | torch.Tensor
    norm: torch.Tensor
    attention_norm: torch.Tensor
    attention: SparseMQAWeights
    ffn_norm: torch.Tensor
    ffn: LatentMoEWeights | UngatedMLPWeights


class HostWeightRegion(Protocol):
    """Mapped host-memory allocation exposing paired CPU and CUDA views."""

    host_view: torch.Tensor
    device_view: torch.Tensor
    nbytes: int


HostWeightAllocator = Callable[[str, tuple[int, ...], torch.dtype], HostWeightRegion]


@dataclass(frozen=True)
class Mistral5Weights:
    """Complete TP=1 language-model and optional MTP weights loaded onto one CUDA device."""

    config: Mistral5Config
    embedding: EXL3EmbeddingWeight | torch.Tensor
    readout_logit: torch.Tensor
    norm: torch.Tensor
    lm_head: EXL3TrellisWeight
    blocks: tuple[BlockWeights, ...]
    mtp: MTPWeights | None
    allocated_bytes: int
    mapped_host_bytes: int = 0

    @classmethod
    def load(
        cls,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        include_mtp: bool = True,
        host_allocator: HostWeightAllocator | None = None,
        core_storage=None,
        progress=None,
    ) -> Mistral5Weights:
        """Stream all TP=1 language-model and optional MTP EXL3 weights onto ``device``."""
        if not manifest.config.is_hf_exl3:
            raise ValueError(
                "Ampere/Ada Mistral5Weights.load requires a Hugging Face EXL3 MUL1 checkpoint"
            )
        load_mtp = bool(include_mtp and manifest.config.mtp is not None)
        before = allocated_tensor_bytes(device)
        with Mistral5WeightLoader(
            manifest,
            device,
            include_mtp=load_mtp,
            host_allocator=host_allocator,
            progress=progress,
        ) as loader:
            with transient_storage_context(core_storage):
                embedding = loader.load_embeddings()
                readout_logit, norm = loader.load_readout()
                lm_head = loader.load_lm_head()
            # Group 4 MoE blocks per transient scope to bound staging scratch without per-block pool churn.
            block_groups: list[list[FusedBlockSpec]] = []
            current_group: list[FusedBlockSpec] = []
            moe_in_group = 0
            for block in manifest.config.blocks:
                current_group.append(block)
                if block.is_moe:
                    moe_in_group += 1
                    if moe_in_group >= 4:
                        block_groups.append(current_group)
                        current_group = []
                        moe_in_group = 0
            if current_group:
                block_groups.append(current_group)

            loaded_blocks: list[BlockWeights] = []
            for block_group in block_groups:
                with transient_storage_context(core_storage):
                    for block in block_group:
                        loaded_blocks.append(loader.load_block(block.block_idx))
            blocks = tuple(loaded_blocks)

            mtp: MTPWeights | None = None
            if load_mtp:
                with transient_storage_context(core_storage):
                    mtp = loader.load_mtp(0)

            mapped_host_bytes = loader.mapped_host_bytes

        return cls(
            config=manifest.config,
            embedding=embedding,
            readout_logit=readout_logit,
            norm=norm,
            lm_head=lm_head,
            blocks=blocks,
            mtp=mtp,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            mapped_host_bytes=mapped_host_bytes,
        )


class Mistral5WeightLoader:
    """Streaming TP=1 safetensors loader for Hugging Face Mistral 5 EXL3 MUL1 checkpoints.

    Supports both 4-bit EXL3 GPU embeddings (``embed_tokens.trellis`` / ``signs``)
    and lossless BF16 embeddings (``embed_tokens.weight`` placed in pinned
    ``mapped_host`` memory when ``host_allocator`` is supplied), as well as both
    uniform per-layer routed experts and per-expert mixed-rate (MCKP) routed
    experts grouped by ``(w1_bits, w2_bits)`` bucket.
    """

    def __init__(
        self,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        include_mtp: bool = True,
        host_allocator: HostWeightAllocator | None = None,
        progress=None,
    ) -> None:
        if not manifest.config.is_hf_exl3:
            raise ValueError("Mistral5WeightLoader requires a Hugging Face EXL3 MUL1 checkpoint")
        self.manifest = manifest
        self.config = manifest.config
        self.device = torch.device(device)
        self.include_mtp = bool(include_mtp)
        self.host_allocator = host_allocator
        self.progress = progress
        self.mapped_host_bytes: int = 0
        self._handles: dict[str, Any] = {}
        self._open = False
        self._copied_bytes = 0

    def __enter__(self) -> Mistral5WeightLoader:
        self._open = True
        return self

    def __exit__(self, *exc) -> None:
        self._open = False
        for handle in self._handles.values():
            exit_fn = getattr(handle, "__exit__", None)
            if callable(exit_fn):
                exit_fn(None, None, None)
        self._handles.clear()

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError("Mistral5WeightLoader must be used inside a context manager")

    def _read_cpu_tensor(self, name: str) -> torch.Tensor:
        self._require_open()
        meta = self.manifest.tensors.get(name)
        if meta is None:
            raise CheckpointError(f"Mistral 5 EXL3 checkpoint missing tensor {name!r}")
        ctx = self._handles.get(meta.shard)
        if ctx is None:
            shard_path = self.manifest.snapshot / meta.shard
            ctx = safe_open(str(shard_path), framework="pt", device="cpu")
            ctx.__enter__()
            self._handles[meta.shard] = ctx
        return ctx.get_tensor(name)

    def _copy_to_device(
        self,
        dst: torch.Tensor,
        src_cpu: torch.Tensor,
        *,
        name: str | None = None,
        numeric: bool = True,
        record_provenance: bool = False,
    ) -> torch.Tensor:
        if tuple(src_cpu.shape) != tuple(dst.shape):
            raise ValueError(
                f"{name or 'tensor'}: shape mismatch source {tuple(src_cpu.shape)} != dest {tuple(dst.shape)}"
            )
        src_cast = src_cpu if src_cpu.dtype == dst.dtype else src_cpu.to(dtype=dst.dtype)
        dst.copy_(src_cast, non_blocking=False)
        if numeric:
            record_numeric_tensor(dst)
        if record_provenance and name is not None:
            provenance.record(
                dst,
                tensor_name=name,
                ranges=provenance.ranges_of(None, tuple(dst.shape)),
                packing=str(dst.dtype).removeprefix("torch."),
            )
        self._copied_bytes += dst.numel() * dst.element_size()
        return dst

    def load_tensor(
        self,
        name: str,
        *,
        dtype: torch.dtype | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Load one checkpoint tensor onto ``self.device`` in persistent or temporary storage."""
        src = self._read_cpu_tensor(name)
        target_dtype = src.dtype if dtype is None else dtype
        alloc = torch.empty if temporary else persistent_empty
        dst = alloc(tuple(src.shape), dtype=target_dtype, device=self.device)
        return self._copy_to_device(
            dst,
            src,
            name=name,
            numeric=not temporary,
            record_provenance=not temporary,
        )

    def load_tensors(
        self,
        names: Sequence[str],
        *,
        temporary: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        return tuple(self.load_tensor(name, temporary=temporary) for name in names)

    def _load_fp32_vector(self, name: str, *, temporary: bool = False) -> torch.Tensor:
        src = self._read_cpu_tensor(name).float().contiguous()
        if temporary:
            return src.to(device=self.device)
        dst = persistent_empty(tuple(src.shape), dtype=torch.float32, device=self.device)
        return self._copy_to_device(dst, src, name=name, numeric=True, record_provenance=True)

    def _load_cast_bf16_linear_group(
        self,
        tensor_names: Sequence[str],
        *,
        temporary: bool = False,
    ) -> torch.Tensor:
        """Load one or more 2D FP16/BF16 linear weights, concatenating along dim 0 as BF16."""
        parts: list[torch.Tensor] = []
        for name in tensor_names:
            src = self._read_cpu_tensor(name)
            if src.ndim != 2 or src.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(
                    f"{name}: expected 2D BF16/FP16 matrix, got {src.dtype} {tuple(src.shape)}"
                )
            parts.append(src.to(torch.bfloat16) if src.dtype != torch.bfloat16 else src)
        cat_cpu = parts[0].contiguous() if len(parts) == 1 else torch.cat(parts, dim=0).contiguous()
        if temporary:
            return cat_cpu.to(device=self.device)
        dst = persistent_empty(tuple(cat_cpu.shape), dtype=torch.bfloat16, device=self.device)
        self._copy_to_device(
            dst,
            cat_cpu,
            name=tensor_names[0] if len(tensor_names) == 1 else None,
            numeric=True,
            record_provenance=len(tensor_names) == 1,
        )
        return dst

    def load_exl3_linear(
        self,
        prefix: str,
        *,
        temporary: bool = False,
    ) -> EXL3TrellisWeight:
        """Load one EXL3 MUL1 dense linear projection (trellis, suh, svh, mul1)."""
        t_cpu = self._read_cpu_tensor(f"{prefix}.trellis")
        suh_cpu = self._read_cpu_tensor(f"{prefix}.suh")
        svh_cpu = self._read_cpu_tensor(f"{prefix}.svh")
        mul1_cpu = self._read_cpu_tensor(f"{prefix}.mul1")
        if t_cpu.ndim != 3 or t_cpu.dtype != torch.int16:
            raise ValueError(
                f"{prefix}.trellis: expected 3D int16, got {t_cpu.dtype} {tuple(t_cpu.shape)}"
            )
        validate_mul1_sentinel(mul1_cpu, name=f"{prefix}.mul1")
        bits = exl3_bits_from_trellis(
            tuple(t_cpu.shape),
            name=f"{prefix}.trellis",
            allowed=EXL3_DENSE_BITS,
        )
        in_features = int(t_cpu.shape[0]) * 16
        out_features = int(t_cpu.shape[1]) * 16
        alloc = torch.empty if temporary else persistent_empty
        trellis = alloc(tuple(t_cpu.shape), dtype=torch.int16, device=self.device)
        suh = alloc(tuple(suh_cpu.shape), dtype=torch.float16, device=self.device)
        svh = alloc(tuple(svh_cpu.shape), dtype=torch.float16, device=self.device)
        self._copy_to_device(
            trellis, t_cpu, name=f"{prefix}.trellis", numeric=not temporary, record_provenance=not temporary
        )
        self._copy_to_device(
            suh, suh_cpu, name=f"{prefix}.suh", numeric=not temporary, record_provenance=not temporary
        )
        self._copy_to_device(
            svh, svh_cpu, name=f"{prefix}.svh", numeric=not temporary, record_provenance=not temporary
        )
        return EXL3TrellisWeight(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            codebook="mul1",
        )

    def load_exl3_routed_experts(
        self,
        prefix: str,
        *,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> EXL3RoutedExpertsWeight | EXL3MixedRateRoutedExpertsWeight:
        """Load EXL3 MUL1 routed experts, returning uniform or per-expert mixed-rate buckets."""
        self._require_open()
        moe_cfg = self.config.moe
        ids = tuple(range(moe_cfg.num_experts)) if expert_ids is None else tuple(expert_ids)
        if not ids:
            raise ValueError(f"{prefix}: routed experts require at least one expert id")
        count = len(ids)
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim
        clamp_scale = float(self.config.squared_relu_tanh_clamp_scale)
        alloc = torch.empty if temporary else persistent_empty

        # Inspect bitrate pairs from safetensors metadata without copying payload bytes yet.
        rate_groups: dict[tuple[int | float, int | float], list[tuple[int, int]]] = {}
        for idx, expert in enumerate(ids):
            w1_meta = self.manifest.tensors.get(f"{prefix}.experts.{expert}.w1.trellis")
            w2_meta = self.manifest.tensors.get(f"{prefix}.experts.{expert}.w2.trellis")
            if w1_meta is None or w2_meta is None:
                raise CheckpointError(
                    f"{prefix}.experts.{expert}: missing w1.trellis or w2.trellis"
                )
            w1_bits = exl3_bits_from_trellis(
                w1_meta.shape,
                name=f"{prefix}.experts.{expert}.w1.trellis",
                allowed=EXL3_DENSE_BITS,
            )
            w2_bits = exl3_bits_from_trellis(
                w2_meta.shape,
                name=f"{prefix}.experts.{expert}.w2.trellis",
                allowed=EXL3_DENSE_BITS,
            )
            rate_groups.setdefault((w1_bits, w2_bits), []).append((idx, expert))

        # Fast path: all experts in this layer share a single (w1_bits, w2_bits) pair.
        if len(rate_groups) == 1:
            (w1_bits, w2_bits), entries = next(iter(rate_groups.items()))
            e0 = entries[0][1]
            w1_shape = self.manifest.tensors[f"{prefix}.experts.{e0}.w1.trellis"].shape
            w2_shape = self.manifest.tensors[f"{prefix}.experts.{e0}.w2.trellis"].shape
            w1_trellis = alloc((count, *w1_shape), dtype=torch.int16, device=self.device)
            w1_suh = alloc((count, latent), dtype=torch.float16, device=self.device)
            w1_svh = alloc((count, inter), dtype=torch.float16, device=self.device)
            w2_trellis = alloc((count, *w2_shape), dtype=torch.int16, device=self.device)
            w2_suh = alloc((count, inter), dtype=torch.float16, device=self.device)
            w2_svh = alloc((count, latent), dtype=torch.float16, device=self.device)

            for idx, expert in entries:
                ep = f"{prefix}.experts.{expert}"
                validate_mul1_sentinel(self._read_cpu_tensor(f"{ep}.w1.mul1"), name=f"{ep}.w1.mul1")
                validate_mul1_sentinel(self._read_cpu_tensor(f"{ep}.w2.mul1"), name=f"{ep}.w2.mul1")
                self._copy_to_device(w1_trellis[idx], self._read_cpu_tensor(f"{ep}.w1.trellis"), numeric=False)
                self._copy_to_device(w1_suh[idx], self._read_cpu_tensor(f"{ep}.w1.suh"), numeric=False)
                self._copy_to_device(w1_svh[idx], self._read_cpu_tensor(f"{ep}.w1.svh"), numeric=False)
                self._copy_to_device(w2_trellis[idx], self._read_cpu_tensor(f"{ep}.w2.trellis"), numeric=False)
                self._copy_to_device(w2_suh[idx], self._read_cpu_tensor(f"{ep}.w2.suh"), numeric=False)
                self._copy_to_device(w2_svh[idx], self._read_cpu_tensor(f"{ep}.w2.svh"), numeric=False)

            if not temporary:
                for t in (w1_trellis, w1_suh, w1_svh, w2_trellis, w2_suh, w2_svh):
                    record_numeric_tensor(t)
            return EXL3RoutedExpertsWeight(
                w1_trellis=w1_trellis,
                w1_suh=w1_suh,
                w1_svh=w1_svh,
                w2_trellis=w2_trellis,
                w2_suh=w2_suh,
                w2_svh=w2_svh,
                w1_bits=w1_bits,
                w2_bits=w2_bits,
                num_experts=count,
                hidden_size=latent,
                intermediate_size=inter,
                clamp_scale=clamp_scale,
                codebook="mul1",
            )

        # Mixed-rate (MCKP) path: group experts by sorted (w1_bits, w2_bits) buckets and
        # share zero-copy scale slices from contiguous packed scale tables so prefill can
        # hoist Hadamard rotations across all buckets.
        sorted_rates = sorted(rate_groups.keys(), key=lambda pair: (float(pair[0]), float(pair[1])))
        packed_w1_suh = alloc((count, latent), dtype=torch.float16, device=self.device)
        packed_w1_svh = alloc((count, inter), dtype=torch.float16, device=self.device)
        packed_w2_suh = alloc((count, inter), dtype=torch.float16, device=self.device)
        packed_w2_svh = alloc((count, latent), dtype=torch.float16, device=self.device)

        e2b_host = torch.empty((count,), dtype=torch.int32)
        e2s_host = torch.empty((count,), dtype=torch.int32)
        e2p_host = torch.empty((count,), dtype=torch.int32)

        buckets: list[EXL3RoutedExpertsWeight] = []
        packed_offset = 0
        for bucket_idx, (w1_bits, w2_bits) in enumerate(sorted_rates):
            entries = rate_groups[(w1_bits, w2_bits)]
            bucket_n = len(entries)
            e0 = entries[0][1]
            w1_shape = self.manifest.tensors[f"{prefix}.experts.{e0}.w1.trellis"].shape
            w2_shape = self.manifest.tensors[f"{prefix}.experts.{e0}.w2.trellis"].shape

            b_w1_trellis = alloc((bucket_n, *w1_shape), dtype=torch.int16, device=self.device)
            b_w2_trellis = alloc((bucket_n, *w2_shape), dtype=torch.int16, device=self.device)
            b_w1_suh = packed_w1_suh[packed_offset : packed_offset + bucket_n]
            b_w1_svh = packed_w1_svh[packed_offset : packed_offset + bucket_n]
            b_w2_suh = packed_w2_suh[packed_offset : packed_offset + bucket_n]
            b_w2_svh = packed_w2_svh[packed_offset : packed_offset + bucket_n]

            for slot, (logical_idx, expert) in enumerate(entries):
                ep = f"{prefix}.experts.{expert}"
                validate_mul1_sentinel(self._read_cpu_tensor(f"{ep}.w1.mul1"), name=f"{ep}.w1.mul1")
                validate_mul1_sentinel(self._read_cpu_tensor(f"{ep}.w2.mul1"), name=f"{ep}.w2.mul1")
                self._copy_to_device(b_w1_trellis[slot], self._read_cpu_tensor(f"{ep}.w1.trellis"), numeric=False)
                self._copy_to_device(b_w1_suh[slot], self._read_cpu_tensor(f"{ep}.w1.suh"), numeric=False)
                self._copy_to_device(b_w1_svh[slot], self._read_cpu_tensor(f"{ep}.w1.svh"), numeric=False)
                self._copy_to_device(b_w2_trellis[slot], self._read_cpu_tensor(f"{ep}.w2.trellis"), numeric=False)
                self._copy_to_device(b_w2_suh[slot], self._read_cpu_tensor(f"{ep}.w2.suh"), numeric=False)
                self._copy_to_device(b_w2_svh[slot], self._read_cpu_tensor(f"{ep}.w2.svh"), numeric=False)
                e2b_host[logical_idx] = bucket_idx
                e2s_host[logical_idx] = slot
                e2p_host[logical_idx] = packed_offset + slot

            if not temporary:
                record_numeric_tensor(b_w1_trellis)
                record_numeric_tensor(b_w2_trellis)

            buckets.append(
                EXL3RoutedExpertsWeight(
                    w1_trellis=b_w1_trellis,
                    w1_suh=b_w1_suh,
                    w1_svh=b_w1_svh,
                    w2_trellis=b_w2_trellis,
                    w2_suh=b_w2_suh,
                    w2_svh=b_w2_svh,
                    w1_bits=w1_bits,
                    w2_bits=w2_bits,
                    num_experts=bucket_n,
                    hidden_size=latent,
                    intermediate_size=inter,
                    clamp_scale=clamp_scale,
                    codebook="mul1",
                )
            )
            packed_offset += bucket_n

        expert_to_bucket = alloc((count,), dtype=torch.int32, device=self.device)
        expert_to_slot = alloc((count,), dtype=torch.int32, device=self.device)
        expert_to_packed = alloc((count,), dtype=torch.int32, device=self.device)
        self._copy_to_device(expert_to_bucket, e2b_host, numeric=not temporary)
        self._copy_to_device(expert_to_slot, e2s_host, numeric=not temporary)
        self._copy_to_device(expert_to_packed, e2p_host, numeric=not temporary)
        if not temporary:
            for t in (packed_w1_suh, packed_w1_svh, packed_w2_suh, packed_w2_svh):
                record_numeric_tensor(t)

        return EXL3MixedRateRoutedExpertsWeight(
            buckets=tuple(buckets),
            expert_to_bucket=expert_to_bucket,
            expert_to_slot=expert_to_slot,
            num_experts=count,
            hidden_size=latent,
            intermediate_size=inter,
            clamp_scale=clamp_scale,
            codebook="mul1",
            expert_to_packed=expert_to_packed,
            packed_w1_suh=packed_w1_suh,
            packed_w1_svh=packed_w1_svh,
            packed_w2_suh=packed_w2_suh,
            packed_w2_svh=packed_w2_svh,
        )

    def load_wide_residual(
        self,
        prefix: str,
        branch: Literal["attention", "ffn"],
        *,
        temporary: bool = False,
    ) -> WideResidualWeights:
        conn = f"{prefix}.{branch}_connection"
        return WideResidualWeights(
            read_logit=self._load_fp32_vector(f"{conn}.reader.read_logit", temporary=temporary),
            write_logit=self._load_fp32_vector(f"{conn}.writer.write_logit", temporary=temporary),
            retention_logit=self._load_fp32_vector(f"{conn}.writer.retention_logit", temporary=temporary),
        )

    def load_embeddings(self, *, temporary: bool = False) -> EXL3EmbeddingWeight | torch.Tensor:
        """Load 4-bit EXL3 GPU embeddings or BF16 embeddings (into pinned mapped host RAM when configured)."""
        self._require_open()
        if _EXL3_EMBED_TRELLIS_KEY in self.manifest.tensors:
            t_cpu = self._read_cpu_tensor(_EXL3_EMBED_TRELLIS_KEY)
            s_cpu = self._read_cpu_tensor(_EXL3_EMBED_SIGNS_KEY)
            alloc = torch.empty if temporary else persistent_empty
            trellis = alloc(tuple(t_cpu.shape), dtype=torch.int16, device=self.device)
            signs = alloc(tuple(s_cpu.shape), dtype=torch.float16, device=self.device)
            self._copy_to_device(
                trellis,
                t_cpu,
                name=_EXL3_EMBED_TRELLIS_KEY,
                numeric=not temporary,
                record_provenance=not temporary,
            )
            self._copy_to_device(
                signs,
                s_cpu,
                name=_EXL3_EMBED_SIGNS_KEY,
                numeric=not temporary,
                record_provenance=not temporary,
            )
            return EXL3EmbeddingWeight(
                trellis=trellis,
                signs=signs,
                vocab_size=int(t_cpu.shape[0]),
                hidden_size=int(self.config.dim),
                words_per_group=int(t_cpu.shape[1]) // int(s_cpu.shape[0]),
            )

        if _BF16_EMBED_KEY not in self.manifest.tensors:
            raise CheckpointError(
                f"Mistral 5 EXL3 checkpoint missing both {_EXL3_EMBED_TRELLIS_KEY} and {_BF16_EMBED_KEY}"
            )
        if self.host_allocator is not None and not temporary:
            cpu_tensor = self._read_cpu_tensor(_BF16_EMBED_KEY)
            if cpu_tensor.dtype != torch.bfloat16:
                cpu_tensor = cpu_tensor.to(torch.bfloat16)
            region = self.host_allocator(_BF16_EMBED_KEY, tuple(cpu_tensor.shape), torch.bfloat16)
            region.host_view.copy_(cpu_tensor)
            dest = region.device_view
            record_numeric_tensor(dest)
            provenance.record(
                dest,
                tensor_name=_BF16_EMBED_KEY,
                ranges=provenance.ranges_of(None, tuple(dest.shape)),
                packing="bfloat16",
            )
            self.mapped_host_bytes += int(region.nbytes)
            self._copied_bytes += int(region.nbytes)
            return dest

        return self.load_tensor(_BF16_EMBED_KEY, dtype=torch.bfloat16, temporary=temporary)

    def load_readout(self, *, temporary: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        read_logit = self._load_fp32_vector(
            "model.language_model.wide_residual_readout.read_logit", temporary=temporary
        )
        norm = self.load_tensor("model.language_model.norm.weight", dtype=torch.bfloat16, temporary=temporary)
        return read_logit, norm

    def load_lm_head(self, *, temporary: bool = False) -> EXL3TrellisWeight:
        return self.load_exl3_linear("lm_head", temporary=temporary)

    def _load_gdp(self, mixer_prefix: str, *, temporary: bool = False) -> GDPWeights:
        gdp = self.config.gdp
        q_w = self.load_exl3_linear(f"{mixer_prefix}.q_proj", temporary=temporary)
        k_w = self.load_exl3_linear(f"{mixer_prefix}.k_proj", temporary=temporary)
        v_w = self.load_exl3_linear(f"{mixer_prefix}.v_proj", temporary=temporary)
        g_w = self.load_exl3_linear(f"{mixer_prefix}.o_gate_proj", temporary=temporary)
        wqkv_gate = GroupedLinearWeights(
            parts=(q_w, k_w, v_w, g_w),
            widths=(gdp.q_dim, gdp.k_dim, gdp.v_dim, gdp.output_dim),
        )
        w_decay_beta = self._load_cast_bf16_linear_group(
            (f"{mixer_prefix}.decay_proj.weight", f"{mixer_prefix}.beta_proj.weight"),
            temporary=temporary,
        )
        wo = self.load_exl3_linear(f"{mixer_prefix}.o_proj", temporary=temporary)
        conv_cpu = self._read_cpu_tensor(f"{mixer_prefix}.conv1d.weight")
        if conv_cpu.ndim == 3 and conv_cpu.shape[1] == 1:
            conv_cpu = conv_cpu.squeeze(1)
        conv_bf16 = conv_cpu.to(torch.bfloat16).contiguous()
        alloc = torch.empty if temporary else persistent_empty
        conv1d = alloc(tuple(conv_bf16.shape), dtype=torch.bfloat16, device=self.device)
        self._copy_to_device(
            conv1d,
            conv_bf16,
            name=f"{mixer_prefix}.conv1d.weight",
            numeric=not temporary,
            record_provenance=not temporary,
        )
        a_log = self._load_fp32_vector(f"{mixer_prefix}.A_log", temporary=temporary)
        dt_bias = self._load_fp32_vector(f"{mixer_prefix}.dt_bias", temporary=temporary)
        o_norm = self.load_tensor(f"{mixer_prefix}.o_norm.weight", temporary=temporary)
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=gdp.q_dim,
            k_dim=gdp.k_dim,
            v_dim=gdp.v_dim,
            output_dim=gdp.output_dim,
            local_heads=gdp.n_v_heads,
        )

    def _load_sparse_mqa(
        self,
        mixer_prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> SparseMQAWeights:
        q_size = self.config.n_heads * self.config.head_dim
        kv_size = self.config.n_kv_heads * self.config.head_dim
        q_w = self.load_exl3_linear(f"{mixer_prefix}.q_proj", temporary=temporary)
        k_w = self.load_exl3_linear(f"{mixer_prefix}.k_proj", temporary=temporary)
        v_w = self.load_exl3_linear(f"{mixer_prefix}.v_proj", temporary=temporary)
        qkv_proj = GroupedLinearWeights(parts=(q_w, k_w, v_w), widths=(q_size, kv_size, kv_size))
        wo = self.load_exl3_linear(f"{mixer_prefix}.o_proj", temporary=temporary)
        indexer: DSAIndexerWeights | None = None
        if has_indexer:
            q_norm_w, q_norm_b, k_norm_w, k_norm_b = self.load_tensors(
                (
                    f"{mixer_prefix}.indexer_q_input_norm.weight",
                    f"{mixer_prefix}.indexer_q_input_norm.bias",
                    f"{mixer_prefix}.indexer_k_norm.weight",
                    f"{mixer_prefix}.indexer_k_norm.bias",
                ),
                temporary=temporary,
            )
            wq_b = self._load_cast_bf16_linear_group(
                (f"{mixer_prefix}.indexer_wq_b.weight",), temporary=temporary
            )
            wk_weights_proj = self._load_cast_bf16_linear_group(
                (f"{mixer_prefix}.indexer_wk.weight", f"{mixer_prefix}.indexer_weights_proj.weight"),
                temporary=temporary,
            )
            indexer = DSAIndexerWeights(
                q_input_norm_weight=q_norm_w,
                q_input_norm_bias=q_norm_b,
                wq_b=wq_b,
                wk_weights_proj=wk_weights_proj,
                k_norm_weight=k_norm_w,
                k_norm_bias=k_norm_b,
                head_dim=dsa.head_dim,
                n_heads=dsa.n_heads,
            )
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=self.config.n_heads,
        )

    def _load_latent_moe(
        self,
        ffn_prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> LatentMoEWeights:
        shortcut_read_logit = (
            self._load_fp32_vector(f"{ffn_prefix}.shortcut_moe_reader.read_logit", temporary=temporary)
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self.load_tensor(f"{ffn_prefix}.shortcut_moe_pre_norm.weight", dtype=torch.bfloat16, temporary=temporary)
            if with_shortcut
            else None
        )
        gate = self._load_cast_bf16_linear_group((f"{ffn_prefix}.gate.weight",), temporary=temporary)
        router_biases = (
            self.load_tensor(f"{ffn_prefix}.router_biases", temporary=temporary)
            if self.config.moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_exl3_linear(f"{ffn_prefix}.routed_expert_down_proj", temporary=temporary)
        latent_norm = self.load_tensor(
            f"{ffn_prefix}.routed_expert_norm.weight", dtype=torch.bfloat16, temporary=temporary
        )
        up_proj = self.load_exl3_linear(f"{ffn_prefix}.routed_expert_up_proj", temporary=temporary)
        shared = UngatedMLPWeights(
            w1=self.load_exl3_linear(f"{ffn_prefix}.shared_w1", temporary=temporary),
            w2=self.load_exl3_linear(f"{ffn_prefix}.shared_w2", temporary=temporary),
        )
        experts = self.load_exl3_routed_experts(ffn_prefix, expert_ids=expert_ids, temporary=temporary)
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
        )

    def load_block(
        self,
        block_idx: int,
        *,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> BlockWeights:
        """Load one complete fused decoder block (mixer + optional dense FFN or shortcut MoE)."""
        spec = self.config.blocks[block_idx]
        bp = f"model.language_model.layers.{block_idx}"
        attention_norm = self.load_tensor(f"{bp}.attention_norm.weight", dtype=torch.bfloat16, temporary=temporary)
        attention_conn = self.load_wide_residual(bp, "attention", temporary=temporary)
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self._load_gdp(f"{bp}.mixer", temporary=temporary)
        else:
            mixer = self._load_sparse_mqa(
                f"{bp}.mixer", has_indexer=spec.has_indexer, dsa=self.config.dsa, temporary=temporary
            )
        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            ffn_norm = self.load_tensor(f"{bp}.ffn_norm.weight", dtype=torch.bfloat16, temporary=temporary)
            ffn_conn = self.load_wide_residual(bp, "ffn", temporary=temporary)
            if spec.is_dense_ffn:
                ffn = UngatedMLPWeights(
                    w1=self.load_exl3_linear(f"{bp}.ffn.w1", temporary=temporary),
                    w2=self.load_exl3_linear(f"{bp}.ffn.w2", temporary=temporary),
                )
            else:
                ffn = self._load_latent_moe(
                    f"{bp}.ffn",
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                    expert_ids=expert_ids,
                    temporary=temporary,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_mtp(
        self,
        layer_idx: int = 0,
        *,
        expert_ids: Sequence[int] | None = None,
        temporary: bool = False,
    ) -> MTPWeights:
        """Load the 1-layer Mistral 5 EXL3 MTP speculative drafter weights."""
        if self.config.mtp is None:
            raise ValueError("Mistral 5 config does not declare an MTP drafter")
        mtp = self.config.mtp
        if not 0 <= layer_idx < mtp.n_layers:
            raise ValueError(f"MTP layer_idx {layer_idx} out of range [0, {mtp.n_layers})")
        if not mtp.is_moe:
            raise ValueError("Mistral 5 EXL3 MTP loader requires mtp.is_moe=True")

        norm_e = (
            self.load_tensor("mtp.pre_fc_norm_embedding.weight", dtype=torch.bfloat16, temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        norm_h = (
            self.load_tensor("mtp.pre_fc_norm_hidden.weight", dtype=torch.bfloat16, temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        linear = self.load_exl3_linear("mtp.fc", temporary=temporary)
        norm = self.load_tensor("mtp.norm.weight", dtype=torch.bfloat16, temporary=temporary)
        lp = f"mtp.layers.{layer_idx}"
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
        attention_norm = self.load_tensor(f"{lp}.attention_norm.weight", dtype=torch.bfloat16, temporary=temporary)
        attention = self._load_sparse_mqa(f"{lp}.mixer", has_indexer=True, dsa=mtp_dsa, temporary=temporary)
        ffn_norm = self.load_tensor(f"{lp}.ffn_norm.weight", dtype=torch.bfloat16, temporary=temporary)
        ffn = self._load_latent_moe(
            f"{lp}.ffn",
            with_wide_residual=False,
            with_shortcut=mtp.shortcut_moe,
            expert_ids=expert_ids,
            temporary=temporary,
        )
        return MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=norm,
            attention_norm=attention_norm,
            attention=attention,
            ffn_norm=ffn_norm,
            ffn=ffn,
        )


__all__ = [
    "BlockWeights",
    "DSAIndexerWeights",
    "GDPWeights",
    "GroupedLinearWeights",
    "HostWeightAllocator",
    "HostWeightRegion",
    "LatentMoEWeights",
    "MTPWeights",
    "Mistral5Checkpoint",
    "Mistral5WeightLoader",
    "Mistral5Weights",
    "SparseMQAWeights",
    "UngatedMLPWeights",
    "WideResidualWeights",
    "inspect_mistral5_checkpoint",
    "transient_storage_context",
    "validate_checkpoint_inventory",
]
