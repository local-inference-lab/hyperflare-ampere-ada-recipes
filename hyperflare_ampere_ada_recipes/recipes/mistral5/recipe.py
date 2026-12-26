# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline recipe declaration, EXL3 checkpoints, and memory costs for Mistral 5 on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    RecipeParameters,
    SpeculationParameters,
    explicit_flags_from_args,
)
from ignition.planning import ENGINE_CAPABILITIES
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_ampere_ada_recipes.components.capabilities import AMPERE_ADA_CAPABILITIES

from .config import Mistral5Config, PAGE_TOKENS
from .exl3 import estimate_mistral5_exl3_bytes, is_exl3_quantization

# NemoChonk-Nano-95B geometry (32 GDP + 8 Sparse MQA/DSA blocks, dim=3072).
_NANO_HIDDEN_SIZE = 3_072
_NANO_GDP_BLOCKS = 32
_NANO_SPARSE_MQA_BLOCKS = 8

# Prefill chunk defaults by GPU VRAM capacity: 24 GiB discrete cards default to 1024 tokens
# to keep static EXL3 prefill pools and DecoderScratch within 24 GiB alongside weights and KV cache.
_COMPACT_PREFILL_VRAM_MAX_BYTES = 26 << 30
_LOW_VRAM_DEFAULT_PREFILL_CHUNK = 1024
_LARGE_VRAM_DEFAULT_PREFILL_CHUNK = 4096

# Static scratch, workspace, and CUDA graph overhead terms for TP=1 EXL3 NemoChonk-Nano:
# - Base fixed overhead: Trellis split-K c_tmp, workspaces ScratchArena, runtime state, graph overhead.
# - Per-prefill-token scratch: TrellisStreamPool + EXL3MoEStreamPool + DecoderScratch (+ MTP cache-write lane).
# - Per-concurrency decode scratch: shared decode/resume scratch and request/completion buffers.
# - Speculative verification scratch: shared verify DecoderScratch + 32-layer GDP records +
#   shared speculative sampling/proposal working arena + shared MTP decode lane.
_NANO_EXL3_GRAPH_BASE_BYTES = 160 << 20
_NANO_PREFILL_TOKEN_SCRATCH_BYTES = 455_680
_NANO_MTP_PREFILL_TOKEN_SCRATCH_BYTES = 40_960
_NANO_DECODE_ROW_SCRATCH_BYTES = 4 << 20
_NANO_MTP_DECODE_BASE_BYTES = 24 << 20
_NANO_MTP_DECODE_ROW_SCRATCH_BYTES = 2 << 20
_NANO_SPEC_VERIFY_TOKEN_SCRATCH_BYTES = 7 << 20


def estimate_nano_exl3_graph_bytes(
    *,
    prefill_chunk: int,
    max_concurrency: int,
    draft_tokens: int,
    speculative_token_capacity: int = 64,
) -> int:
    """Estimate static scratch, workspace, and CUDA graph VRAM bytes for TP=1 NemoChonk-Nano EXL3."""
    speculative = draft_tokens > 0
    prefill_per_tok = _NANO_PREFILL_TOKEN_SCRATCH_BYTES + (
        _NANO_MTP_PREFILL_TOKEN_SCRATCH_BYTES if speculative else 0
    )
    total = (
        _NANO_EXL3_GRAPH_BASE_BYTES
        + prefill_chunk * prefill_per_tok
        + max_concurrency * _NANO_DECODE_ROW_SCRATCH_BYTES
    )
    if speculative:
        max_width = draft_tokens + 1
        max_verify_tokens = min(max_concurrency * max_width, speculative_token_capacity)
        total += (
            _NANO_MTP_DECODE_BASE_BYTES
            + max_concurrency * _NANO_MTP_DECODE_ROW_SCRATCH_BYTES
            + max_verify_tokens * _NANO_SPEC_VERIFY_TOKEN_SCRATCH_BYTES
        )
    return total


_NANO_EXL3_GRAPH_BYTES = estimate_nano_exl3_graph_bytes(
    prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
    max_concurrency=8,
    draft_tokens=3,
)
_NANO_EXL3_PLAIN_GRAPH_BYTES = estimate_nano_exl3_graph_bytes(
    prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
    max_concurrency=8,
    draft_tokens=0,
)
# Logical 64-token page bytes: 8 Sparse MQA FP8 KV + scale + DSA index planes (+ MTP BF16 KV + index when speculating).
_NANO_PLAIN_PAGE_BYTES = 337_920
_NANO_SPECULATIVE_PAGE_BYTES = 411_904
# Per-request continuation row bytes for TP=1 plain decode and eight-token verification capacity (max_draft_tokens=7).
_NANO_PLAIN_STATE_ROW_BYTES = 28_754_176
_NANO_SPECULATIVE_STATE_ROW_BYTES = 36_471_552

# Cap reserved device headroom on discrete GPUs with <= 36 GiB VRAM so 24 GiB cards retain KV capacity.
_LOW_VRAM_HEADROOM_MAX_BYTES = 36 << 30
_LOW_VRAM_HEADROOM_BYTES = 384 << 20

# Community EXL3 MUL1 1.66bpw QAD checkpoint (BF16 embed_tokens offloaded to pinned host RAM).
_EXL3_166_REPO = "WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.66bpw-QAD"
_EXL3_166_REVISION = "0c830a43c1e2421c1d6180cb640e5260a3d45698"
_EXL3_166_SERVED_NAME = "NemoChonk-Nano-95B-A7B-Preview-exl3-1.66bpw-QAD"
_EXL3_166_STORED_BYTES = 25_475_283_924
_EXL3_166_DEVICE_BYTES = 22_587_222_908
_EXL3_166_MAPPED_HOST_BYTES = 1_610_612_736
_EXL3_166_DRAFT_BYTES = 868_141_056

# Community EXL3 MUL1 1.78bpw QAD checkpoint (4-bit EXL3 GPU embeddings).
_EXL3_178_REPO = "WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD"
_EXL3_178_REVISION = "1d7424aea822c1404572bc614e064c339df9ace8"
_EXL3_178_SERVED_NAME = "NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD"
_EXL3_178_STORED_BYTES = 24_118_073_878
_EXL3_178_DEVICE_BYTES = 22_840_625_598
_EXL3_178_DRAFT_BYTES = 868_141_056

_NANO_EXL3_RANKS = MappingProxyType(
    {
        1: RankCosts(
            state_row_bytes=_NANO_SPECULATIVE_STATE_ROW_BYTES,
            page_bytes=_NANO_SPECULATIVE_PAGE_BYTES,
            graph_bytes=_NANO_EXL3_GRAPH_BYTES,
            vision_bytes=0,
            vision_slot_bytes=0,
        ),
    }
)
_NANO_EXL3_PLAIN_RANKS = MappingProxyType(
    {
        1: RankCosts(
            state_row_bytes=_NANO_PLAIN_STATE_ROW_BYTES,
            page_bytes=_NANO_PLAIN_PAGE_BYTES,
            graph_bytes=_NANO_EXL3_PLAIN_GRAPH_BYTES,
            vision_bytes=0,
            vision_slot_bytes=0,
        ),
    }
)

# Advertise every SM80/SM86/SM89 capability supported by the active Ignition build.
_PREPARATION_CAPABILITIES = tuple(
    capability for capability in AMPERE_ADA_CAPABILITIES if capability in ENGINE_CAPABILITIES
)


def _checkpoint_has_mtp(checkpoint: Checkpoint | None) -> bool:
    return checkpoint is None or checkpoint.draft_bytes > 0


def _is_low_vram_discrete_gpus(gpus: tuple[Any, ...]) -> bool:
    return bool(gpus) and all(
        not bool(getattr(gpu, "integrated", False))
        and int(getattr(gpu, "total_bytes", 0)) <= _LOW_VRAM_HEADROOM_MAX_BYTES
        for gpu in gpus
    )


def _is_large_vram_gpus(gpus: tuple[Any, ...]) -> bool:
    return bool(gpus) and all(
        int(getattr(gpu, "total_bytes", 0)) > _COMPACT_PREFILL_VRAM_MAX_BYTES for gpu in gpus
    )


@dataclass(frozen=True)
class Mistral5Parameters(RecipeParameters):
    """Preparation parameters for TP=1 Mistral 5 EXL3 language-model serving on Ampere and Ada."""

    def resolve(
        self,
        args: Any,
        configuration: Any,
        alias: str,
        context: ParameterContext,
    ) -> Mistral5Parameters:
        resolved = super().resolve(args, configuration, alias, context)
        explicit_flags = explicit_flags_from_args(args)
        if "--prefill-chunk-size" not in explicit_flags and context.gpus:
            target_chunk = (
                _LARGE_VRAM_DEFAULT_PREFILL_CHUNK
                if _is_large_vram_gpus(context.gpus)
                else _LOW_VRAM_DEFAULT_PREFILL_CHUNK
            )
            if resolved.prefill_chunk != target_chunk:
                resolved = replace(resolved, prefill_chunk=target_chunk)
        if not _checkpoint_has_mtp(context.checkpoint):
            if resolved.speculation is not None and resolved.speculation.draft_tokens > 0:
                if "--mtp-draft-tokens" in explicit_flags:
                    raise UsageError(
                        f"{alias}: checkpoint contains no MTP drafter weights; "
                        "pass --mtp-draft-tokens 0 or --no-mtp"
                    )
                resolved = replace(
                    resolved,
                    speculation=replace(resolved.speculation, draft_tokens=0, mtp_only=False),
                )
        return resolved

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None and context.world_size > 1:
            raise UsageError(
                "Mistral 5 EXL3 on Ampere/Ada supports TP=1 only; "
                f"got --tensor-parallel {context.world_size}"
            )
        if (
            not _checkpoint_has_mtp(context.checkpoint)
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
        ):
            raise UsageError(
                f"{context.alias}: checkpoint contains no MTP drafter weights; "
                "pass --mtp-draft-tokens 0 or --no-mtp"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if (
            self.speculation is not None
            and self.speculation.draft_tokens == 0
            and context.checkpoint is not None
            and context.checkpoint.draft_bytes > 0
        ):
            weights_bytes = max(0, weights_bytes - context.checkpoint.draft_bytes)
        return weights_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        spec = self.speculation
        draft_tokens = 0 if spec is None else int(spec.draft_tokens)
        spec_cap = 0 if spec is None else spec.effective_token_capacity(self.max_concurrency)
        graph_bytes = estimate_nano_exl3_graph_bytes(
            prefill_chunk=self.prefill_chunk,
            max_concurrency=self.max_concurrency,
            draft_tokens=draft_tokens,
            speculative_token_capacity=spec_cap,
        )
        if draft_tokens == 0:
            return replace(
                costs,
                state_row_bytes=_NANO_PLAIN_STATE_ROW_BYTES,
                page_bytes=_NANO_PLAIN_PAGE_BYTES,
                graph_bytes=graph_bytes,
            )
        return replace(costs, graph_bytes=graph_bytes)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if context.world_size == 1 and _is_low_vram_discrete_gpus(context.gpus):
            headroom_bytes = min(headroom_bytes, _LOW_VRAM_HEADROOM_BYTES)
        return super().adjust_headroom_bytes(headroom_bytes, context)

    def capacity_relief_options(self, attempt: Any, context: ParameterContext) -> list[str]:
        options = super().capacity_relief_options(attempt, context)
        if self.prefill_chunk > _LOW_VRAM_DEFAULT_PREFILL_CHUNK:
            for chunk in (_LOW_VRAM_DEFAULT_PREFILL_CHUNK, 512, 256):
                if chunk < self.prefill_chunk and attempt(replace(self, prefill_chunk=chunk)) is not None:
                    options.append(f"--prefill-chunk-size {chunk}")
                    break
        return options


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Resolve local or Hugging Face NemoChonk-Nano EXL3 checkpoints passed via ``--checkpoint``."""
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("model_type") != "nemochonk" or not is_exl3_quantization(raw.get("quantization_config")):
        return None
    try:
        cfg = Mistral5Config.from_hf_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if (
        cfg.dim != _NANO_HIDDEN_SIZE
        or cfg.num_gdp_blocks != _NANO_GDP_BLOCKS
        or cfg.num_sparse_mqa_blocks != _NANO_SPARSE_MQA_BLOCKS
    ):
        raise UsageError(
            f"{replacement.alias}: Ampere/Ada Mistral 5 EXL3 supports NemoChonk-Nano-95B geometry "
            f"(dim={_NANO_HIDDEN_SIZE}, {_NANO_GDP_BLOCKS} GDP + {_NANO_SPARSE_MQA_BLOCKS} sparse MQA blocks); "
            f"got dim={cfg.dim}, {cfg.num_gdp_blocks} GDP + {cfg.num_sparse_mqa_blocks} sparse MQA blocks"
        )
    estimate = estimate_mistral5_exl3_bytes(metadata, raw_config=raw)
    has_mtp = estimate.draft_bytes > 0
    return replace(
        replacement,
        stored_bytes=estimate.total_stored_bytes,
        device_bytes=estimate.device_bytes,
        mapped_host_bytes=estimate.mapped_host_bytes,
        draft_bytes=estimate.draft_bytes,
        ranks=_NANO_EXL3_RANKS if has_mtp else _NANO_EXL3_PLAIN_RANKS,
        plain_ranks=_NANO_EXL3_PLAIN_RANKS,
    )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_single

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Mistral 5 EXL3 on Ampere/Ada requires single-GPU TP=1 preparation")
    config = PreparationConfig(
        devices=(0,),
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="mistral5",
    served_model_name=_EXL3_166_SERVED_NAME,
    mapped_host_name="BF16 embeddings",
    prepare=prepare,
    usage=usage,
    preparation_capabilities=_PREPARATION_CAPABILITIES,
    inspect_replacement=_inspect_exl3_replacement,
    # Sampling defaults verified against the model card:
    # https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
    # (temperature=1.0, top_p=1.0, min_p=0.005; no author-published parameter ranges).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="nemochonk-nano-95b-exl3",
            repository=_EXL3_166_REPO,
            revision=_EXL3_166_REVISION,
            architecture="NemoChonkForConditionalGeneration",
            stored_bytes=_EXL3_166_STORED_BYTES,
            device_bytes=_EXL3_166_DEVICE_BYTES,
            mapped_host_bytes=_EXL3_166_MAPPED_HOST_BYTES,
            draft_bytes=_EXL3_166_DRAFT_BYTES,
            ranks=_NANO_EXL3_RANKS,
            plain_ranks=_NANO_EXL3_PLAIN_RANKS,
            served_model_name=_EXL3_166_SERVED_NAME,
        ),
        Checkpoint(
            alias="nemochonk-nano-95b-exl3-1.78bpw",
            repository=_EXL3_178_REPO,
            revision=_EXL3_178_REVISION,
            architecture="NemoChonkForConditionalGeneration",
            stored_bytes=_EXL3_178_STORED_BYTES,
            device_bytes=_EXL3_178_DEVICE_BYTES,
            mapped_host_bytes=0,
            draft_bytes=_EXL3_178_DRAFT_BYTES,
            ranks=_NANO_EXL3_RANKS,
            plain_ranks=_NANO_EXL3_PLAIN_RANKS,
            served_model_name=_EXL3_178_SERVED_NAME,
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    ranks=_NANO_EXL3_RANKS,
    plain_ranks=_NANO_EXL3_PLAIN_RANKS,
    parameters=Mistral5Parameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
        speculation=SpeculationParameters(
            draft_tokens=3,
            max_draft_tokens=7,
            token_capacity=64,
        ),
    ),
)

__all__ = [
    "Mistral5Parameters",
    "RECIPE",
    "estimate_nano_exl3_graph_bytes",
    "prepare",
    "usage",
]
