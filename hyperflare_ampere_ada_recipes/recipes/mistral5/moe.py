# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 Shortcut Latent MoE layers for Mistral 5 EXL3 on Ampere and Ada."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3MixedRateRoutedExpertsWeight,
    EXL3RoutedExpertsWeight,
    PreparedEXL3MixedRateRoutedExperts,
    PreparedEXL3RoutedExperts,
)
from hyperflare_ampere_ada_recipes.components.rms_norm import PreparedTorchRMSNorm

from .config import MoEConfig
from .mlp import PreparedUngatedMLP, UngatedMLPScratch, prepare_projection
from .weights import LatentMoEWeights

if TYPE_CHECKING:
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit
def _normalized_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    valid_tokens_ptr,
    selected_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    LOGITS_STRIDE: tl.constexpr,
    SELECTED_LOGITS_STRIDE: tl.constexpr,
    TOPK_IDS_STRIDE: tl.constexpr,
    TOPK_WEIGHTS_STRIDE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_IN_LOGIT_SPACE: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Normalized sigmoid routing with score-space or logit-space bias and smallest-ID tie breaking."""
    row = tl.program_id(0).to(tl.int64)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    if HAS_VALID_TOKENS:
        valid_tokens = tl.load(valid_tokens_ptr).to(tl.int64)
        if row >= valid_tokens:
            tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, 0.0, mask=k_mask)
            tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, 0.0, mask=k_mask)
            return

    row_ptr = logits_ptr + row * LOGITS_STRIDE
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        keys = (logits + bias) if BIAS_IN_LOGIT_SPACE else (scores + bias)
    else:
        keys = scores

    valid_key = col_mask & (keys == keys)
    safe_keys = tl.where(valid_key, keys, float("-inf"))
    bits = safe_keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(valid_key, packed, _INT64_MIN)

    topk_ids = tl.full((BLOCK_K,), -1, dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        best = tl.max(packed, axis=0)
        best_valid = best != _INT64_MIN
        packed = tl.where(best_valid & (packed == best), _INT64_MIN, packed)
        best_id = tl.where(best_valid, (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32), -1)
        topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    valid_sel = k_mask & (topk_ids >= 0) & (topk_ids < NUM_EXPERTS)
    safe_ids = tl.where(valid_sel, topk_ids, 0)
    sel_logits = tl.load(row_ptr + safe_ids, mask=valid_sel, other=0.0).to(tl.float32)
    raw_weights = tl.where(valid_sel, tl.sigmoid(sel_logits), 0.0)
    weight_sum = tl.sum(raw_weights, axis=0)
    weights = tl.where(valid_sel & (weight_sum > 0.0), raw_weights / weight_sum * ROUTED_SCALE, 0.0)

    tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, sel_logits, mask=k_mask)
    tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, weights, mask=k_mask)


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned scratch buffers for normalized-sigmoid top-k routing."""

    selected_logits: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device | str,
        *,
        experts: int,
        top_k: int,
        buffers=None,
    ) -> RouterScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("RouterScratch tokens must be a positive integer")
        if type(top_k) is not int or not 0 < top_k <= experts:
            raise ValueError(f"RouterScratch top_k={top_k} must lie in (0, {experts}]")

        def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return buffers.zeros(shape, dtype)

        return cls(
            selected_logits=make((tokens, top_k), torch.float32),
            ids=make((tokens, top_k), torch.int32),
            weights=make((tokens, top_k), torch.float32),
        )

    def rows(self, tokens: int) -> RouterScratch:
        if type(tokens) is not int or not 0 < tokens <= self.ids.shape[0]:
            raise ValueError("RouterScratch rows exceed allocated capacity")
        return RouterScratch(
            selected_logits=self.selected_logits[:tokens],
            ids=self.ids[:tokens],
            weights=self.weights[:tokens],
        )


class PreparedSigmoidRouter:
    """Prepared CUDA-graph-safe normalized-sigmoid top-k router with optional load-balancing bias."""

    def __init__(
        self,
        logits: torch.Tensor,
        scratch: RouterScratch,
        *,
        routed_scaling_factor: float,
        correction_bias: torch.Tensor | None = None,
        bias_space: str = "score",
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        if bias_space not in ("score", "logit"):
            raise ValueError(f"router bias_space must be 'score' or 'logit', got {bias_space!r}")
        tokens, experts = (int(d) for d in logits.shape)
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        top_k = int(shape[1])
        for tensor, dtype in (
            (scratch.selected_logits, torch.float32),
            (scratch.ids, torch.int32),
            (scratch.weights, torch.float32),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or tensor.device != logits.device
                or tensor.stride(1) != 1
            ):
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous columns")
        if correction_bias is not None and (
            correction_bias.ndim != 1
            or int(correction_bias.shape[0]) != experts
            or correction_bias.dtype not in (torch.bfloat16, torch.float32)
            or not correction_bias.is_contiguous()
            or correction_bias.device != logits.device
        ):
            raise ValueError("router correction_bias must be contiguous 1D BF16/FP32 [experts] on device")
        if num_valid_tokens is not None and (
            num_valid_tokens.numel() != 1
            or num_valid_tokens.dtype not in (torch.int32, torch.int64)
            or num_valid_tokens.device != logits.device
        ):
            raise ValueError("router num_valid_tokens must be a 1-element int32/int64 tensor on the logits device")

        self.logits: torch.Tensor | None = logits
        self.scratch: RouterScratch | None = scratch
        self.device = logits.device
        self.dtype = logits.dtype
        self.shape = tuple(logits.shape)
        self.stride = tuple(logits.stride())
        self.correction_bias = correction_bias
        self._has_bias = correction_bias is not None
        self._has_valid_tokens = num_valid_tokens is not None
        self._valid_tokens_dtype = None if num_valid_tokens is None else num_valid_tokens.dtype
        self._bound_valid_tokens = num_valid_tokens
        self._dummy_bias = (
            correction_bias
            if correction_bias is not None
            else torch.zeros((experts,), dtype=torch.float32, device=logits.device)
        )
        self._dummy_valid_tokens = torch.zeros((1,), dtype=torch.int32, device=logits.device)
        self._output_layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...] | None = None

        self._grid = (tokens, 1, 1)
        self._options = dict(
            LOGITS_STRIDE=int(logits.stride(0)),
            SELECTED_LOGITS_STRIDE=int(scratch.selected_logits.stride(0)),
            TOPK_IDS_STRIDE=int(scratch.ids.stride(0)),
            TOPK_WEIGHTS_STRIDE=int(scratch.weights.stride(0)),
            NUM_EXPERTS=experts,
            TOP_K=top_k,
            ROUTED_SCALE=float(routed_scaling_factor),
            HAS_BIAS=self._has_bias,
            BIAS_IN_LOGIT_SPACE=(bias_space == "logit"),
            HAS_VALID_TOKENS=self._has_valid_tokens,
            BLOCK_E=triton.next_power_of_2(experts),
            BLOCK_K=max(triton.next_power_of_2(top_k), 2),
            num_warps=4,
        )
        valid_arg = self._dummy_valid_tokens if num_valid_tokens is None else num_valid_tokens
        self._compiled = prepare_triton(
            _normalized_sigmoid_topk_kernel,
            (
                logits,
                self._dummy_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
            ),
            self._grid,
            **self._options,
        ).compiled

    def functional(self, *, session: PreparationSession) -> PreparedSigmoidRouter:
        del session
        if self.scratch is not None:
            self._output_layouts = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights)
            )
            self._bound_valid_tokens = None
            self.logits = None
            self.scratch = None
        return self

    def __call__(
        self,
        logits: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> RouterScratch | None:
        if (
            logits.dtype != self.dtype
            or tuple(logits.shape) != self.shape
            or tuple(logits.stride()) != self.stride
            or logits.device != self.device
        ):
            raise ValueError("router logits must preserve prepared dtype, shape, strides, and device")
        scratch = self.scratch
        if scratch is None:
            assert self._output_layouts is not None
            scratch = RouterScratch(
                *(
                    torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                    for shape, stride, dtype in self._output_layouts
                )
            )
            if self._has_valid_tokens:
                if num_valid_tokens is None:
                    raise ValueError("functional router requires num_valid_tokens")
                if (
                    num_valid_tokens.numel() != 1
                    or num_valid_tokens.dtype != self._valid_tokens_dtype
                    or num_valid_tokens.device != self.device
                ):
                    raise ValueError("functional router num_valid_tokens must preserve prepared dtype and device")
                valid_arg = num_valid_tokens
            else:
                if num_valid_tokens is not None:
                    raise ValueError("router was prepared without num_valid_tokens")
                valid_arg = self._dummy_valid_tokens
        else:
            if num_valid_tokens is not None and num_valid_tokens is not self._bound_valid_tokens:
                raise ValueError("Runtime num_valid_tokens override requires functional router")
            valid_arg = self._dummy_valid_tokens if self._bound_valid_tokens is None else self._bound_valid_tokens

        launch_triton(
            _normalized_sigmoid_topk_kernel,
            self._compiled,
            (
                logits,
                self._dummy_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
            ),
            self._grid,
            **self._options,
        )
        if self.scratch is None:
            return scratch
        return None


@dataclass(frozen=True)
class LatentMoEScratch:
    """Caller-owned TP=1 graph scratch reusable across serialized Shortcut Latent MoE layers."""

    router_logits: torch.Tensor
    routes: RouterScratch
    latent: torch.Tensor
    expert_out: torch.Tensor
    normed_latent: torch.Tensor
    routed_output: torch.Tensor
    shared: UngatedMLPScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        moe: MoEConfig,
        device: torch.device | str,
        *,
        routed_buffers=None,
        shared_buffers=None,
    ) -> LatentMoEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("LatentMoEScratch token capacity must be a positive integer")

        def make_routed(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if routed_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return routed_buffers.zeros(shape, dtype)

        return cls(
            router_logits=make_routed((tokens, moe.num_experts), torch.bfloat16),
            routes=RouterScratch.allocate(
                tokens,
                device,
                experts=moe.num_experts,
                top_k=moe.num_experts_per_tok,
                buffers=routed_buffers,
            ),
            latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            expert_out=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            normed_latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            routed_output=make_routed((tokens, hidden), torch.bfloat16),
            shared=UngatedMLPScratch.allocate(
                tokens,
                hidden,
                moe.shared_intermediate_dim,
                device,
                buffers=shared_buffers,
            ),
        )

    def rows(self, tokens: int) -> LatentMoEScratch:
        if type(tokens) is not int or not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("LatentMoEScratch rows exceed allocated capacity")
        return LatentMoEScratch(
            router_logits=self.router_logits[:tokens],
            routes=self.routes.rows(tokens),
            latent=self.latent[:tokens],
            expert_out=self.expert_out[:tokens],
            normed_latent=self.normed_latent[:tokens],
            routed_output=self.routed_output[:tokens],
            shared=self.shared.rows(tokens),
        )


class PreparedLatentMoE:
    """Prepared TP=1 Mistral 5 Shortcut Latent MoE supporting uniform and mixed-rate EXL3 experts."""

    def __init__(
        self,
        weights: LatentMoEWeights,
        moe: MoEConfig,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        scratch: LatentMoEScratch,
        *,
        session: PreparationSession,
        name: str,
        routed_workspace: ScratchArena | torch.Tensor | None = None,
        shared_workspace: ScratchArena | torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        num_valid_tokens: torch.Tensor | None = None,
        activation_mode: str = "auto",
        reserve_sms: int = 0,
    ) -> None:
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported MoE renorm_strategy: {moe.renorm_strategy!r}")
        if moe.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"PreparedLatentMoE requires 'score' or 'logit' router bias space, got {moe.router_bias_space!r}"
            )
        if shortcut_source.ndim != 2 or ffn_source.ndim != 2:
            raise ValueError("PreparedLatentMoE sources must be 2D [tokens, dim] tensors")
        if shortcut_source.shape != ffn_source.shape or shortcut_source.dtype != torch.bfloat16:
            raise ValueError("PreparedLatentMoE requires matching BF16 shortcut and FFN sources")
        if not isinstance(weights.experts, (EXL3RoutedExpertsWeight, EXL3MixedRateRoutedExpertsWeight)):
            raise TypeError(
                "PreparedLatentMoE requires EXL3RoutedExpertsWeight or EXL3MixedRateRoutedExpertsWeight, "
                f"got {type(weights.experts).__name__}"
            )

        self.weights = weights
        self.moe = moe
        self.device = shortcut_source.device
        self.tokens = int(shortcut_source.shape[0])
        self.hidden = int(shortcut_source.shape[1])
        self.scratch: LatentMoEScratch | None = scratch
        self.num_valid_tokens = num_valid_tokens
        shared_ws = routed_workspace if shared_workspace is None else shared_workspace

        if weights.router_biases is not None:
            record_numeric_tensor(weights.router_biases)
        if weights.routed_expert_norm is not None:
            record_numeric_tensor(weights.routed_expert_norm)

        self.proj_gate = prepare_projection(
            shortcut_source,
            weights.gate,
            scratch.router_logits,
            session=session,
            name=f"{name}.gate",
        )
        self.router = PreparedSigmoidRouter(
            scratch.router_logits,
            scratch.routes,
            routed_scaling_factor=float(moe.routed_scale),
            correction_bias=weights.router_biases,
            bias_space=moe.router_bias_space,
            num_valid_tokens=num_valid_tokens,
        )
        self.proj_down = prepare_projection(
            shortcut_source,
            weights.routed_expert_down_proj,
            scratch.latent,
            session=session,
            name=f"{name}.routed_down",
            workspace=routed_workspace,
            activation_mode=activation_mode,
        )
        if isinstance(weights.experts, EXL3MixedRateRoutedExpertsWeight):
            self.experts: PreparedEXL3RoutedExperts | PreparedEXL3MixedRateRoutedExperts = (
                PreparedEXL3MixedRateRoutedExperts(
                    scratch.latent,
                    weights.experts,
                    scratch.routes.ids,
                    scratch.routes.weights,
                    scratch.expert_out,
                    session=session,
                    name=f"{name}.experts",
                    workspace=routed_workspace,
                    reserve_sms=reserve_sms,
                )
            )
        else:
            self.experts = PreparedEXL3RoutedExperts(
                scratch.latent,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                session=session,
                name=f"{name}.experts",
                workspace=routed_workspace,
                reserve_sms=reserve_sms,
            )
        self.routed_norm = (
            PreparedTorchRMSNorm(
                scratch.expert_out,
                weights.routed_expert_norm,
                scratch.normed_latent,
                eps=norm_eps,
                session=session,
                name=f"{name}.routed_norm",
            )
            if moe.expert_latent_rms_norm
            else None
        )
        up_source = scratch.normed_latent if self.routed_norm is not None else scratch.expert_out
        self.proj_up = prepare_projection(
            up_source,
            weights.routed_expert_up_proj,
            scratch.routed_output,
            session=session,
            name=f"{name}.routed_up",
            workspace=routed_workspace,
            activation_mode=activation_mode,
        )
        self.shared_mlp = PreparedUngatedMLP(
            ffn_source,
            weights.shared_experts.w1,
            weights.shared_experts.w2,
            scratch.shared.projected,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=shared_ws,
            clamp_scale=clamp_scale,
            activation_mode=activation_mode,
        )
        self._routed_functional = False
        self._shared_functional = False

    def functional(
        self,
        *,
        session: PreparationSession,
        routed: bool = True,
        shared: bool = True,
    ) -> PreparedLatentMoE:
        if routed and not self._routed_functional:
            self._routed_functional = True
            self.proj_gate.functional(session=session)
            self.router.functional(session=session)
            self.proj_down.functional(session=session)
            self.experts.functional(session=session)
            if self.routed_norm is not None:
                self.routed_norm.functional(session=session)
            self.proj_up.functional(session=session)
        if shared and not self._shared_functional:
            self._shared_functional = True
            self.shared_mlp.functional(session=session)
        if self._routed_functional and self._shared_functional:
            self.scratch = None
        return self

    def run_routed(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the routed branch (router -> latent down -> EXL3 experts -> norm -> up)."""
        if self._routed_functional:
            logits = self.proj_gate(shortcut_source)
            valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
            routes = self.router(logits, num_valid_tokens=valid)
            assert routes is not None
            latent = self.proj_down(shortcut_source)
            expert_out = self.experts(latent, routes.ids, routes.weights, num_valid_tokens=valid)
            normed = expert_out if self.routed_norm is None else self.routed_norm(expert_out)
            return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

        if num_valid_tokens is not None and num_valid_tokens is not self.num_valid_tokens:
            raise ValueError("Runtime num_valid_tokens override requires functional routed MoE")
        logits = self.proj_gate(shortcut_source)
        self.router(logits)
        self.proj_down(shortcut_source)
        expert_out = self.experts(num_valid_tokens=self.num_valid_tokens)
        normed = expert_out if self.routed_norm is None else self.routed_norm(expert_out)
        return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

    def run_shared(
        self,
        ffn_source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the post-mixer shared expert MLP."""
        return self.shared_mlp(ffn_source, output=output)

    def __call__(
        self,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both routed and shared branches serially and return ``(routed_out, shared_out)``."""
        routed = self.run_routed(shortcut_source, num_valid_tokens=num_valid_tokens)
        shared = self.run_shared(ffn_source)
        return routed, shared


__all__ = [
    "LatentMoEScratch",
    "PreparedLatentMoE",
    "PreparedSigmoidRouter",
    "RouterScratch",
]
