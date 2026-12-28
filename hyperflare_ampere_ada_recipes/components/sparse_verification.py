# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-dense-draft exact speculative chain verification for compact shortlist drafters.

Accepts sparse draft support ``(draft_support_ids [B, W-1, S], draft_support_probs [B, W-1, S])``
(e.g., ``S=16`` from ``fused_selector_draft_walk(..., compact=True)``) directly against dense
target probabilities ``target_probs [B, W, V]`` from ``PreparedSpeculativeDistributions``,
eliminating the ``[B, W-1, V]`` dense draft probability buffer while preserving exact
lossless speculative decoding (exact rejection test + streaming residual resampling
``r(v) = max(0, p(v) - q(v))``). Also supports ``W == 1`` rounds uniformly.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.sampling import RUNNING

from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN

_VERIFY_BLOCK = 1024
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


def _philox4x32_uniform_f32_cpu(seed_i64: int, offset_i64: int) -> float:
    """Bit-exact CPU mirror of ``_philox_uniform_f32`` (10-round Philox-4x32 with full 64-bit seed/offset)."""
    mask32 = 0xFFFFFFFF
    seed_u = seed_i64 & 0xFFFFFFFFFFFFFFFF
    off_u = offset_i64 & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u & mask32
    k1 = (seed_u >> 32) & mask32
    c0 = off_u & mask32
    c1 = (off_u >> 32) & mask32
    c2 = 0
    c3 = 0
    for _ in range(10):
        p0 = c0 * _PHILOX_M0
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        p1 = c2 * _PHILOX_M1
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & mask32
        k1 = (k1 + _PHILOX_W1) & mask32
    return float((c0 >> 9) + 0.5) * (1.0 / 8388608.0)


@triton.jit
def _philox_uniform_f32(seed_i64, offset_i64):
    """10-round Philox-4x32 mixing full 64-bit seed and 64-bit offset into (0, 1)."""
    seed_u = seed_i64.to(tl.uint64)
    off_u = offset_i64.to(tl.uint64)
    k0 = (seed_u & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed_u >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c0 = (off_u & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((off_u >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c2 = tl.full((), 0, tl.uint32)
    c3 = tl.full((), 0, tl.uint32)
    M0 = tl.full((), 0xD2511F53, tl.uint32)
    M1 = tl.full((), 0xCD9E8D57, tl.uint32)
    W0 = tl.full((), 0x9E3779B9, tl.uint32)
    W1 = tl.full((), 0xBB67AE85, tl.uint32)
    for _ in tl.static_range(10):
        p0 = c0.to(tl.uint64) * M0.to(tl.uint64)
        hi0 = ((p0 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        lo0 = (p0 & 0xFFFFFFFF).to(tl.uint32)
        p1 = c2.to(tl.uint64) * M1.to(tl.uint64)
        hi1 = ((p1 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        lo1 = (p1 & 0xFFFFFFFF).to(tl.uint32)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = k0 + W0
        k1 = k1 + W1
    return ((c0 >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)


@triton.jit
def _sparse_chain_verify_kernel(
    DraftSupportIds,
    DraftSupportProbs,
    DraftTokens,
    DraftValid,
    TargetProbs,
    TargetValid,
    Limits,
    RowValid,
    Seeds,
    Offsets,
    OutTokenIds,
    OutProposedCount,
    OutAcceptedDrafts,
    OutOfferedDrafts,
    OutValid,
    OutRngIncrement,
    OutSurvival,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    SUPPORT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_live = tl.load(RowValid + row).to(tl.int1)
    raw_lim = tl.load(Limits + row).to(tl.int32)
    lim_ok = (raw_lim >= 1) & (raw_lim <= WIDTH)
    lim = tl.where(is_live & lim_ok, raw_lim, 0)
    offered = tl.maximum(lim - 1, 0)

    # Default outputs for invalid or inactive rows
    for c in tl.static_range(WIDTH):
        tl.store(OutTokenIds + row * WIDTH + c, tl.full((), -1, tl.int64))
    if WIDTH > 1:
        for c in tl.static_range(WIDTH - 1):
            tl.store(OutSurvival + row * (WIDTH - 1) + c, tl.full((), -1.0, tl.float32))

    n_blocks = tl.cdiv(V, BLOCK)
    v_range = tl.arange(0, BLOCK)

    # 1. Fail-closed validation across all active draft & target columns
    row_ok = is_live & lim_ok
    if row_ok:
        for c in tl.static_range(WIDTH):
            if c < lim:
                t_ok = tl.load(TargetValid + row * WIDTH + c).to(tl.int1)
                row_ok = row_ok & t_ok
        if WIDTH > 1:
            s_offs = tl.arange(0, SUPPORT)
            for k in tl.static_range(WIDTH - 1):
                if k < offered:
                    d_tok = tl.load(DraftTokens + row * (WIDTH - 1) + k).to(tl.int64)
                    d_ok = tl.load(DraftValid + row * (WIDTH - 1) + k).to(tl.int1)
                    s_base = (row * (WIDTH - 1) + k) * SUPPORT
                    s_ids = tl.load(DraftSupportIds + s_base + s_offs).to(tl.int64)
                    s_probs = tl.load(DraftSupportProbs + s_base + s_offs)
                    s_finite = (s_probs == s_probs) & (s_probs < float("inf")) & (s_probs >= 0.0)
                    s_id_ok = (s_probs == 0.0) | ((s_ids >= 0) & (s_ids < V))
                    s_ok = tl.min((s_finite & s_id_ok).to(tl.int32), axis=0) != 0
                    s_mass = tl.sum(s_probs, axis=0)
                    mass_ok = (s_mass == s_mass) & (tl.abs(s_mass - 1.0) <= 1e-4)
                    row_ok = row_ok & d_ok & (d_tok >= 0) & (d_tok < V) & s_ok & mass_ok

    # Validate every active target probability distribution [0 .. lim - 1]
    if row_ok:
        for c in tl.static_range(WIDTH):
            if c < lim:
                col_base = (row * WIDTH + c) * V
                col_mass = tl.full((), 0.0, tl.float32)
                col_ok = tl.full((), 1, tl.int32)
                for b in range(n_blocks):
                    v_ids = b * BLOCK + v_range
                    mask = v_ids < V
                    p_vec = tl.load(TargetProbs + col_base + v_ids, mask=mask, other=0.0)
                    p_ok = (p_vec == p_vec) & (p_vec < float("inf")) & (p_vec >= 0.0)
                    col_ok = col_ok & tl.min(tl.where(mask, p_ok.to(tl.int32), 1), axis=0)
                    col_mass = col_mass + tl.sum(tl.where(mask, p_vec, 0.0), axis=0)
                row_ok = row_ok & (col_ok != 0) & (col_mass == col_mass) & (tl.abs(col_mass - 1.0) <= 1e-4)

    if not row_ok:
        tl.store(OutProposedCount + row, tl.full((), 0, tl.int32))
        tl.store(OutAcceptedDrafts + row, tl.full((), 0, tl.int32))
        tl.store(OutOfferedDrafts + row, tl.where(is_live & lim_ok, offered, tl.full((), 0, tl.int32)))
        tl.store(OutValid + row, tl.full((), 0, tl.int1))
        tl.store(OutRngIncrement + row, tl.full((), 0, tl.int64))
        return

    seed = tl.load(Seeds + row).to(tl.int64)
    base_off = tl.load(Offsets + row).to(tl.int64)

    # 2. Sequential acceptance check across k = 0 .. offered - 1
    accepted = tl.full((), 0, tl.int32)
    rejected = tl.full((), 0, tl.int1)
    reject_step = offered
    if WIDTH > 1:
        prefix_survival = tl.full((), 1.0, tl.float32)
        s_offs = tl.arange(0, SUPPORT)
        for k in tl.static_range(WIDTH - 1):
            if k < offered:
                d_tok = tl.load(DraftTokens + row * (WIDTH - 1) + k).to(tl.int64)
                p_tok = tl.load(TargetProbs + (row * WIDTH + k) * V + d_tok)
                s_base = (row * (WIDTH - 1) + k) * SUPPORT
                s_ids = tl.load(DraftSupportIds + s_base + s_offs).to(tl.int64)
                s_probs = tl.load(DraftSupportProbs + s_base + s_offs)
                q_tok = tl.sum(tl.where(s_ids == d_tok, s_probs, 0.0), axis=0)
                ratio = tl.where(q_tok > 0.0, tl.minimum(p_tok / q_tok, 1.0), tl.where(p_tok > 0.0, 1.0, 0.0))
                prefix_survival = prefix_survival * ratio
                tl.store(OutSurvival + row * (WIDTH - 1) + k, prefix_survival)

                u = _philox_uniform_f32(seed, base_off + k)
                step_acc = (p_tok > 0.0) & ((q_tok <= 0.0) | (u * q_tok <= p_tok))
                if not rejected:
                    if step_acc:
                        tl.store(OutTokenIds + row * WIDTH + k, d_tok)
                        accepted = accepted + 1
                    else:
                        rejected = tl.full((), 1, tl.int1)
                        reject_step = tl.full((), k, tl.int32)

    # 3. Hoist sparse support for reject_step once per row, compute residual mass Z and argmax fallbacks
    t_row_base = (row * WIDTH + reject_step.to(tl.int64)) * V
    u_sample = _philox_uniform_f32(seed, base_off + offered)
    s_offs = tl.arange(0, SUPPORT)
    if WIDTH > 1 and rejected:
        s_base = (row * (WIDTH - 1) + reject_step.to(tl.int64)) * SUPPORT
        rej_s_ids = tl.load(DraftSupportIds + s_base + s_offs).to(tl.int64)
        rej_s_probs = tl.load(DraftSupportProbs + s_base + s_offs)
    else:
        rej_s_ids = tl.full((SUPPORT,), -1, tl.int64)
        rej_s_probs = tl.zeros((SUPPORT,), dtype=tl.float32)

    total_mass = tl.full((), 0.0, tl.float32)
    r_argmax_val = tl.full((), -1.0, tl.float32)
    r_argmax_id = tl.full((), 0, tl.int64)
    p_argmax_val = tl.full((), -1.0, tl.float32)
    p_argmax_id = tl.full((), 0, tl.int64)

    for b in range(n_blocks):
        v_ids = b * BLOCK + v_range
        mask = v_ids < V
        p_vec = tl.load(TargetProbs + t_row_base + v_ids, mask=mask, other=0.0)
        p_blk_max = tl.max(tl.where(mask, p_vec, -1.0), axis=0)
        if p_blk_max > p_argmax_val:
            p_argmax_val = p_blk_max
            p_argmax_id = tl.min(tl.where(mask & (p_vec == p_blk_max), v_ids, V), axis=0).to(tl.int64)
        if WIDTH > 1 and rejected:
            q_vec = tl.sum(tl.where(v_ids[:, None] == rej_s_ids[None, :], rej_s_probs[None, :], 0.0), axis=1)
            r_vec = tl.maximum(p_vec - q_vec, 0.0)
        else:
            r_vec = tl.maximum(p_vec, 0.0)
        total_mass = total_mass + tl.sum(tl.where(mask, r_vec, 0.0), axis=0)
        r_blk_max = tl.max(tl.where(mask, r_vec, -1.0), axis=0)
        if r_blk_max > r_argmax_val:
            r_argmax_val = r_blk_max
            r_argmax_id = tl.min(tl.where(mask & (r_vec == r_blk_max), v_ids, V), axis=0).to(tl.int64)

    # 4. Inverse-CDF draw from r_vec / total_mass (fallback to p_vec argmax when residual mass <= 0)
    picked = tl.where(total_mass > 0.0, r_argmax_id, p_argmax_id)
    if total_mass > 0.0:
        thresh = u_sample * total_mass
        running = tl.full((), 0.0, tl.float32)
        found = tl.full((), 0, tl.int1)
        for b in range(n_blocks):
            if not found:
                v_ids = b * BLOCK + v_range
                mask = v_ids < V
                p_vec = tl.load(TargetProbs + t_row_base + v_ids, mask=mask, other=0.0)
                if WIDTH > 1 and rejected:
                    q_vec = tl.sum(
                        tl.where(v_ids[:, None] == rej_s_ids[None, :], rej_s_probs[None, :], 0.0), axis=1
                    )
                    r_vec = tl.maximum(p_vec - q_vec, 0.0)
                else:
                    r_vec = tl.maximum(p_vec, 0.0)
                r_vec = tl.where(mask, r_vec, 0.0)
                blk_sum = tl.sum(r_vec, axis=0)
                if running + blk_sum >= thresh:
                    csum = running + tl.cumsum(r_vec, axis=0)
                    hit = tl.min(tl.where(mask & (r_vec > 0.0) & (csum >= thresh), v_ids, V), axis=0)
                    if hit < V:
                        picked = hit.to(tl.int64)
                        found = tl.full((), 1, tl.int1)
                running = running + blk_sum

    tl.store(OutTokenIds + row * WIDTH + reject_step.to(tl.int64), picked)
    tl.store(OutProposedCount + row, accepted + 1)
    tl.store(OutAcceptedDrafts + row, accepted)
    tl.store(OutOfferedDrafts + row, offered)
    tl.store(OutValid + row, tl.full((), 1, tl.int1))
    rng_inc = 4 * ((WIDTH + 1 + 3) // 4)
    tl.store(OutRngIncrement + row, tl.full((), rng_inc, tl.int64))


class PreparedSparseDraftVerification:
    """CUDA-graph-safe exact chain verification for sparse draft supports against dense target probs."""

    def __init__(
        self,
        *,
        batch: int,
        width: int,
        support_width: int,
        vocab_size: int,
        requests,
        rng,
        device: torch.device | str,
        buffers=None,
    ) -> None:
        if batch < 1 or width < 1:
            raise ValueError(f"PreparedSparseDraftVerification requires batch>=1 and width>=1, got {(batch, width)}")
        if vocab_size < 1:
            raise ValueError(f"PreparedSparseDraftVerification requires vocab_size>=1, got {vocab_size}")
        if support_width < 1 or (support_width & (support_width - 1)) != 0:
            raise ValueError(f"support_width must be a power of 2, got {support_width}")
        self.batch = int(batch)
        self.width = int(width)
        self.support_width = int(support_width)
        self.vocab_size = int(vocab_size)
        self.requests = requests
        self.rng = rng
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        if buffers is not None:
            layout = SpeculativeAcceptance.storage_layout(self.batch, self.width)
            self.output = SpeculativeAcceptance(
                **{
                    name: buffers.zeros(shape, dtype).fill_(-1 if name in ("token_ids", "survival") else 0)
                    for name, (shape, dtype) in layout.items()
                }
            )
            self._seeds = buffers.zeros((self.batch,), torch.int64)
            self._offsets = buffers.zeros((self.batch,), torch.int64)
        else:
            self.output = SpeculativeAcceptance.allocate(self.batch, self.width, self.device)
            self._seeds = torch.zeros((self.batch,), dtype=torch.int64, device=self.device)
            self._offsets = torch.zeros((self.batch,), dtype=torch.int64, device=self.device)
        self._row_arange = torch.arange(self.batch, dtype=torch.int64, device=self.device)
        self._dummy_sup_ids = None
        self._dummy_sup_probs = None
        self._dummy_tok = None
        self._dummy_val = None
        if self.width == 1:
            self._dummy_sup_ids = torch.zeros((1,), dtype=torch.int64, device=self.device)
            self._dummy_sup_probs = torch.zeros((1,), dtype=torch.float32, device=self.device)
            self._dummy_tok = torch.zeros((1,), dtype=torch.int64, device=self.device)
            self._dummy_val = torch.zeros((1,), dtype=torch.bool, device=self.device)

    def prepare(self) -> None:
        """Eagerly compile the sparse verification Triton kernel prior to CUDA graph capture."""
        if self.device.type != "cuda":
            return
        b, w, s, v = self.batch, self.width, self.support_width, self.vocab_size
        dummy_target = torch.zeros((b, w, v), dtype=torch.float32, device=self.device)
        dummy_tval = torch.zeros((b, w), dtype=torch.bool, device=self.device)
        dummy_limits = torch.ones((b,), dtype=torch.int32, device=self.device)
        dummy_live = torch.zeros((b,), dtype=torch.bool, device=self.device)
        if w == 1:
            sup_ids = self._dummy_sup_ids
            sup_probs = self._dummy_sup_probs
            d_tok = self._dummy_tok
            d_val = self._dummy_val
        else:
            sup_ids = torch.zeros((b, w - 1, s), dtype=torch.int64, device=self.device)
            sup_probs = torch.zeros((b, w - 1, s), dtype=torch.float32, device=self.device)
            d_tok = torch.zeros((b, w - 1), dtype=torch.int64, device=self.device)
            d_val = torch.zeros((b, w - 1), dtype=torch.bool, device=self.device)
        _sparse_chain_verify_kernel[(b,)](
            sup_ids,
            sup_probs,
            d_tok,
            d_val,
            dummy_target,
            dummy_tval,
            dummy_limits,
            dummy_live,
            self._seeds,
            self._offsets,
            self.output.token_ids,
            self.output.proposed_count,
            self.output.accepted_drafts,
            self.output.offered_drafts,
            self.output.valid,
            self.output.rng_increment,
            self.output.survival,
            V=v,
            WIDTH=w,
            SUPPORT=s,
            BLOCK=_VERIFY_BLOCK,
            num_warps=4,
        )

    def _check_tensor(
        self,
        tensor: torch.Tensor,
        *,
        name: str,
        shape: tuple[int, ...],
        dtype: torch.dtype | tuple[torch.dtype, ...],
        contiguous: bool = True,
    ) -> torch.Tensor:
        dtypes = (dtype,) if isinstance(dtype, torch.dtype) else dtype
        if tensor.device != self.device:
            raise ValueError(f"{name}: expected device {self.device}, got {tensor.device}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype not in dtypes:
            raise ValueError(f"{name}: expected dtype in {dtypes}, got {tensor.dtype}")
        if contiguous and not tensor.is_contiguous():
            raise ValueError(f"{name}: expected contiguous tensor")
        return tensor

    def run(
        self,
        *,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        draft_tokens: torch.Tensor | None,
        draft_valid: torch.Tensor | None,
        target_probs: torch.Tensor,
        target_valid: torch.Tensor,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        token_limits: torch.Tensor,
    ) -> SpeculativeAcceptance:
        """Verify draft chain (or draw 1 target token when ``width == 1``) into ``self.output``."""
        b, w, s, v = self.batch, self.width, self.support_width, self.vocab_size
        self._check_tensor(target_probs, name="target_probs", shape=(b, w, v), dtype=torch.float32)
        self._check_tensor(target_valid, name="target_valid", shape=(b, w), dtype=torch.bool)
        self._check_tensor(slots, name="slots", shape=(b,), dtype=(torch.int32, torch.int64), contiguous=False)
        self._check_tensor(generations, name="generations", shape=(b,), dtype=torch.int64, contiguous=False)
        self._check_tensor(token_limits, name="token_limits", shape=(b,), dtype=(torch.int32, torch.int64))
        if live_rows.device != self.device or live_rows.numel() != 1:
            raise ValueError(f"live_rows: expected 1-element tensor on {self.device}")
        if w > 1:
            if (
                draft_support_ids is None
                or draft_support_probs is None
                or draft_tokens is None
                or draft_valid is None
            ):
                raise ValueError("draft tensors are required when width > 1")
            self._check_tensor(draft_support_ids, name="draft_support_ids", shape=(b, w - 1, s), dtype=torch.int64)
            self._check_tensor(
                draft_support_probs, name="draft_support_probs", shape=(b, w - 1, s), dtype=torch.float32
            )
            self._check_tensor(draft_tokens, name="draft_tokens", shape=(b, w - 1), dtype=torch.int64)
            self._check_tensor(draft_valid, name="draft_valid", shape=(b, w - 1), dtype=torch.bool)
        safe = slots.long().clamp(0, self.requests.capacity - 1)
        selected = (
            (self._row_arange < live_rows.long().reshape(()))
            & (live_rows.long().reshape(()) >= 0)
            & (live_rows.long().reshape(()) <= b)
            & (slots >= 0)
            & (slots < self.requests.capacity)
            & (self.requests.generation[safe] == generations)
        )
        duplicates = ((slots[:, None] == slots[None, :]) & selected[:, None] & selected[None, :]).sum(-1) > 1
        live = selected & ~duplicates & (self.requests.status[safe] == RUNNING)

        self._seeds.copy_(self.requests.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        rng_off = torch.where(
            self.rng.generation[safe] == self.requests.generation[safe],
            self.rng.target_offset[safe],
            0,
        )
        self._offsets.copy_(rng_off)

        if not target_probs.is_cuda:
            self._run_cpu(
                draft_support_ids,
                draft_support_probs,
                draft_tokens,
                draft_valid,
                target_probs,
                target_valid,
                token_limits,
                live,
            )
            return self.output

        if w == 1:
            sup_ids = self._dummy_sup_ids
            sup_probs = self._dummy_sup_probs
            d_tok = self._dummy_tok
            d_val = self._dummy_val
        else:
            assert (
                draft_support_ids is not None
                and draft_support_probs is not None
                and draft_tokens is not None
                and draft_valid is not None
            )
            sup_ids = draft_support_ids.contiguous()
            sup_probs = draft_support_probs.contiguous()
            d_tok = draft_tokens.contiguous()
            d_val = draft_valid.contiguous()

        _sparse_chain_verify_kernel[(b,)](
            sup_ids,
            sup_probs,
            d_tok,
            d_val,
            target_probs.contiguous(),
            target_valid.contiguous(),
            token_limits.contiguous(),
            live.contiguous(),
            self._seeds,
            self._offsets,
            self.output.token_ids,
            self.output.proposed_count,
            self.output.accepted_drafts,
            self.output.offered_drafts,
            self.output.valid,
            self.output.rng_increment,
            self.output.survival,
            V=v,
            WIDTH=w,
            SUPPORT=self.support_width,
            BLOCK=_VERIFY_BLOCK,
            num_warps=4,
        )
        return self.output

    def _run_cpu(
        self,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        draft_tokens: torch.Tensor | None,
        draft_valid: torch.Tensor | None,
        target_probs: torch.Tensor,
        target_valid: torch.Tensor,
        token_limits: torch.Tensor,
        live: torch.Tensor,
    ) -> None:
        self.output.token_ids.fill_(-1)
        self.output.survival.fill_(-1.0)
        self.output.proposed_count.zero_()
        self.output.accepted_drafts.zero_()
        self.output.offered_drafts.zero_()
        self.output.valid.zero_()
        self.output.rng_increment.zero_()
        rng_inc = 4 * ((self.width + 1 + 3) // 4)
        for row in range(self.batch):
            if not bool(live[row].item()):
                continue
            raw_lim = int(token_limits[row].item())
            if not (1 <= raw_lim <= self.width):
                continue
            lim = raw_lim
            offered = max(lim - 1, 0)
            self.output.offered_drafts[row] = offered

            # Fail-closed validation across all active draft & target columns
            row_ok = all(bool(target_valid[row, c].item()) for c in range(lim))
            if row_ok:
                for c in range(lim):
                    pv = target_probs[row, c].float()
                    if not (bool((torch.isfinite(pv) & (pv >= 0.0)).all().item()) and abs(float(pv.sum().item()) - 1.0) <= 1e-4):
                        row_ok = False
                        break
            if row_ok and self.width > 1 and offered > 0:
                assert (
                    draft_support_ids is not None
                    and draft_support_probs is not None
                    and draft_tokens is not None
                    and draft_valid is not None
                )
                for k in range(offered):
                    dtok = int(draft_tokens[row, k].item())
                    sids = draft_support_ids[row, k]
                    sp = draft_support_probs[row, k].float()
                    s_ok = bool((torch.isfinite(sp) & (sp >= 0.0)).all().item())
                    s_id_ok = bool(((sp == 0.0) | ((sids >= 0) & (sids < self.vocab_size))).all().item())
                    s_mass = float(sp.sum().item())
                    if not (
                        bool(draft_valid[row, k].item())
                        and 0 <= dtok < self.vocab_size
                        and s_ok
                        and s_id_ok
                        and abs(s_mass - 1.0) <= 1e-4
                    ):
                        row_ok = False
                        break
            if not row_ok:
                continue

            seed_val = int(self._seeds[row].item())
            base_off = int(self._offsets[row].item())
            accepted = 0
            rejected_at = offered
            rejected = False
            prefix_survival = 1.0
            for k in range(offered):
                assert (
                    draft_support_ids is not None
                    and draft_support_probs is not None
                    and draft_tokens is not None
                )
                dtok = int(draft_tokens[row, k].item())
                p_tok = float(target_probs[row, k, dtok].item())
                s_ids = draft_support_ids[row, k]
                s_ps = draft_support_probs[row, k]
                q_tok = float(s_ps[s_ids == dtok].sum().item())
                ratio = min(p_tok / q_tok, 1.0) if q_tok > 0.0 else (1.0 if p_tok > 0.0 else 0.0)
                prefix_survival *= ratio
                self.output.survival[row, k] = prefix_survival
                u = _philox4x32_uniform_f32_cpu(seed_val, base_off + k)
                if not rejected:
                    if p_tok > 0.0 and (q_tok <= 0.0 or u * q_tok <= p_tok):
                        self.output.token_ids[row, k] = dtok
                        accepted += 1
                    else:
                        rejected = True
                        rejected_at = k

            p_vec = target_probs[row, rejected_at].float().clone()
            if rejected and self.width > 1:
                assert draft_support_ids is not None and draft_support_probs is not None
                q_dense = torch.zeros_like(p_vec)
                for sid, sp in zip(
                    draft_support_ids[row, rejected_at].tolist(),
                    draft_support_probs[row, rejected_at].tolist(),
                    strict=True,
                ):
                    if 0 <= sid < self.vocab_size:
                        q_dense[sid] += float(sp)
                r_vec = (p_vec - q_dense).clamp_min(0.0)
            else:
                r_vec = p_vec.clamp_min(0.0)
            mass = float(r_vec.sum().item())
            if mass > 0.0:
                u_s = _philox4x32_uniform_f32_cpu(seed_val, base_off + offered) * mass
                csum = r_vec.cumsum(0)
                hits = torch.nonzero((r_vec > 0.0) & (csum >= u_s), as_tuple=False)
                picked = int(hits[0].item()) if hits.numel() > 0 else int(r_vec.argmax().item())
            else:
                picked = int(p_vec.argmax().item())
            self.output.token_ids[row, rejected_at] = picked
            self.output.proposed_count[row] = accepted + 1
            self.output.accepted_drafts[row] = accepted
            self.output.valid[row] = True
            self.output.rng_increment[row] = rng_inc


__all__ = ["PreparedSparseDraftVerification"]
