# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 CUDA-graph-safe Triton kernels for DFlash2 block-diffusion drafting.

All FP8 E4M3FN cache accesses operate on ``uint8`` views using software RNE
conversion (``_fp32_to_e4m3fn_u8``) so kernels compile and execute identically
on Ampere (SM80/SM86) and Ada (SM89) without native ``tl.float8e4nv`` pointers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .flashinfer_attention import _fp32_to_e4m3fn_u8

_MAX_FUSED_NORM_HIDDEN = 8192
_SUPPORTED_CACHE_DTYPES = (torch.float8_e4m3fn, torch.bfloat16)


def _check_cache_dtype(dtype: torch.dtype, name: str) -> bool:
    if dtype not in _SUPPORTED_CACHE_DTYPES:
        raise ValueError(f"{name}: expected float8_e4m3fn or bfloat16, got {dtype}")
    return dtype == torch.float8_e4m3fn


def _check_conv_geometry(hidden: int, *, group: int, width: int, taps: int, side: int) -> None:
    if group <= 0 or hidden % group != 0:
        raise ValueError(f"grouped_conv requires group > 0 dividing hidden={hidden}, got group={group}")
    if width <= 0 or taps <= 0 or side not in (0, 1):
        raise ValueError(f"grouped_conv invalid geometry: width={width}, taps={taps}, side={side}")


def _check_head_dim(head_dim: int, name: str) -> None:
    if head_dim < 2 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"{name}: head_dim must be a power of 2 >= 2, got {head_dim}")


def _row_norm_launch_config(hidden: int) -> tuple[int, int]:
    block_h = max(64, triton.next_power_of_2(hidden))
    if block_h <= 256:
        return block_h, 2
    if block_h <= 1024:
        return block_h, 4
    if block_h <= 2048:
        return block_h, 8
    return block_h, 16


@triton.jit
def _round_bf16(value):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


# ---------------------------------------------------------------------------
# 1. Qwen3RMSNorm (explicit BF16 cast before weight multiply)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen3_rmsnorm_kernel(
    X,
    Weight,
    Indices,
    Out,
    N,
    H: tl.constexpr,
    XS: tl.constexpr,
    OS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    INDEXED: tl.constexpr,
):
    out_row = tl.program_id(0)
    if INDEXED:
        src_row = tl.load(Indices + out_row).to(tl.int32)
        src_row = tl.where(src_row < 0, src_row + N, src_row)
    else:
        src_row = out_row
    cols = tl.arange(0, BLOCK_H)
    valid = cols < H
    x = tl.load(X + src_row.to(tl.int64) * XS + cols, mask=valid, other=0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(sum_sq, float(H)) + EPS)
    normed = _round_bf16(x * inv)
    w = tl.load(Weight + cols, mask=valid, other=0).to(tl.float32)
    out = _round_bf16(w * normed.to(tl.float32))
    tl.store(Out + out_row.to(tl.int64) * OS + cols, out, mask=valid)


def qwen3_rmsnorm(
    source: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Qwen3RMSNorm (explicit BF16 cast before weight multiply), optionally gathering ``indices``."""
    x2 = source.reshape(-1, source.shape[-1])
    n_src, hidden = int(x2.shape[0]), int(x2.shape[1])
    n_out = int(indices.numel()) if indices is not None else n_src
    if out is None:
        out = torch.empty((n_out, hidden), dtype=torch.bfloat16, device=source.device)
    out2 = out.reshape(n_out, hidden)
    if n_out == 0:
        return out
    if not x2.is_cuda:
        rows = x2[indices.long()] if indices is not None else x2
        xf = rows.float()
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16)
        out2.copy_((normed.float() * weight.float()).to(torch.bfloat16))
        return out
    if hidden > _MAX_FUSED_NORM_HIDDEN:
        raise ValueError(f"qwen3_rmsnorm hidden={hidden} exceeds {_MAX_FUSED_NORM_HIDDEN}")
    block_h, num_warps = _row_norm_launch_config(hidden)
    idx_arg = x2 if indices is None else indices.contiguous()
    _qwen3_rmsnorm_kernel[(n_out,)](
        x2,
        weight,
        idx_arg,
        out2,
        n_src,
        H=hidden,
        XS=x2.stride(0),
        OS=out2.stride(0),
        EPS=float(eps),
        BLOCK_H=block_h,
        INDEXED=indices is not None,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Block-Local Dynamic Depthwise Grouped Convolution (+ fused Residual+Norm)
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_conv_2d_kernel(
    X,
    Delta,
    Base,
    Y,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    TAPS: tl.constexpr,
    XS: tl.constexpr,
    DS: tl.constexpr,
    YS: tl.constexpr,
    SIDE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = cols < H
    row_in_block = row % WIDTH
    delta_row = row.to(tl.int64) * DS
    total = tl.zeros((BLOCK_H,), dtype=tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(
            X + (row - tap).to(tl.int64) * XS + cols,
            mask=valid & (row_in_block >= tap),
            other=0,
        ).to(tl.float32)
        delta = tl.load(
            Delta + delta_row + (SIDE * TAPS + tap) * (H // GROUP) + cols // GROUP,
            mask=valid,
            other=0,
        ).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + cols, mask=valid, other=0).to(tl.float32)
        coeff = _round_bf16(base + delta)
        prod = _round_bf16(coeff.to(tl.float32) * x)
        total = prod if tap == 0 else _round_bf16(total.to(tl.float32) + prod.to(tl.float32))
    tl.store(Y + row.to(tl.int64) * YS + cols, total, mask=valid)


@triton.jit
def _grouped_conv_residual_norm_kernel(
    X,
    Delta,
    Base,
    Residual,
    Weight,
    Indices,
    OutResidual,
    OutNorm,
    N,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    TAPS: tl.constexpr,
    XS: tl.constexpr,
    DS: tl.constexpr,
    RS: tl.constexpr,
    ORS: tl.constexpr,
    ONS: tl.constexpr,
    SIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    INDEXED: tl.constexpr,
):
    out_row = tl.program_id(0)
    if INDEXED:
        src_row = tl.load(Indices + out_row).to(tl.int32)
        src_row = tl.where(src_row < 0, src_row + N, src_row)
    else:
        src_row = out_row
    cols = tl.arange(0, BLOCK_H)
    valid = cols < H
    row_in_block = src_row % WIDTH
    delta_row = src_row.to(tl.int64) * DS
    total = tl.zeros((BLOCK_H,), dtype=tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(
            X + (src_row - tap).to(tl.int64) * XS + cols,
            mask=valid & (row_in_block >= tap),
            other=0,
        ).to(tl.float32)
        delta = tl.load(
            Delta + delta_row + (SIDE * TAPS + tap) * (H // GROUP) + cols // GROUP,
            mask=valid,
            other=0,
        ).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + cols, mask=valid, other=0).to(tl.float32)
        coeff = _round_bf16(base + delta)
        prod = _round_bf16(coeff.to(tl.float32) * x)
        total = prod if tap == 0 else _round_bf16(total.to(tl.float32) + prod.to(tl.float32))
    res = tl.load(Residual + src_row.to(tl.int64) * RS + cols, mask=valid, other=0).to(tl.float32)
    updated = _round_bf16(res + total.to(tl.float32))
    if not INDEXED:
        tl.store(OutResidual + out_row.to(tl.int64) * ORS + cols, updated, mask=valid)
    u_f32 = tl.where(valid, updated.to(tl.float32), 0.0)
    sum_sq = tl.sum(u_f32 * u_f32, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(sum_sq, float(H)) + EPS)
    normed = _round_bf16(u_f32 * inv)
    w = tl.load(Weight + cols, mask=valid, other=0).to(tl.float32)
    out = _round_bf16(w * normed.to(tl.float32))
    tl.store(OutNorm + out_row.to(tl.int64) * ONS + cols, out, mask=valid)


def grouped_conv_2d(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    *,
    group: int,
    width: int,
    taps: int,
    side: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute block-local dynamic depthwise grouped convolution on ``side`` (0=pre, 1=post)."""
    x2 = x.reshape(-1, x.shape[-1])
    d2 = delta.reshape(x2.shape[0], -1)
    rows, hidden = int(x2.shape[0]), int(x2.shape[1])
    _check_conv_geometry(hidden, group=group, width=width, taps=taps, side=side)
    base = base.contiguous()
    if out is None:
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=x.device)
    out2 = out.reshape(rows, hidden)
    if rows == 0:
        return out
    if not x2.is_cuda:
        base_f = base.reshape(2, taps, hidden)[side].to(torch.bfloat16)
        groups = hidden // group
        delta_side = d2.reshape(rows, 2, taps, groups)[:, side]
        out_acc = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=x.device)
        row_idx = torch.arange(rows, device=x.device)
        in_blk = row_idx % width
        for tap in range(taps):
            valid_row = (in_blk >= tap)[:, None]
            src_idx = (row_idx - tap).clamp_min(0)
            x_tap = torch.where(valid_row, x2[src_idx], torch.zeros_like(x2))
            d_tap = delta_side[:, tap, :].repeat_interleave(group, dim=-1).to(torch.bfloat16)
            coeff = (base_f[tap][None, :] + d_tap).to(torch.bfloat16)
            prod = (coeff * x_tap).to(torch.bfloat16)
            out_acc = prod if tap == 0 else (out_acc + prod).to(torch.bfloat16)
        out2.copy_(out_acc)
        return out
    block_h = 256
    _grouped_conv_2d_kernel[(rows, triton.cdiv(hidden, block_h))](
        x2,
        d2,
        base,
        out2,
        H=hidden,
        GROUP=group,
        WIDTH=width,
        TAPS=taps,
        XS=x2.stride(0),
        DS=d2.stride(0),
        YS=out2.stride(0),
        SIDE=side,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


def grouped_conv_residual_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    group: int,
    width: int,
    taps: int,
    side: int,
    eps: float,
    out_residual: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fused post-sublayer grouped conv + residual add + Qwen3RMSNorm (with optional index gather)."""
    x2 = x.reshape(-1, x.shape[-1])
    d2 = delta.reshape(x2.shape[0], -1)
    r2 = residual.reshape(x2.shape[0], x2.shape[1])
    rows, hidden = int(x2.shape[0]), int(x2.shape[1])
    _check_conv_geometry(hidden, group=group, width=width, taps=taps, side=side)
    base = base.contiguous()
    n_out = int(indices.numel()) if indices is not None else rows
    if out_norm is None:
        out_norm = torch.empty((n_out, hidden), dtype=torch.bfloat16, device=x.device)
    if indices is None and out_residual is None:
        out_residual = torch.empty((rows, hidden), dtype=torch.bfloat16, device=x.device)
    if n_out == 0:
        return out_residual, out_norm
    if not x2.is_cuda:
        conv_y = grouped_conv_2d(x2, d2, base, group=group, width=width, taps=taps, side=side)
        updated = (r2.to(torch.bfloat16) + conv_y).to(torch.bfloat16)
        if indices is None and out_residual is not None:
            out_residual.reshape(rows, hidden).copy_(updated)
        qwen3_rmsnorm(updated, norm_weight, eps, out=out_norm, indices=indices)
        return out_residual, out_norm
    if hidden > _MAX_FUSED_NORM_HIDDEN:
        raise ValueError(f"grouped_conv_residual_norm hidden={hidden} exceeds {_MAX_FUSED_NORM_HIDDEN}")
    block_h, num_warps = _row_norm_launch_config(hidden)
    idx_arg = x2 if indices is None else indices.contiguous()
    or_arg = out_norm if (indices is not None or out_residual is None) else out_residual.reshape(rows, hidden)
    on2 = out_norm.reshape(n_out, hidden)
    _grouped_conv_residual_norm_kernel[(n_out,)](
        x2,
        d2,
        base,
        r2,
        norm_weight,
        idx_arg,
        or_arg,
        on2,
        rows,
        H=hidden,
        GROUP=group,
        WIDTH=width,
        TAPS=taps,
        XS=x2.stride(0),
        DS=d2.stride(0),
        RS=r2.stride(0),
        ORS=or_arg.stride(0),
        ONS=on2.stride(0),
        SIDE=side,
        EPS=float(eps),
        BLOCK_H=block_h,
        INDEXED=indices is not None,
        num_warps=num_warps,
    )
    return out_residual, out_norm


# ---------------------------------------------------------------------------
# 3. Draft Weighted Q/K Qwen3RMSNorm + NeoX RoPE & Context Ring Scatter
# ---------------------------------------------------------------------------


@triton.jit
def _draft_qk_norm_rope_kernel(
    QIn,
    KIn,
    QW,
    KW,
    Cos,
    Sin,
    QOut,
    KOut,
    qi_s0,
    ki_s0,
    qo_s0,
    ko_s0,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    EPS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    is_q = head < NUM_Q
    offs0 = tl.arange(0, HALF_DIM)
    offs1 = offs0 + HALF_DIM
    if is_q:
        base = tok * qi_s0 + head.to(tl.int64) * HEAD_DIM
        x0 = tl.load(QIn + base + offs0).to(tl.float32)
        x1 = tl.load(QIn + base + offs1).to(tl.float32)
        w0 = tl.load(QW + offs0).to(tl.float32)
        w1 = tl.load(QW + offs1).to(tl.float32)
    else:
        kv_h = head - NUM_Q
        base = tok * ki_s0 + kv_h.to(tl.int64) * HEAD_DIM
        x0 = tl.load(KIn + base + offs0).to(tl.float32)
        x1 = tl.load(KIn + base + offs1).to(tl.float32)
        w0 = tl.load(KW + offs0).to(tl.float32)
        w1 = tl.load(KW + offs1).to(tl.float32)

    ssq = tl.sum(x0 * x0 + x1 * x1, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(ssq, float(HEAD_DIM)) + EPS)
    n0 = _round_bf16(w0 * _round_bf16(x0 * inv).to(tl.float32)).to(tl.float32)
    n1 = _round_bf16(w1 * _round_bf16(x1 * inv).to(tl.float32)).to(tl.float32)

    c = tl.load(Cos + tok * HALF_DIM + offs0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Sin + tok * HALF_DIM + offs0).to(tl.bfloat16).to(tl.float32)
    r0 = _round_bf16(n0 * c - n1 * s)
    r1 = _round_bf16(n1 * c + n0 * s)

    if is_q:
        obase = tok * qo_s0 + head.to(tl.int64) * HEAD_DIM
        tl.store(QOut + obase + offs0, r0)
        tl.store(QOut + obase + offs1, r1)
    else:
        kv_h = head - NUM_Q
        obase = tok * ko_s0 + kv_h.to(tl.int64) * HEAD_DIM
        tl.store(KOut + obase + offs0, r0)
        tl.store(KOut + obase + offs1, r1)


def fused_draft_qk_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted Qwen3 Q/K RMSNorm + NeoX RoPE for DFlash2 draft attention."""
    tokens = int(q_in.shape[0])
    _check_head_dim(head_dim, "fused_draft_qk_norm_rope")
    if tokens == 0:
        return q_out, k_out
    cos = cos.contiguous()
    sin = sin.contiguous()
    if not q_in.is_cuda:
        q3 = q_in.reshape(tokens, num_q_heads, head_dim)
        k3 = k_in.reshape(tokens, num_kv_heads, head_dim)
        qf = q3.float()
        qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16)
        qn = (qn.float() * q_norm_w.float()).to(torch.bfloat16)
        kf = k3.float()
        kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16)
        kn = (kn.float() * k_norm_w.float()).to(torch.bfloat16)
        half = head_dim // 2
        c = cos.to(torch.bfloat16).float()[:, None, :]
        s = sin.to(torch.bfloat16).float()[:, None, :]
        qnf, knf = qn.float(), kn.float()
        q_out.reshape(tokens, num_q_heads, head_dim).copy_(
            torch.cat((qnf[..., :half] * c - qnf[..., half:] * s, qnf[..., half:] * c + qnf[..., :half] * s), dim=-1).to(
                torch.bfloat16
            )
        )
        k_out.reshape(tokens, num_kv_heads, head_dim).copy_(
            torch.cat((knf[..., :half] * c - knf[..., half:] * s, knf[..., half:] * c + knf[..., :half] * s), dim=-1).to(
                torch.bfloat16
            )
        )
        return q_out, k_out

    _draft_qk_norm_rope_kernel[(tokens, num_q_heads + num_kv_heads)](
        q_in,
        k_in,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        q_out,
        k_out,
        q_in.stride(0),
        k_in.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        NUM_Q=num_q_heads,
        NUM_KV=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        EPS=float(eps),
        num_warps=4,
    )
    return q_out, k_out


@triton.jit
def _context_kv_norm_rope_scatter_kernel(
    KIn,
    VIn,
    KW,
    Cos,
    Sin,
    KRing,
    VRing,
    Slots,
    ki_s0,
    vi_s0,
    kr_s0,
    kr_s1,
    kr_s2,
    vr_s0,
    vr_s1,
    vr_s2,
    RING_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    EPS: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + tok).to(tl.int64)
    if slot < 0:
        return
    offs0 = tl.arange(0, HALF_DIM)
    offs1 = offs0 + HALF_DIM
    kbase = tok * ki_s0 + head * HEAD_DIM
    vbase = tok * vi_s0 + head * HEAD_DIM

    x0 = tl.load(KIn + kbase + offs0).to(tl.float32)
    x1 = tl.load(KIn + kbase + offs1).to(tl.float32)
    w0 = tl.load(KW + offs0).to(tl.float32)
    w1 = tl.load(KW + offs1).to(tl.float32)
    ssq = tl.sum(x0 * x0 + x1 * x1, axis=0)
    inv = libdevice.rsqrt(tl.div_rn(ssq, float(HEAD_DIM)) + EPS)
    n0 = _round_bf16(w0 * _round_bf16(x0 * inv).to(tl.float32)).to(tl.float32)
    n1 = _round_bf16(w1 * _round_bf16(x1 * inv).to(tl.float32)).to(tl.float32)

    c = tl.load(Cos + tok * HALF_DIM + offs0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Sin + tok * HALF_DIM + offs0).to(tl.bfloat16).to(tl.float32)
    r0 = _round_bf16(n0 * c - n1 * s).to(tl.float32)
    r1 = _round_bf16(n1 * c + n0 * s).to(tl.float32)

    v0 = tl.load(VIn + vbase + offs0).to(tl.float32)
    v1 = tl.load(VIn + vbase + offs1).to(tl.float32)

    row_id = slot // RING_SIZE
    ring_pos = slot % RING_SIZE
    kdst = row_id * kr_s0 + ring_pos * kr_s1 + head * kr_s2
    vdst = row_id * vr_s0 + ring_pos * vr_s1 + head * vr_s2
    if IS_FP8:
        tl.store(KRing + kdst + offs0, _fp32_to_e4m3fn_u8(r0))
        tl.store(KRing + kdst + offs1, _fp32_to_e4m3fn_u8(r1))
        tl.store(VRing + vdst + offs0, _fp32_to_e4m3fn_u8(v0))
        tl.store(VRing + vdst + offs1, _fp32_to_e4m3fn_u8(v1))
    else:
        tl.store(KRing + kdst + offs0, r0.to(tl.bfloat16))
        tl.store(KRing + kdst + offs1, r1.to(tl.bfloat16))
        tl.store(VRing + vdst + offs0, v0.to(tl.bfloat16))
        tl.store(VRing + vdst + offs1, v1.to(tl.bfloat16))


def fused_context_kv_norm_rope_scatter(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    slots: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    ring_size: int = 2048,
) -> None:
    """Apply Qwen3 k_norm + NeoX RoPE and scatter context K/V into circular FP8 or BF16 draft rings."""
    tokens = int(k_in.shape[0])
    _check_head_dim(head_dim, "fused_context_kv_norm_rope_scatter")
    if k_ring.dtype != v_ring.dtype:
        raise ValueError(f"k_ring/v_ring dtype mismatch: {k_ring.dtype} vs {v_ring.dtype}")
    is_fp8 = _check_cache_dtype(k_ring.dtype, "fused_context_kv_norm_rope_scatter")
    if tokens == 0:
        return
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slots must be int32/int64, got {slots.dtype}")
    cos = cos.contiguous()
    sin = sin.contiguous()
    if not k_in.is_cuda:
        k3 = k_in.reshape(tokens, num_kv_heads, head_dim)
        v3 = v_in.reshape(tokens, num_kv_heads, head_dim)
        kf = k3.float()
        kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16)
        kn = (kn.float() * k_norm_w.float()).to(torch.bfloat16)
        half = head_dim // 2
        c = cos.to(torch.bfloat16).float()[:, None, :]
        s = sin.to(torch.bfloat16).float()[:, None, :]
        knf = kn.float()
        kr = torch.cat(
            (knf[..., :half] * c - knf[..., half:] * s, knf[..., half:] * c + knf[..., :half] * s), dim=-1
        ).to(torch.bfloat16)
        for t in range(tokens):
            sl = int(slots[t].item())
            if sl < 0:
                continue
            r, p = divmod(sl, ring_size)
            kv_val = kr[t].float().clamp(-448.0, 448.0).to(k_ring.dtype) if is_fp8 else kr[t].to(k_ring.dtype)
            vv_val = v3[t].float().clamp(-448.0, 448.0).to(v_ring.dtype) if is_fp8 else v3[t].to(v_ring.dtype)
            k_ring[r, p].copy_(kv_val)
            v_ring[r, p].copy_(vv_val)
        return

    kr_arg = k_ring.view(torch.uint8) if is_fp8 else k_ring
    vr_arg = v_ring.view(torch.uint8) if is_fp8 else v_ring
    _context_kv_norm_rope_scatter_kernel[(tokens, num_kv_heads)](
        k_in,
        v_in,
        k_norm_w,
        cos,
        sin,
        kr_arg,
        vr_arg,
        slots,
        k_in.stride(0),
        v_in.stride(0),
        kr_arg.stride(0),
        kr_arg.stride(1),
        kr_arg.stride(2),
        vr_arg.stride(0),
        vr_arg.stride(1),
        vr_arg.stride(2),
        RING_SIZE=ring_size,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        EPS=float(eps),
        IS_FP8=is_fp8,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 4. Zero-Allocation SWA Staging (History + Current Block) & Verify Commit
# ---------------------------------------------------------------------------


@triton.jit
def _stage_history_kernel(
    RingK,
    RingV,
    StateRows,
    HistStarts,
    DstK,
    DstV,
    rk_s0,
    rk_s1,
    rk_s2,
    rv_s0,
    rv_s1,
    rv_s2,
    dk_s0,
    dk_s1,
    dk_s2,
    dv_s0,
    dv_s1,
    dv_s2,
    RING_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_ROW: tl.constexpr,
    NUM_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    pos_idx = tl.program_id(1).to(tl.int64)
    hist_start = tl.load(HistStarts + req).to(tl.int64)
    hist_len = tl.minimum(tl.maximum(hist_start, 0), RING_SIZE)
    if pos_idx >= hist_len:
        return
    state_row = tl.load(StateRows + req).to(tl.int64)
    if state_row < 0:
        return
    src_abs = hist_start - hist_len + pos_idx
    src_ring = src_abs % RING_SIZE
    dst_page = req * PAGES_PER_ROW + (pos_idx // PAGE_SIZE)
    dst_off = pos_idx % PAGE_SIZE
    offs = tl.arange(0, HEAD_DIM)
    for h in tl.static_range(NUM_KV):
        k_val = tl.load(RingK + state_row * rk_s0 + src_ring * rk_s1 + h * rk_s2 + offs)
        v_val = tl.load(RingV + state_row * rv_s0 + src_ring * rv_s1 + h * rv_s2 + offs)
        if IS_FP8:
            # Canonicalize negative FP8 NaN (0xFF -> 0x7F) on raw byte copies.
            k_val = tl.where(k_val == 0xFF, 0x7F, k_val)
            v_val = tl.where(v_val == 0xFF, 0x7F, v_val)
        tl.store(DstK + dst_page * dk_s0 + dst_off * dk_s1 + h * dk_s2 + offs, k_val)
        tl.store(DstV + dst_page * dv_s0 + dst_off * dv_s1 + h * dv_s2 + offs, v_val)


@triton.jit
def _stage_current_kernel(
    CurK,
    CurV,
    HistStarts,
    TokReqIds,
    TokOffsets,
    DstK,
    DstV,
    ck_s0,
    ck_s1,
    cv_s0,
    cv_s1,
    dk_s0,
    dk_s1,
    dk_s2,
    dv_s0,
    dv_s1,
    dv_s2,
    RING_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_ROW: tl.constexpr,
    NUM_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    req = tl.load(TokReqIds + tok).to(tl.int64)
    off = tl.load(TokOffsets + tok).to(tl.int64)
    if req < 0 or off < 0:
        return
    hist_start = tl.load(HistStarts + req).to(tl.int64)
    hist_len = tl.minimum(tl.maximum(hist_start, 0), RING_SIZE)
    dst_pos = hist_len + off
    dst_page = req * PAGES_PER_ROW + (dst_pos // PAGE_SIZE)
    dst_off = dst_pos % PAGE_SIZE
    offs = tl.arange(0, HEAD_DIM)
    for h in tl.static_range(NUM_KV):
        k_f = tl.load(CurK + tok * ck_s0 + h * ck_s1 + offs).to(tl.float32)
        v_f = tl.load(CurV + tok * cv_s0 + h * cv_s1 + offs).to(tl.float32)
        if IS_FP8:
            tl.store(DstK + dst_page * dk_s0 + dst_off * dk_s1 + h * dk_s2 + offs, _fp32_to_e4m3fn_u8(k_f))
            tl.store(DstV + dst_page * dv_s0 + dst_off * dv_s1 + h * dv_s2 + offs, _fp32_to_e4m3fn_u8(v_f))
        else:
            tl.store(DstK + dst_page * dk_s0 + dst_off * dk_s1 + h * dk_s2 + offs, k_f.to(tl.bfloat16))
            tl.store(DstV + dst_page * dv_s0 + dst_off * dv_s1 + h * dv_s2 + offs, v_f.to(tl.bfloat16))


def triton_stage_windows_fp8(
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    state_rows: torch.Tensor,
    history_starts: torch.Tensor,
    token_req_ids: torch.Tensor,
    token_offsets: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    *,
    ring_size: int = 2048,
    page_size: int = 128,
    pages_per_row: int = 17,
) -> None:
    """Stage circular SWA history + current block K/V into contiguous linear paged scratch."""
    batch = int(state_rows.numel())
    tokens = int(cur_k.shape[0])
    num_kv = int(ring_k.shape[2])
    head_dim = int(ring_k.shape[3])
    _check_head_dim(head_dim, "triton_stage_windows_fp8")
    if dst_k.dtype != dst_v.dtype or ring_k.dtype != dst_k.dtype or ring_v.dtype != dst_v.dtype:
        raise ValueError("ring and staged K/V caches must share one dtype")
    is_fp8 = _check_cache_dtype(dst_k.dtype, "triton_stage_windows_fp8")
    if batch == 0 or tokens == 0:
        return
    ck = cur_k.reshape(tokens, num_kv, head_dim)
    cv = cur_v.reshape(tokens, num_kv, head_dim)
    if not ring_k.is_cuda:
        for req in range(batch):
            sr = int(state_rows[req].item())
            if sr < 0:
                continue
            hs = max(0, int(history_starts[req].item()))
            hlen = min(hs, ring_size)
            for p in range(hlen):
                src_pos = (hs - hlen + p) % ring_size
                pg = req * pages_per_row + (p // page_size)
                off = p % page_size
                dst_k[pg, off].copy_(ring_k[sr, src_pos])
                dst_v[pg, off].copy_(ring_v[sr, src_pos])
        for tok in range(tokens):
            req = int(token_req_ids[tok].item())
            off = int(token_offsets[tok].item())
            if req < 0 or off < 0:
                continue
            hs = max(0, int(history_starts[req].item()))
            dpos = min(hs, ring_size) + off
            pg = req * pages_per_row + (dpos // page_size)
            doff = dpos % page_size
            kv = ck[tok].float().clamp(-448.0, 448.0).to(dst_k.dtype) if is_fp8 else ck[tok].to(dst_k.dtype)
            vv = cv[tok].float().clamp(-448.0, 448.0).to(dst_v.dtype) if is_fp8 else cv[tok].to(dst_v.dtype)
            dst_k[pg, doff].copy_(kv)
            dst_v[pg, doff].copy_(vv)
        return

    rk_arg = ring_k.view(torch.uint8) if is_fp8 else ring_k
    rv_arg = ring_v.view(torch.uint8) if is_fp8 else ring_v
    dk_arg = dst_k.view(torch.uint8) if is_fp8 else dst_k
    dv_arg = dst_v.view(torch.uint8) if is_fp8 else dst_v
    _stage_history_kernel[(batch, ring_size)](
        rk_arg,
        rv_arg,
        state_rows,
        history_starts,
        dk_arg,
        dv_arg,
        rk_arg.stride(0),
        rk_arg.stride(1),
        rk_arg.stride(2),
        rv_arg.stride(0),
        rv_arg.stride(1),
        rv_arg.stride(2),
        dk_arg.stride(0),
        dk_arg.stride(1),
        dk_arg.stride(2),
        dv_arg.stride(0),
        dv_arg.stride(1),
        dv_arg.stride(2),
        RING_SIZE=ring_size,
        PAGE_SIZE=page_size,
        PAGES_PER_ROW=pages_per_row,
        NUM_KV=num_kv,
        HEAD_DIM=head_dim,
        IS_FP8=is_fp8,
        num_warps=4,
    )
    _stage_current_kernel[(tokens,)](
        ck,
        cv,
        history_starts,
        token_req_ids,
        token_offsets,
        dk_arg,
        dv_arg,
        ck.stride(0),
        ck.stride(1),
        cv.stride(0),
        cv.stride(1),
        dk_arg.stride(0),
        dk_arg.stride(1),
        dk_arg.stride(2),
        dv_arg.stride(0),
        dv_arg.stride(1),
        dv_arg.stride(2),
        RING_SIZE=ring_size,
        PAGE_SIZE=page_size,
        PAGES_PER_ROW=pages_per_row,
        NUM_KV=num_kv,
        HEAD_DIM=head_dim,
        IS_FP8=is_fp8,
        num_warps=4,
    )


@triton.jit
def _commit_swa_verify_kernel(
    CurK,
    CurV,
    RingK,
    RingV,
    StateRows,
    BasePos,
    Counts,
    TokReqIds,
    TokOffsets,
    ck_s0,
    ck_s1,
    cv_s0,
    cv_s1,
    rk_s0,
    rk_s1,
    rk_s2,
    rv_s0,
    rv_s1,
    rv_s2,
    RING_SIZE: tl.constexpr,
    NUM_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    req = tl.load(TokReqIds + tok).to(tl.int64)
    off = tl.load(TokOffsets + tok).to(tl.int64)
    if req < 0 or off < 0:
        return
    cnt = tl.load(Counts + req).to(tl.int64)
    if off >= cnt:
        return
    state_row = tl.load(StateRows + req).to(tl.int64)
    if state_row < 0:
        return
    base_pos = tl.load(BasePos + req).to(tl.int64)
    if base_pos < 0:
        return
    ring_pos = (base_pos + off) % RING_SIZE
    offs = tl.arange(0, HEAD_DIM)
    for h in tl.static_range(NUM_KV):
        k_f = tl.load(CurK + tok * ck_s0 + h * ck_s1 + offs).to(tl.float32)
        v_f = tl.load(CurV + tok * cv_s0 + h * cv_s1 + offs).to(tl.float32)
        if IS_FP8:
            tl.store(RingK + state_row * rk_s0 + ring_pos * rk_s1 + h * rk_s2 + offs, _fp32_to_e4m3fn_u8(k_f))
            tl.store(RingV + state_row * rv_s0 + ring_pos * rv_s1 + h * rv_s2 + offs, _fp32_to_e4m3fn_u8(v_f))
        else:
            tl.store(RingK + state_row * rk_s0 + ring_pos * rk_s1 + h * rk_s2 + offs, k_f.to(tl.bfloat16))
            tl.store(RingV + state_row * rv_s0 + ring_pos * rv_s1 + h * rv_s2 + offs, v_f.to(tl.bfloat16))


def triton_commit_swa_verify(
    cur_k: torch.Tensor,
    cur_v: torch.Tensor,
    ring_k: torch.Tensor,
    ring_v: torch.Tensor,
    state_rows: torch.Tensor,
    base_positions: torch.Tensor,
    accepted_counts: torch.Tensor,
    token_req_ids: torch.Tensor,
    token_offsets: torch.Tensor,
    *,
    ring_size: int = 2048,
) -> None:
    """Scatter accepted speculative tokens (``0 <= offset < accepted_counts[req]``) into a circular SWA ring."""
    tokens = int(cur_k.shape[0])
    num_kv = int(ring_k.shape[2])
    head_dim = int(ring_k.shape[3])
    _check_head_dim(head_dim, "triton_commit_swa_verify")
    if ring_k.dtype != ring_v.dtype:
        raise ValueError(f"ring_k/ring_v dtype mismatch: {ring_k.dtype} vs {ring_v.dtype}")
    is_fp8 = _check_cache_dtype(ring_k.dtype, "triton_commit_swa_verify")
    if tokens == 0:
        return
    ck = cur_k.reshape(tokens, num_kv, head_dim)
    cv = cur_v.reshape(tokens, num_kv, head_dim)
    if not ring_k.is_cuda:
        for tok in range(tokens):
            req = int(token_req_ids[tok].item())
            off = int(token_offsets[tok].item())
            if req < 0 or off < 0 or off >= int(accepted_counts[req].item()):
                continue
            sr = int(state_rows[req].item())
            bp = int(base_positions[req].item())
            if sr < 0 or bp < 0:
                continue
            rpos = (bp + off) % ring_size
            kv = ck[tok].float().clamp(-448.0, 448.0).to(ring_k.dtype) if is_fp8 else ck[tok].to(ring_k.dtype)
            vv = cv[tok].float().clamp(-448.0, 448.0).to(ring_v.dtype) if is_fp8 else cv[tok].to(ring_v.dtype)
            ring_k[sr, rpos].copy_(kv)
            ring_v[sr, rpos].copy_(vv)
        return

    rk_arg = ring_k.view(torch.uint8) if is_fp8 else ring_k
    rv_arg = ring_v.view(torch.uint8) if is_fp8 else ring_v
    _commit_swa_verify_kernel[(tokens,)](
        ck,
        cv,
        rk_arg,
        rv_arg,
        state_rows,
        base_positions,
        accepted_counts,
        token_req_ids,
        token_offsets,
        ck.stride(0),
        ck.stride(1),
        cv.stride(0),
        cv.stride(1),
        rk_arg.stride(0),
        rk_arg.stride(1),
        rk_arg.stride(2),
        rv_arg.stride(0),
        rv_arg.stride(1),
        rv_arg.stride(2),
        RING_SIZE=ring_size,
        NUM_KV=num_kv,
        HEAD_DIM=head_dim,
        IS_FP8=is_fp8,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 5. Fast Top-K Shortlist Extraction over Unsoftcapped Draft Logits
# ---------------------------------------------------------------------------


def shortlist_topk(
    logits: torch.Tensor,
    *,
    k: int = 16,
    valid_vocab: int | None = None,
    out_values: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-row top-``k`` values (FP32) and token IDs (Int64) from draft logits."""
    vocab = int(logits.shape[1])
    eff_vocab = vocab if valid_vocab is None else min(vocab, int(valid_vocab))
    sliced = logits[:, :eff_vocab]
    vals_raw, idx = torch.topk(sliced, k=k, dim=-1, largest=True, sorted=True)
    vals = vals_raw.float()
    if out_values is not None:
        out_values.copy_(vals)
        vals = out_values
    if out_indices is not None:
        out_indices.copy_(idx)
        idx = out_indices
    return vals, idx


__all__ = [
    "fused_context_kv_norm_rope_scatter",
    "fused_draft_qk_norm_rope",
    "grouped_conv_2d",
    "grouped_conv_residual_norm",
    "qwen3_rmsnorm",
    "shortlist_topk",
    "triton_commit_swa_verify",
    "triton_stage_windows_fp8",
]
