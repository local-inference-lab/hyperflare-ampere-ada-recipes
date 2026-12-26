# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused BF16 Triton wide-residual stream kernels for Mistral 5 on Ampere and Ada.

Implements Mistral 5's 3-stream static-logit wide residual architecture
(``num_residuals=3``, ``wide_embedding=False``, ``max_forget=0.1``) with
single-pass stream updates and dual pre-mixer/shortcut reads with RMSNorm.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _expand_embedding_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    out_stream_stride,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        tl.store(base + s * out_stream_stride + cols, x, mask=mask)


@triton.jit
def _write_stream_kernel(
    streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    out_ptr,
    streams_row_stride,
    streams_stream_stride,
    update_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out_stream_stride,
    max_forget,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if EXTRA_UPDATE:
        update += tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    in_base = streams_ptr + row * streams_row_stride
    out_base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        r = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
        ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
        write = tl.sigmoid(w_logit) * 2.0
        retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
        updated = tl.fma(update, write, r.to(tl.float32) * retention).to(r.dtype)
        tl.store(out_base + s * out_stream_stride + cols, updated, mask=mask)


@triton.jit
def _rms_norm_and_store(
    mix,
    weight_ptr,
    out_ptr,
    row,
    cols,
    mask,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    # Round stream mixture to weight dtype before RMSNorm to match norm(read(streams)).
    x = mix.to(w.dtype).to(tl.float32)
    variance = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32))
    out = (x * libdevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _wide_write_read_rms_norm_kernel(
    streams_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    new_streams_ptr,
    num_tokens,
    streams_row_stride,
    streams_stream_stride,
    new_streams_row_stride,
    new_streams_stream_stride,
    out1_row_stride,
    out2_row_stride,
    update_row_stride,
    extra_update_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    READ2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    in_base = streams_ptr + row * streams_row_stride
    out_base = new_streams_ptr + row * new_streams_row_stride

    if WRITE:
        update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        if WRITE:
            w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
            ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
            write = tl.sigmoid(w_logit) * 2.0
            retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(out_base + s * new_streams_stream_stride + cols, x, mask=mask)
        logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
        factor1 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1))
        mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2))
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)

    _rms_norm_and_store(
        mix1,
        weight1_ptr,
        out1_ptr,
        row,
        cols,
        mask,
        out1_row_stride,
        eps1,
        HIDDEN_SIZE,
    )
    if READ2:
        _rms_norm_and_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            row,
            cols,
            mask,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
        )


def _validate_streams(streams: torch.Tensor) -> tuple[int, int, int, int, int]:
    """Validate ``[T, S, H]`` residual streams and return ``(T, S, H, row_stride, stream_stride)``."""
    if streams.ndim != 3:
        raise ValueError(f"Wide residual streams must have shape [T, S, H], got {tuple(streams.shape)}")
    if streams.stride(2) != 1:
        raise ValueError(f"Wide residual streams must be contiguous in hidden dim, got stride {streams.stride()}")
    tokens, num_streams, hidden = (int(d) for d in streams.shape)
    return tokens, num_streams, hidden, int(streams.stride(0)), int(streams.stride(1))


def _num_warps_for_block(block_size: int, tokens: int = 1) -> int:
    if block_size >= 4096 and tokens >= 1024:
        return 32
    return min(max(block_size // 256, 4), 16)


def expand_embedding(
    x: torch.Tensor,
    num_streams: int = 3,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Broadcast token embeddings ``[T, H]`` into ``[T, num_streams, H]`` residual streams."""
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError(
            f"expand_embedding requires [T, H] row-contiguous input, got {tuple(x.shape)} stride={x.stride()}"
        )
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=x.dtype, device=x.device)
    else:
        if (
            out.shape != (tokens, num_streams, hidden)
            or out.dtype != x.dtype
            or out.device != x.device
            or out.stride(2) != 1
        ):
            raise ValueError(
                "expand_embedding output must match [T, num_streams, H], dtype, device, and unit last stride"
            )
    if tokens == 0:
        return out
    if not x.is_cuda:
        out.copy_(x.unsqueeze(1).expand(tokens, num_streams, hidden))
        return out
    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps_for_block(block_size, tokens),
    )
    args = (x, out, x.stride(0), out.stride(0), out.stride(1))
    if torch.compiler.is_compiling():
        launch_triton(_expand_embedding_kernel, None, args, grid, **options)
    else:
        _expand_embedding_kernel[grid](*args, **options)
    return out


def write_stream(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update wide residual streams: ``R_s <- (1 - max_forget * sigmoid(-rho_s)) * R_s + 2 * sigmoid(w_s) * u``."""
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    if update.shape != (tokens, hidden) or update.stride(1) != 1:
        raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1, got {tuple(update.shape)}")
    if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
        raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
    if write_logit.shape != (num_streams,) or retention_logit.shape != (num_streams,):
        raise ValueError(f"write_logit and retention_logit must have shape {(num_streams,)}")
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
    else:
        if out.shape != streams.shape or out.dtype != streams.dtype or out.device != streams.device or out.stride(2) != 1:
            raise ValueError("write_stream output must match streams geometry, dtype, device, and unit last stride")
    if tokens == 0:
        return out
    if not streams.is_cuda:
        u = update.float()
        if extra_update is not None:
            u = u + extra_update.float()
        write = (2.0 * torch.sigmoid(write_logit.float())).view(1, num_streams, 1)
        retention = (1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())).view(1, num_streams, 1)
        out.copy_((streams.float() * retention + u.unsqueeze(1) * write).to(streams.dtype))
        return out

    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    args = (
        streams,
        update,
        update if extra_update is None else extra_update,
        write_logit.contiguous(),
        retention_logit.contiguous(),
        out,
        row_stride,
        stream_stride,
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        out.stride(0),
        out.stride(1),
        float(max_forget),
    )
    if torch.compiler.is_compiling():
        launch_triton(_write_stream_kernel, None, args, grid, **options)
    else:
        _write_stream_kernel[grid](*args, **options)
    return out


def _launch_fused_wide(
    streams: torch.Tensor,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    eps_1: float = 1e-5,
    out_1: torch.Tensor | None = None,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    out_2: torch.Tensor | None = None,
    update: torch.Tensor | None = None,
    extra_update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    max_forget: float = 0.1,
    out_streams: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    write = update is not None
    read2 = read_logit_2 is not None
    if read2 and norm_weight_2 is None:
        raise ValueError("read_logit_2 requires norm_weight_2")
    if write and (write_logit is None or retention_logit is None):
        raise ValueError("write requires write_logit and retention_logit")
    if norm_weight_1.shape != (hidden,) or not norm_weight_1.is_contiguous():
        raise ValueError(f"norm_weight_1 must be contiguous with shape {(hidden,)}")
    if read_logit_1.shape != (num_streams,):
        raise ValueError(f"read_logit_1 must have shape {(num_streams,)}")
    if read2:
        assert norm_weight_2 is not None
        if norm_weight_2.shape != (hidden,) or not norm_weight_2.is_contiguous():
            raise ValueError(f"norm_weight_2 must be contiguous with shape {(hidden,)}")
        if read_logit_2.shape != (num_streams,):
            raise ValueError(f"read_logit_2 must have shape {(num_streams,)}")

    new_streams = streams
    if write:
        assert update is not None
        if update.shape != (tokens, hidden) or update.stride(1) != 1:
            raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1")
        if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
            raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
        new_streams = (
            torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
            if out_streams is None
            else out_streams
        )

    res_out_1 = (
        torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=streams.device)
        if out_1 is None
        else out_1
    )
    res_out_2: torch.Tensor | None = None
    if read2:
        assert norm_weight_2 is not None
        res_out_2 = (
            torch.empty((tokens, hidden), dtype=norm_weight_2.dtype, device=streams.device)
            if out_2 is None
            else out_2
        )

    if tokens == 0:
        return new_streams, res_out_1, res_out_2

    if not streams.is_cuda:
        if write:
            assert update is not None and write_logit is not None and retention_logit is not None
            new_streams = write_stream(
                streams,
                update,
                write_logit,
                retention_logit,
                max_forget=max_forget,
                extra_update=extra_update,
                out=new_streams,
            )

        def _cpu_read_norm(r_logit: torch.Tensor, w: torch.Tensor, eps: float, dst: torch.Tensor) -> None:
            factors = torch.sigmoid(r_logit.float()).to(new_streams.dtype).view(1, num_streams, 1)
            mix = (new_streams * factors).sum(dim=1).to(w.dtype).float()
            inv = torch.rsqrt(mix.square().mean(dim=-1, keepdim=True) + eps)
            dst.copy_((mix * inv * w.float()).to(w.dtype))

        _cpu_read_norm(read_logit_1, norm_weight_1, eps_1, res_out_1)
        if read2 and res_out_2 is not None:
            assert read_logit_2 is not None and norm_weight_2 is not None
            _cpu_read_norm(read_logit_2, norm_weight_2, eps_2, res_out_2)
        return new_streams, res_out_1, res_out_2

    block_size = triton.next_power_of_2(hidden)
    dummy = streams
    rl1 = read_logit_1.contiguous()
    rl2 = rl1 if read_logit_2 is None else read_logit_2.contiguous()
    w2 = norm_weight_1 if norm_weight_2 is None else norm_weight_2
    wl = rl1 if write_logit is None else write_logit.contiguous()
    retl = rl1 if retention_logit is None else retention_logit.contiguous()

    args = (
        streams,
        rl1,
        norm_weight_1,
        res_out_1,
        rl2,
        w2,
        dummy if res_out_2 is None else res_out_2,
        dummy if update is None else update,
        dummy if extra_update is None else extra_update,
        wl,
        retl,
        new_streams,
        tokens,
        row_stride,
        stream_stride,
        new_streams.stride(0),
        new_streams.stride(1),
        res_out_1.stride(0),
        0 if res_out_2 is None else res_out_2.stride(0),
        0 if update is None else update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        float(eps_1),
        float(eps_2),
        float(max_forget) if write else 0.0,
    )
    options = dict(
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden,
        BLOCK_SIZE=block_size,
        READ2=read2,
        WRITE=write,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    grid = (tokens, 1, 1)
    if torch.compiler.is_compiling():
        launch_triton(_wide_write_read_rms_norm_kernel, None, args, grid, **options)
    else:
        _wide_write_read_rms_norm_kernel[grid](*args, **options)
    return new_streams, res_out_1, res_out_2


def read_rms_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read ``sum_s sigmoid(r_s) * R_s`` and apply RMSNorm in BF16."""
    _, out_1, _ = _launch_fused_wide(
        streams,
        read_logit,
        norm_weight,
        eps_1=eps,
        out_1=out,
    )
    return out_1


def readout_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Final ``wide_residual_readout`` + ``norm.weight`` collapse ``[T, 3, H] -> [T, H]`` BF16."""
    return read_rms_norm(
        streams,
        read_logit,
        norm_weight,
        eps=eps,
        out=out,
    )


def write_and_dual_read_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    eps_1: float = 1e-5,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    out_streams: torch.Tensor | None = None,
    out_1: torch.Tensor | None = None,
    out_2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused stream write plus one or two ``read + RMSNorm`` passes in BF16.

    For Shortcut MoE blocks, supplies both the mixer input (read 1) and the
    shortcut routed-MoE input (read 2) in a single pass over the 3-stream
    residual tensor. Passing ``update=None`` performs a pure dual read without
    modifying streams.

    Returns ``(new_streams, out_1, out_2 | None)``.
    """
    return _launch_fused_wide(
        streams,
        read_logit_1,
        norm_weight_1,
        eps_1=eps_1,
        out_1=out_1,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=eps_2,
        out_2=out_2,
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=max_forget,
        out_streams=out_streams,
    )


class PreparedWideWriteDualRead:
    """Prepared Triton wrapper for fixed-capacity CUDA graph capture of BF16 wide-residual transitions."""

    def __init__(
        self,
        streams: torch.Tensor,
        read_logit_1: torch.Tensor,
        norm_weight_1: torch.Tensor,
        *,
        update: torch.Tensor | None = None,
        extra_update: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        max_forget: float = 0.1,
        eps_1: float = 1e-5,
        read_logit_2: torch.Tensor | None = None,
        norm_weight_2: torch.Tensor | None = None,
        eps_2: float = 1e-5,
    ) -> None:
        tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
        if read_logit_2 is not None and norm_weight_2 is None:
            raise ValueError("read_logit_2 requires norm_weight_2")
        if update is not None and (write_logit is None or retention_logit is None):
            raise ValueError("update requires write_logit and retention_logit")

        self.tokens = tokens
        self.num_streams = num_streams
        self.hidden = hidden
        self.write = update is not None
        self.extra_update = extra_update is not None
        self.read2 = read_logit_2 is not None
        self.max_forget = float(max_forget)
        self.eps_1 = float(eps_1)
        self.eps_2 = float(eps_2)

        self.read_logit_1 = read_logit_1.contiguous()
        self.norm_weight_1 = norm_weight_1.contiguous()
        self.read_logit_2 = self.read_logit_1 if read_logit_2 is None else read_logit_2.contiguous()
        self.norm_weight_2 = self.norm_weight_1 if norm_weight_2 is None else norm_weight_2.contiguous()
        self.write_logit = self.read_logit_1 if write_logit is None else write_logit.contiguous()
        self.retention_logit = self.read_logit_1 if retention_logit is None else retention_logit.contiguous()

        block_size = triton.next_power_of_2(hidden)
        self.grid = (tokens, 1, 1)
        self.options = dict(
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden,
            BLOCK_SIZE=block_size,
            READ2=self.read2,
            WRITE=self.write,
            EXTRA_UPDATE=self.extra_update,
            num_warps=_num_warps_for_block(block_size, tokens),
            enable_fp_fusion=False,
        )

        # Warm up specialization with declaration-shaped temporary views.
        dev = streams.device
        out1 = torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=dev)
        out2 = torch.empty((tokens, hidden), dtype=self.norm_weight_2.dtype, device=dev) if self.read2 else streams
        upd = streams if update is None else update
        ext = streams if extra_update is None else extra_update
        new_s = torch.empty_like(streams) if self.write else streams
        warm_args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            out1,
            self.read_logit_2,
            self.norm_weight_2,
            out2,
            upd,
            ext,
            self.write_logit,
            self.retention_logit,
            new_s,
            tokens,
            row_stride,
            stream_stride,
            new_s.stride(0),
            new_s.stride(1),
            out1.stride(0),
            out2.stride(0) if self.read2 else 0,
            upd.stride(0) if self.write else 0,
            ext.stride(0) if self.extra_update else 0,
            self.eps_1,
            self.eps_2,
            self.max_forget if self.write else 0.0,
        )
        self.compiled = prepare_triton(_wide_write_read_rms_norm_kernel, warm_args, self.grid, **self.options).compiled

    def __call__(
        self,
        streams: torch.Tensor,
        update: torch.Tensor | None = None,
        *,
        extra_update: torch.Tensor | None = None,
        out_streams: torch.Tensor | None = None,
        out_1: torch.Tensor | None = None,
        out_2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if (update is not None) != self.write:
            raise ValueError("PreparedWideWriteDualRead write mode differs from prepared configuration")
        if (extra_update is not None) != self.extra_update:
            raise ValueError("PreparedWideWriteDualRead extra_update mode differs from prepared configuration")
        dev = streams.device
        new_s = (
            (torch.empty_like(streams) if out_streams is None else out_streams)
            if self.write
            else streams
        )
        res_out_1 = (
            torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_1.dtype, device=dev)
            if out_1 is None
            else out_1
        )
        res_out_2 = (
            (
                torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_2.dtype, device=dev)
                if out_2 is None
                else out_2
            )
            if self.read2
            else None
        )
        args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            res_out_1,
            self.read_logit_2,
            self.norm_weight_2,
            streams if res_out_2 is None else res_out_2,
            streams if update is None else update,
            streams if extra_update is None else extra_update,
            self.write_logit,
            self.retention_logit,
            new_s,
            self.tokens,
            streams.stride(0),
            streams.stride(1),
            new_s.stride(0),
            new_s.stride(1),
            res_out_1.stride(0),
            0 if res_out_2 is None else res_out_2.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            self.eps_1,
            self.eps_2,
            self.max_forget if self.write else 0.0,
        )
        launch_triton(_wide_write_read_rms_norm_kernel, self.compiled, args, self.grid, **self.options)
        return new_s, res_out_1, res_out_2


__all__ = [
    "PreparedWideWriteDualRead",
    "expand_embedding",
    "read_rms_norm",
    "readout_norm",
    "write_and_dual_read_norm",
    "write_stream",
]
