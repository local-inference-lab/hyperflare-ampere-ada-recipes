# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe EXL3 MUL1 linear projections for Ampere (SM80/SM86) and Ada (SM89).

This module stays free of top-level PyTorch, Triton, FlashInfer, Humming,
ExLlamaV3, and CUDA imports so offline recipe declarations, metadata checks,
and planning can import its metadata helpers without a GPU runtime. PyTorch
and ``exllamav3_ext`` are imported lazily inside GPU tensor and execution paths.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ignition.preparation.rebuild_manifest import weight_container

from .capabilities import require_ampere_or_ada

if TYPE_CHECKING:
    import torch

EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
_EXL3_DENSE_BITS_SET = frozenset(EXL3_DENSE_BITS)
_CACHED_EXL3_EXT: Any = None


def is_exl3_quantization(config_or_quant: object) -> bool:
    """Return True when a model config or quantization config declares EXL3 weights."""
    if not isinstance(config_or_quant, Mapping):
        return False
    quant = config_or_quant.get("quantization_config")
    target = quant if isinstance(quant, Mapping) else config_or_quant
    method = target.get("quant_method")
    if isinstance(method, str) and method.strip().lower() == "exl3":
        return True
    fmt = target.get("quant_format")
    return isinstance(fmt, str) and fmt.strip().lower() == "exl3"


def exl3_bits_from_trellis(trellis_shape: Sequence[int]) -> int | float:
    """Derive and validate the EXL3 bits-per-weight from a 3D trellis tensor shape.

    EXL3 packs ``16 * bits`` uint16 words per ``16 x 16`` tile into an ``int16``
    tensor of shape ``(K // 16, padded_N // 16, int(16 * bits))``.
    """
    if len(trellis_shape) != 3:
        raise ValueError(
            f"EXL3 trellis must be 3D [K//16, padded_N//16, 16*bits], got shape {tuple(trellis_shape)}"
        )
    k_tiles, n_tiles, tile_u16 = (int(dim) for dim in trellis_shape)
    if k_tiles <= 0 or n_tiles <= 0 or tile_u16 <= 0:
        raise ValueError(
            f"EXL3 trellis dimensions must be positive, got shape {tuple(trellis_shape)}"
        )
    if tile_u16 % 8 != 0:
        raise ValueError(
            f"EXL3 trellis last dimension must be a multiple of 8, got {tile_u16}"
        )
    raw_bits = tile_u16 / 16
    bits: int | float = int(raw_bits) if raw_bits.is_integer() else raw_bits
    if bits not in _EXL3_DENSE_BITS_SET:
        raise ValueError(
            f"unsupported EXL3 trellis bitrate {bits!r} (tile width {tile_u16}); "
            f"expected one of {EXL3_DENSE_BITS}"
        )
    return bits


def _normalize_exl3_bits(bits: int | float) -> int | float:
    if isinstance(bits, bool) or not isinstance(bits, (int, float)):
        raise ValueError(f"EXL3 bits must be an int or float, got {bits!r}")
    normalized: int | float = int(bits) if float(bits).is_integer() else float(bits)
    if normalized not in _EXL3_DENSE_BITS_SET:
        raise ValueError(
            f"unsupported EXL3 bitrate {bits!r}; expected one of {EXL3_DENSE_BITS}"
        )
    return normalized


def _import_exl3_ext() -> Any:
    """Lazily import ``exllamav3_ext`` on first GPU execution."""
    global _CACHED_EXL3_EXT
    if _CACHED_EXL3_EXT is not None:
        return _CACHED_EXL3_EXT
    try:
        from exllamav3.ext import exllamav3_ext as ext
    except ImportError:
        try:
            import exllamav3_ext as ext
        except ImportError as exc:
            raise ImportError(
                "EXL3 linear execution requires the optional `exllamav3` package "
                "with its compiled `exllamav3_ext` CUDA extension"
            ) from exc
    _CACHED_EXL3_EXT = ext
    return ext


@dataclass(frozen=True)
class EXL3LinearWeight:
    """Validated EXL3 quantized linear checkpoint tensors (trellis, Hadamard signs, codebook).

    Supports both unpadded projections (``padded_out_features == shape_n``) and
    128-column-padded projections such as vocabulary heads where ``svh`` and
    ``trellis`` carry ``padded_out_features >= shape_n``.
    """

    shape_n: int
    shape_k: int
    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    bits: int | float
    mul1: bool = True
    mcg: bool = False
    bias: torch.Tensor | None = None
    torch_dtype: torch.dtype | None = None
    padded_out_features: int | None = None

    def __post_init__(self) -> None:
        import torch

        if type(self.shape_n) is not int or type(self.shape_k) is not int:
            raise ValueError("EXL3LinearWeight shape_n and shape_k must be integers")
        if self.shape_n <= 0 or self.shape_k <= 0:
            raise ValueError(
                f"EXL3LinearWeight shape_n and shape_k must be positive, got ({self.shape_n}, {self.shape_k})"
            )
        if self.shape_k % 16 != 0:
            raise ValueError(f"EXL3LinearWeight shape_k ({self.shape_k}) must be divisible by 16")
        if type(self.mul1) is not bool or type(self.mcg) is not bool:
            raise ValueError("EXL3LinearWeight mul1 and mcg flags must be booleans")
        if self.mul1 and self.mcg:
            raise ValueError("EXL3LinearWeight cannot enable both mul1 and mcg codebooks")

        normalized_bits = _normalize_exl3_bits(self.bits)
        object.__setattr__(self, "bits", normalized_bits)
        if isinstance(normalized_bits, float) and not self.mul1:
            raise ValueError(
                f"EXL3LinearWeight half-integer bitrate {normalized_bits} requires mul1=True"
            )

        resolved_dtype = torch.bfloat16 if self.torch_dtype is None else self.torch_dtype
        if resolved_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"EXL3LinearWeight torch_dtype must be bfloat16 or float16, got {resolved_dtype}"
            )
        object.__setattr__(self, "torch_dtype", resolved_dtype)

        if self.trellis.ndim != 3 or self.trellis.dtype != torch.int16:
            raise ValueError(
                f"EXL3LinearWeight trellis must be 3D int16, got {self.trellis.dtype} {tuple(self.trellis.shape)}"
            )
        trellis_bits = exl3_bits_from_trellis(self.trellis.shape)
        if trellis_bits != normalized_bits:
            raise ValueError(
                f"EXL3LinearWeight bits ({normalized_bits}) does not match trellis bitrate ({trellis_bits})"
            )

        inferred_padded_n = int(self.trellis.shape[1]) * 16
        padded_n = inferred_padded_n if self.padded_out_features is None else int(self.padded_out_features)
        if padded_n < self.shape_n or padded_n % 16 != 0:
            raise ValueError(
                f"EXL3LinearWeight padded_out_features ({padded_n}) must be a multiple of 16 >= shape_n ({self.shape_n})"
            )
        object.__setattr__(self, "padded_out_features", padded_n)

        expected_trellis = (self.shape_k // 16, padded_n // 16, int(round(16 * normalized_bits)))
        if tuple(self.trellis.shape) != expected_trellis:
            raise ValueError(
                f"EXL3LinearWeight trellis expected shape {expected_trellis}, got {tuple(self.trellis.shape)}"
            )
        if self.suh.ndim != 1 or self.suh.dtype != torch.float16 or tuple(self.suh.shape) != (self.shape_k,):
            raise ValueError(
                f"EXL3LinearWeight suh expected float16 ({self.shape_k},), "
                f"got {self.suh.dtype} {tuple(self.suh.shape)}"
            )
        if self.svh.ndim != 1 or self.svh.dtype != torch.float16 or tuple(self.svh.shape) != (padded_n,):
            raise ValueError(
                f"EXL3LinearWeight svh expected float16 ({padded_n},), "
                f"got {self.svh.dtype} {tuple(self.svh.shape)}"
            )
        if self.bias is not None:
            if self.bias.ndim != 1 or int(self.bias.shape[0]) not in (self.shape_n, padded_n):
                raise ValueError(
                    f"EXL3LinearWeight bias expected 1D length {self.shape_n} or {padded_n}, "
                    f"got {tuple(self.bias.shape)}"
                )
            if self.bias.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(
                    f"EXL3LinearWeight bias dtype must be float16 or bfloat16, got {self.bias.dtype}"
                )

    @property
    def in_features(self) -> int:
        return self.shape_k

    @property
    def out_features(self) -> int:
        return self.shape_n


@dataclass(frozen=True)
class Exl3Scratch:
    """Caller-owned FP16 scratch buffers shared sequentially across EXL3 projections."""

    x_fp16: torch.Tensor
    xh_fp16: torch.Tensor
    y_fp16: torch.Tensor

    def __post_init__(self) -> None:
        import torch

        for name, tensor in (("x_fp16", self.x_fp16), ("xh_fp16", self.xh_fp16), ("y_fp16", self.y_fp16)):
            if tensor.dtype != torch.float16:
                raise ValueError(f"Exl3Scratch.{name} must have dtype float16, got {tensor.dtype}")
            if not tensor.is_contiguous():
                raise ValueError(f"Exl3Scratch.{name} must be contiguous")
        if self.x_fp16.device != self.xh_fp16.device or self.x_fp16.device != self.y_fp16.device:
            raise ValueError("Exl3Scratch buffers must reside on the same device")

    @classmethod
    def allocate(
        cls,
        *,
        max_input_elems: int,
        max_output_elems: int,
        device: torch.device | str,
        buffers: Any = None,
    ) -> Exl3Scratch:
        """Allocate contiguous 1D FP16 scratch buffers for EXL3 input, Hadamard, and output storage."""
        import torch

        if max_input_elems <= 0 or max_output_elems <= 0:
            raise ValueError(
                f"Exl3Scratch sizes must be positive, got input={max_input_elems}, output={max_output_elems}"
            )
        if buffers is not None:
            x_fp16 = buffers.zeros((max_input_elems,), torch.float16)
            xh_fp16 = buffers.zeros((max_input_elems,), torch.float16)
            y_fp16 = buffers.zeros((max_output_elems,), torch.float16)
        else:
            x_fp16 = torch.zeros((max_input_elems,), dtype=torch.float16, device=device)
            xh_fp16 = torch.zeros((max_input_elems,), dtype=torch.float16, device=device)
            y_fp16 = torch.zeros((max_output_elems,), dtype=torch.float16, device=device)
        return cls(x_fp16=x_fp16, xh_fp16=xh_fp16, y_fp16=y_fp16)

    def _view(self, buf: torch.Tensor, rows: int, cols: int, name: str) -> torch.Tensor:
        needed = rows * cols
        if buf.numel() < needed:
            raise ValueError(
                f"Exl3Scratch.{name} holds {buf.numel()} elements, smaller than required ({rows}, {cols}) = {needed}"
            )
        return buf.view(-1)[:needed].view(rows, cols)

    def view_x(self, rows: int, cols: int) -> torch.Tensor:
        return self._view(self.x_fp16, rows, cols, "x_fp16")

    def view_xh(self, rows: int, cols: int) -> torch.Tensor:
        return self._view(self.xh_fp16, rows, cols, "xh_fp16")

    def view_y(self, rows: int, cols: int) -> torch.Tensor:
        return self._view(self.y_fp16, rows, cols, "y_fp16")


@weight_container(("trellis", "suh", "svh", "bias"))
class PreparedExl3Linear:
    """CUDA-graph-safe EXL3 MUL1 linear projection for SM80, SM86, and SM89.

    Weight tensors are copied into Ignition persistent storage during
    preparation. Forward execution casts inputs into caller-owned FP16 scratch
    buffers and runs ``exllamav3_ext`` with zero steady-state GPU allocation,
    slicing padded output columns back to ``out_features`` when
    ``padded_out_features > out_features``.
    """

    def __init__(
        self,
        weight: EXL3LinearWeight,
        *,
        device: torch.device | str | None = None,
        scratch: Exl3Scratch | None = None,
        persist: bool = True,
        warmup_tokens: int = 0,
    ) -> None:
        import torch

        if not isinstance(weight, EXL3LinearWeight):
            raise TypeError(f"expected EXL3LinearWeight, got {type(weight).__name__}")

        target_device = torch.device(weight.trellis.device if device is None else device)
        capability: tuple[int, int] | None = None
        if target_device.type == "cuda":
            capability = require_ampere_or_ada(
                torch.cuda.get_device_capability(target_device),
                context="PreparedExl3Linear",
            )

        self.device = target_device
        self.capability = capability
        self.in_features = int(weight.shape_k)
        self.out_features = int(weight.shape_n)
        self.padded_out_features = int(weight.padded_out_features)
        self.bits: int | float = weight.bits
        self.mul1 = bool(weight.mul1)
        self.mcg = bool(weight.mcg)
        self.dtype = weight.torch_dtype
        self.scratch = scratch
        self._bc_cache: dict[tuple[int, int], Any] = {}

        trellis_t = weight.trellis.detach().to(device=target_device).contiguous()
        suh_t = weight.suh.detach().to(device=target_device).contiguous()
        svh_t = weight.svh.detach().to(device=target_device).contiguous()
        bias_t = (
            None
            if weight.bias is None
            else weight.bias.detach().to(device=target_device, dtype=torch.float16).contiguous()
        )

        if persist and target_device.type == "cuda":
            from ignition.preparation.persistent import persistent_copy

            self.trellis = persistent_copy(trellis_t)
            self.suh = persistent_copy(suh_t)
            self.svh = persistent_copy(svh_t)
            self.bias = None if bias_t is None else persistent_copy(bias_t)
        else:
            self.trellis = trellis_t
            self.suh = suh_t
            self.svh = svh_t
            self.bias = bias_t

        self._bc_applies_bias = (
            self.bias is not None and int(self.bias.shape[0]) == self.padded_out_features
        )

        if target_device.type == "cuda":
            self._prepare_exl3_device_context(target_device)

        if warmup_tokens > 0 and target_device.type == "cuda":
            warm_scratch = (
                scratch
                if scratch is not None
                else Exl3Scratch.allocate(
                    max_input_elems=warmup_tokens * self.in_features,
                    max_output_elems=warmup_tokens * self.padded_out_features,
                    device=target_device,
                )
            )
            x_warm = torch.zeros((warmup_tokens, self.in_features), dtype=self.dtype, device=target_device)
            o_warm = torch.zeros((warmup_tokens, self.out_features), dtype=self.dtype, device=target_device)
            self.forward(x_warm, output=o_warm, scratch=warm_scratch)
            torch.cuda.synchronize(target_device)

    _PREPARED_DEVICES: set[int] = set()

    @classmethod
    def _prepare_exl3_device_context(cls, device: torch.device) -> None:
        """Eagerly allocate exllamav3_ext's per-device lock buffer in retained storage.

        Triggering a tiny ``exl3_gemm`` and ``BC_LinearEXL3`` call inside
        ``CoreStorage.retained_storage()`` before graph warmup initializes
        ``exllamav3_ext``'s split-K lock and GEMV workspace buffers inside the
        sub-44-bit retained memory pool rather than inside
        ``CoreStorage.transient()``. Portable Helios core export under the
        44-bit virtual address ceiling additionally requires ``exllamav3_ext``
        to allocate ``DevCtx`` locks and GEMV workspaces via PyTorch's active
        CUDA allocator (``at::zeros``) instead of raw ``cudaMalloc``.
        """
        from contextlib import nullcontext
        import torch

        dev_idx = 0 if device.index is None else int(device.index)
        if dev_idx in cls._PREPARED_DEVICES:
            return
        try:
            ext = _import_exl3_ext()
        except ImportError:
            return
        if not hasattr(ext, "exl3_gemm"):
            return
        from ignition.preparation.persistent import active_core_storage

        storage = active_core_storage()
        ctx = (
            storage.retained_storage()
            if storage is not None and hasattr(storage, "retained_storage")
            else nullcontext()
        )
        with ctx:
            # Pre-allocate DevCtx locks + GEMV split-K workspaces inside retained_storage()
            # using a large-enough shape (2048x2048) that exercises both multi-row exl3_gemm
            # and 1-row BC_LinearEXL3 GEMV dispatch paths.
            x = torch.zeros((2, 2048), dtype=torch.float16, device=device)
            xh = torch.zeros((2, 2048), dtype=torch.float16, device=device)
            y = torch.zeros((2, 2048), dtype=torch.float16, device=device)
            trellis = torch.zeros((128, 128, 32), dtype=torch.int16, device=device)
            suh = torch.ones((2048,), dtype=torch.float16, device=device)
            svh = torch.ones((2048,), dtype=torch.float16, device=device)
            ext.exl3_gemm(x, trellis, y, suh, xh, svh, -1, False, True, 0)
            if hasattr(ext, "BC_LinearEXL3"):
                bc = ext.BC_LinearEXL3(trellis, suh, svh, 2, None, False, True, xh[:1])
                bc.run(x[:1], y[:1])
            torch.cuda.synchronize(device)
        cls._PREPARED_DEVICES.add(dev_idx)

    def _get_or_create_bc(self, ext: Any, xh_fp16: torch.Tensor) -> Any:
        key = (int(xh_fp16.data_ptr()), int(xh_fp16.numel()))
        bc = self._bc_cache.get(key)
        if bc is None:
            bc_bias = self.bias if self._bc_applies_bias else None
            bc = ext.BC_LinearEXL3(
                self.trellis,
                self.suh,
                self.svh,
                self.bits,
                bc_bias,
                self.mcg,
                self.mul1,
                xh_fp16,
            )
            self._bc_cache[key] = bc
        return bc

    def forward(
        self,
        source: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        scratch: Exl3Scratch | None = None,
    ) -> torch.Tensor:
        import torch

        if source.ndim < 2 or source.shape[-1] != self.in_features:
            raise ValueError(
                f"PreparedExl3Linear expected input [..., {self.in_features}], got {tuple(source.shape)}"
            )
        if source.device != self.device or source.dtype != self.dtype:
            raise ValueError(
                f"PreparedExl3Linear expected ({self.dtype}, {self.device}), got ({source.dtype}, {source.device})"
            )
        if not source.is_contiguous():
            raise ValueError("PreparedExl3Linear requires contiguous input storage")

        x2d = source.view(-1, self.in_features)
        rows = int(x2d.shape[0])
        expected_shape = (*source.shape[:-1], self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedExl3Linear output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedExl3Linear requires contiguous output storage")
            out = output
        if rows == 0:
            return out

        active_scratch = self.scratch if scratch is None else scratch
        if active_scratch is None:
            raise ValueError(
                "PreparedExl3Linear requires caller-owned Exl3Scratch buffers (x_fp16, xh_fp16, y_fp16)"
            )
        if active_scratch.x_fp16.device != self.device:
            raise ValueError(
                f"PreparedExl3Linear scratch device ({active_scratch.x_fp16.device}) must match {self.device}"
            )

        x_fp16 = active_scratch.view_x(rows, self.in_features)
        xh_fp16 = active_scratch.view_xh(rows, self.in_features)
        y_fp16 = active_scratch.view_y(rows, self.padded_out_features)
        x_fp16.copy_(x2d)

        ext = _import_exl3_ext()
        if rows == 1 and hasattr(ext, "BC_LinearEXL3"):
            bc = self._get_or_create_bc(ext, xh_fp16)
            bc.run(x_fp16, y_fp16)
            if self.bias is not None and not self._bc_applies_bias:
                y_fp16[:, : self.out_features].add_(self.bias)
        elif hasattr(ext, "exl3_gemm"):
            # Direct exl3_gemm uses caller-owned xh_fp16 for any row count without
            # BC_LinearEXL3's multi-row temporary allocation, keeping prefill and
            # batched decode graphs allocation-free.
            ext.exl3_gemm(
                x_fp16,
                self.trellis,
                y_fp16,
                self.suh,
                xh_fp16,
                self.svh,
                -1,
                self.mcg,
                self.mul1,
                0,
            )
            if self.bias is not None:
                if int(self.bias.shape[0]) == self.padded_out_features:
                    y_fp16.add_(self.bias)
                else:
                    y_fp16[:, : self.out_features].add_(self.bias)
        else:
            raise RuntimeError("exllamav3_ext exposes neither BC_LinearEXL3 nor exl3_gemm")

        y_out = y_fp16 if self.padded_out_features == self.out_features else y_fp16[:, : self.out_features]
        out.view(rows, self.out_features).copy_(y_out)
        return out

    __call__ = forward


__all__ = [
    "EXL3_DENSE_BITS",
    "EXL3LinearWeight",
    "Exl3Scratch",
    "PreparedExl3Linear",
    "exl3_bits_from_trellis",
    "is_exl3_quantization",
]
