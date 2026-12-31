# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""BF16 and FP8 paged global KV histories and circular SWA-2048 rows for Muse Glimmer."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ignition.components.state import StateLayout

from hyperflare_ampere_ada_recipes.components.paged_runtime import PagedStateStorage
from .config import PAGE_TOKENS

_KV_NAME_TO_DTYPE = {
    "bf16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
}


def resolve_kv_dtype(kv_dtype: torch.dtype | str = torch.bfloat16) -> torch.dtype:
    """Resolve a Muse Glimmer KV cache dtype name or torch.dtype (bf16 or fp8)."""
    if isinstance(kv_dtype, str):
        mapped = _KV_NAME_TO_DTYPE.get(kv_dtype.strip().lower())
        if mapped is not None:
            return mapped
    elif kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
        return kv_dtype
    raise ValueError(f"Muse-Glimmer KV cache dtype must be bf16 or fp8, got {kv_dtype!r}")


def page_specs(config, *, kv_dtype: torch.dtype | str = torch.bfloat16, shard=None):
    dtype = resolve_kv_dtype(kv_dtype)
    for layer in range(config.layers):
        geometry = config.attention(layer)
        _, local_kv_heads = geometry.local(shard)
        if geometry.window < 0:
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                yield f"layer{layer}.{kind}", (PAGE_TOKENS * local_kv_heads * dim * dtype.itemsize,)


def page_bytes(config, *, kv_dtype: torch.dtype | str = torch.bfloat16, shard=None) -> int:
    return sum(shape[0] for _, shape in page_specs(config, kv_dtype=kv_dtype, shard=shard))


_DFLASH_LAYERS = 5
_DFLASH_WINDOW = 2048
_DFLASH_KV_HEADS = 8
_DFLASH_HEAD_DIM = 128


def continuation_layout(
    config,
    *,
    kv_dtype: torch.dtype | str = torch.bfloat16,
    dflash: bool = False,
    shard=None,
) -> StateLayout:
    dtype = resolve_kv_dtype(kv_dtype)
    world_size = 1 if shard is None else shard.world_size
    regions = []
    for layer in range(config.layers):
        geometry = config.attention(layer)
        _, local_kv_heads = geometry.local(shard)
        if geometry.window > 0:
            for kind, dim in (("key", geometry.key_dim), ("value", geometry.value_dim)):
                regions.append((f"layer{layer}.{kind}", (geometry.window, local_kv_heads, dim), dtype))
    if dflash:
        if _DFLASH_KV_HEADS % world_size:
            raise ValueError("draft KV heads must divide the tensor-parallel world size")
        draft_heads = _DFLASH_KV_HEADS // world_size
        for dlayer in range(_DFLASH_LAYERS):
            for kind in ("key", "value"):
                regions.append(
                    (
                        f"draft{dlayer}.{kind}",
                        (_DFLASH_WINDOW, draft_heads, _DFLASH_HEAD_DIM),
                        torch.float8_e4m3fn,
                    )
                )
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config, kv_dtype=dtype, shard=shard))
    regions.extend(
        (
            ("last_hidden", (config.hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    layout = StateLayout.from_specs(regions)
    alignment = math.lcm(
        256,
        *(
            math.prod(shape) * region_dtype.itemsize
            for name, shape, region_dtype in regions
            if name.startswith("layer") and region_dtype == dtype
        ),
    )
    return StateLayout(layout.regions, (layout.row_bytes + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    """Muse Glimmer paged global KV and circular sliding-window continuation storage."""

    config: object
    kv_dtype_name: str = "bf16"
    has_dflash: bool = False
    shard: object | None = None

    @property
    def kv_dtype(self) -> torch.dtype:
        return resolve_kv_dtype(self.kv_dtype_name)

    @property
    def draft_kv_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS

    @classmethod
    def allocate(
        cls,
        config,
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        kv_dtype: torch.dtype | str = torch.bfloat16,
        dflash: bool = False,
        shard=None,
    ) -> ContinuationPool:
        dtype = resolve_kv_dtype(kv_dtype)
        layout = continuation_layout(config, kv_dtype=dtype, dflash=dflash, shard=shard)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(config, kv_dtype=dtype, shard=shard),
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            "fp8" if dtype == torch.float8_e4m3fn else "bf16",
            bool(dflash),
            shard=shard,
        )

    def draft_cache(self, layer: int, kind: str) -> torch.Tensor:
        if not self.has_dflash:
            raise ValueError("ContinuationPool was allocated without DFlash2 draft state")
        return self.reserved_region(f"draft{layer}.{kind}")

    def cache(self, layer: int, kind: str) -> torch.Tensor:
        geometry = self.config.attention(layer)
        name = f"layer{layer}.{kind}"
        if geometry.window > 0:
            return self.reserved_region(name)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        _, local_kv_heads = geometry.local(self.shard)
        return self.pages[name].view(self.kv_dtype).view(-1, PAGE_TOKENS, local_kv_heads, dim)

    def window_page_stride(self, layer: int) -> int:
        geometry = self.config.attention(layer)
        _, local_kv_heads = geometry.local(self.shard)
        record = PAGE_TOKENS * local_kv_heads * geometry.key_dim * self.kv_dtype.itemsize
        if self.layout.row_bytes % record:
            raise ValueError("circular continuation rows must align to physical KV pages")
        return self.layout.row_bytes // record

    def window_pages(self, layer: int, kind: str) -> torch.Tensor:
        """Expose circular SWA regions as NHD paged KV views preserving row stride."""
        geometry = self.config.attention(layer)
        _, local_kv_heads = geometry.local(self.shard)
        dim = geometry.key_dim if kind == "key" else geometry.value_dim
        region = self.layout.region(f"layer{layer}.{kind}")
        row_pages = self.window_page_stride(layer)
        pages = (self.reserved_backing.shape[0] - 1) * row_pages + geometry.window // PAGE_TOKENS
        return self.reserved_backing.view(self.kv_dtype).as_strided(
            (pages, PAGE_TOKENS, local_kv_heads, dim),
            (PAGE_TOKENS * local_kv_heads * dim, local_kv_heads * dim, dim, 1),
            storage_offset=region.offset // self.kv_dtype.itemsize,
        )
