# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU hybrid continuation pool and paged KV/indexer storage for Mistral 5."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

from ignition.components.state import StateLayout

from hyperflare_ampere_ada_recipes.components.paged_runtime import PagedStateStorage

from .config import DSAConfig, Mistral5Config, PAGE_TOKENS

KV_SCALE_BLOCK_SIZE = 128
INDEX_SCALE_BYTES = 4


def index_record_bytes(dsa: DSAConfig) -> int:
    """Return bytes per token in one planar FP8 DSA index-key page."""
    return dsa.head_dim + INDEX_SCALE_BYTES


def index_page_bytes(dsa: DSAConfig) -> int:
    """Return total bytes for one 64-token FP8 DSA index-key page."""
    return PAGE_TOKENS * index_record_bytes(dsa)


@dataclass(frozen=True)
class GDPState:
    """Per-layer Gated DeltaProduct convolution and recurrent state views."""

    conv_state: torch.Tensor
    recurrent_state: torch.Tensor


@dataclass(frozen=True)
class SparseMQACacheView:
    """Typed paged KV, optional per-128 FP8 scales, and optional DSA index-K cache."""

    key_cache: torch.Tensor
    value_cache: torch.Tensor
    key_scales: torch.Tensor | None
    value_scales: torch.Tensor | None
    index_k_cache: torch.Tensor | None
    fp8_kv_cache: bool


def _kv_page_specs(
    prefix: str,
    *,
    kv_heads: int,
    head_dim: int,
    dsa: DSAConfig,
    has_indexer: bool,
) -> Iterator[tuple[str, tuple[int]]]:
    if head_dim % KV_SCALE_BLOCK_SIZE != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by {KV_SCALE_BLOCK_SIZE}")
    if dsa.fp8_kv_cache:
        kv_bytes = PAGE_TOKENS * kv_heads * head_dim
        scale_bytes = PAGE_TOKENS * kv_heads * (head_dim // KV_SCALE_BLOCK_SIZE) * 4
        yield f"{prefix}.key", (kv_bytes,)
        yield f"{prefix}.value", (kv_bytes,)
        yield f"{prefix}.key_scales", (scale_bytes,)
        yield f"{prefix}.value_scales", (scale_bytes,)
    else:
        kv_bytes = PAGE_TOKENS * kv_heads * head_dim * 2
        yield f"{prefix}.key", (kv_bytes,)
        yield f"{prefix}.value", (kv_bytes,)
    if has_indexer:
        yield f"{prefix}.index_k", (index_page_bytes(dsa),)


def page_specs(
    config: Mistral5Config,
    *,
    include_mtp: bool = False,
) -> Iterator[tuple[str, tuple[int]]]:
    """Yield ``(name, (nbytes,))`` byte-plane page specs for sparse MQA and optional MTP."""
    if include_mtp and config.mtp is None:
        raise ValueError("include_mtp=True requires a Mistral 5 config with an MTP declaration")
    for block in config.blocks:
        if block.is_sparse_mqa:
            yield from _kv_page_specs(
                f"block{block.block_idx}",
                kv_heads=config.n_kv_heads,
                head_dim=config.head_dim,
                dsa=config.dsa,
                has_indexer=block.has_indexer,
            )
    if include_mtp and config.mtp is not None:
        mtp_dsa = config.mtp.dsa if config.mtp.dsa is not None else config.dsa
        yield from _kv_page_specs(
            "mtp",
            kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            dsa=mtp_dsa,
            has_indexer=config.mtp.dsa is not None,
        )


def page_bytes(
    config: Mistral5Config,
    *,
    include_mtp: bool = False,
) -> int:
    """Return total byte footprint of one logical 64-token page across all cached layers."""
    return sum(shape[0] for _, shape in page_specs(config, include_mtp=include_mtp))


def continuation_layout(
    config: Mistral5Config,
    *,
    speculative_tokens: int = 0,
    include_mtp: bool = False,
    mtp_trailing_pages: bool = False,
) -> StateLayout:
    """Build the 256-byte-aligned TP=1 continuation row layout for GDP state and boundary pages."""
    if type(speculative_tokens) is not int or speculative_tokens < 0:
        raise ValueError(f"speculative_tokens must be a nonnegative integer, got {speculative_tokens!r}")
    if include_mtp and config.mtp is None:
        raise ValueError("include_mtp=True requires a Mistral 5 config with an MTP declaration")

    conv_channels = config.gdp.conv_dim
    conv_width = config.gdp.conv_kernel_size - 1 + speculative_tokens

    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for block in config.blocks:
        if block.is_gdp:
            regions.append(
                (f"block{block.block_idx}.convolution", (conv_channels, conv_width), torch.bfloat16)
            )
            regions.append(
                (
                    f"block{block.block_idx}.recurrent",
                    (config.gdp.n_v_heads, config.gdp.v_head_dim, config.gdp.qk_head_dim),
                    torch.float32,
                )
            )
    for name, shape in page_specs(config, include_mtp=include_mtp):
        region_shape = (2, *shape) if (mtp_trailing_pages and name.startswith("mtp.")) else shape
        regions.append((name, region_shape, torch.uint8))
    regions.append(("last_hidden", (config.dim,), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


def _normalize_slot_list(
    slots: Sequence[int] | torch.Tensor,
    *,
    limit: int,
    allow_zero: bool,
    label: str,
) -> list[int]:
    if isinstance(slots, torch.Tensor):
        values = [int(v) for v in slots.detach().cpu().reshape(-1).tolist()]
    else:
        values = [int(v) for v in slots]
    low = 0 if allow_zero else 1
    for slot in values:
        if not (low <= slot < limit):
            raise ValueError(f"{label} slot {slot} out of valid range [{low}, {limit})")
    return values


@dataclass(frozen=True)
class Mistral5StatePool(PagedStateStorage):
    """Unified TP=1 continuation-row and paged KV/indexer storage for Mistral 5.

    Slot 0 is reserved as the permanently zero null row. Live requests and
    immutable prefix-cache snapshots occupy rows ``1..slots-1``.
    """

    config: Mistral5Config
    speculative_tokens: int
    include_mtp_pages: bool
    mtp_trailing_pages: bool = False
    page_tokens: int = PAGE_TOKENS

    @classmethod
    def for_model(
        cls,
        config: Mistral5Config,
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        speculative_tokens: int = 0,
        include_mtp: bool = False,
        mtp_trailing_pages: bool = False,
        page_tokens: int = PAGE_TOKENS,
        **kwargs,
    ) -> Mistral5StatePool:
        """Allocate continuation rows and KV/indexer pages for ``config``."""
        if type(page_tokens) is not int or page_tokens != PAGE_TOKENS:
            raise ValueError(f"Mistral5StatePool requires page_tokens={PAGE_TOKENS}, got {page_tokens!r}")
        layout = continuation_layout(
            config,
            speculative_tokens=speculative_tokens,
            include_mtp=include_mtp,
            mtp_trailing_pages=mtp_trailing_pages and include_mtp,
        )
        specs = tuple(page_specs(config, include_mtp=include_mtp))
        backing = PagedStateStorage.allocate(layout, specs, slots, pages, device, **kwargs)
        return cls(
            backing=backing.backing,
            layout=backing.layout,
            memory_capacity=backing.memory_capacity,
            pages=backing.pages,
            reserved_backing=backing.reserved_backing,
            config=config,
            speculative_tokens=speculative_tokens,
            include_mtp_pages=bool(include_mtp),
            mtp_trailing_pages=bool(mtp_trailing_pages and include_mtp),
            page_tokens=page_tokens,
        )

    def target_partial_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """Return target Sparse MQA page planes excluding shifted MTP draft planes."""
        return tuple((name, plane) for name, plane in self.pages.items() if not name.startswith("mtp."))

    def draft_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        """Return MTP draft page planes transferred through shifted draft page tables."""
        return tuple((name, plane) for name, plane in self.pages.items() if name.startswith("mtp."))

    @property
    def device(self) -> torch.device:
        return self.backing.device

    @property
    def num_slots(self) -> int:
        return int(self.backing.shape[0])

    @property
    def num_pages(self) -> int:
        first = next(iter(self.pages.values()))
        return int(first.shape[0])

    @property
    def consumed_tokens(self) -> torch.Tensor:
        return self.region("consumed_tokens")

    def gdp(self, block_idx: int) -> GDPState:
        """Return convolution and recurrent state views for GDP block ``block_idx``."""
        block = self.config.blocks[block_idx]
        if not block.is_gdp:
            raise ValueError(f"Block {block_idx} is {block.mixer_type!r}, not 'gdp'")
        return GDPState(
            conv_state=self.reserved_region(f"block{block_idx}.convolution"),
            recurrent_state=self.reserved_region(f"block{block_idx}.recurrent"),
        )

    def gdp_states(self) -> tuple[GDPState, ...]:
        """Return GDP state views ordered by backbone block index."""
        return tuple(self.gdp(block.block_idx) for block in self.config.blocks if block.is_gdp)

    def gdp_recurrent_address_tables(
        self,
        *,
        block_indices: Sequence[int] | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(state_base_addrs, state_slot_strides)`` for multi-layer GDP commits."""
        indices = (
            tuple(block.block_idx for block in self.config.blocks if block.is_gdp)
            if block_indices is None
            else tuple(block_indices)
        )
        states = [self.gdp(idx).recurrent_state for idx in indices]
        target_device = self.device if device is None else torch.device(device)
        base_addrs = torch.tensor(
            [state.data_ptr() for state in states], dtype=torch.int64, device=target_device
        )
        slot_strides = torch.tensor(
            [state.stride(0) for state in states], dtype=torch.int64, device=target_device
        )
        return base_addrs, slot_strides

    def _sparse_view(self, prefix: str, *, dsa: DSAConfig, has_indexer: bool) -> SparseMQACacheView:
        kv_heads = self.config.n_kv_heads
        head_dim = self.config.head_dim
        if dsa.fp8_kv_cache:
            key_cache = self.pages[f"{prefix}.key"].view(torch.float8_e4m3fn).view(
                -1, PAGE_TOKENS, kv_heads, head_dim
            )
            value_cache = self.pages[f"{prefix}.value"].view(torch.float8_e4m3fn).view(
                -1, PAGE_TOKENS, kv_heads, head_dim
            )
            scale_groups = head_dim // KV_SCALE_BLOCK_SIZE
            key_scales = self.pages[f"{prefix}.key_scales"].view(torch.float32).view(
                -1, PAGE_TOKENS, kv_heads, scale_groups
            )
            value_scales = self.pages[f"{prefix}.value_scales"].view(torch.float32).view(
                -1, PAGE_TOKENS, kv_heads, scale_groups
            )
        else:
            key_cache = self.pages[f"{prefix}.key"].view(torch.bfloat16).view(
                -1, PAGE_TOKENS, kv_heads, head_dim
            )
            value_cache = self.pages[f"{prefix}.value"].view(torch.bfloat16).view(
                -1, PAGE_TOKENS, kv_heads, head_dim
            )
            key_scales = None
            value_scales = None
        index_k_cache = self.pages[f"{prefix}.index_k"] if has_indexer else None
        return SparseMQACacheView(
            key_cache=key_cache,
            value_cache=value_cache,
            key_scales=key_scales,
            value_scales=value_scales,
            index_k_cache=index_k_cache,
            fp8_kv_cache=dsa.fp8_kv_cache,
        )

    def sparse_mqa(self, block_idx: int) -> SparseMQACacheView:
        """Return typed paged KV and DSA cache views for sparse MQA block ``block_idx``."""
        block = self.config.blocks[block_idx]
        if not block.is_sparse_mqa:
            raise ValueError(f"Block {block_idx} is {block.mixer_type!r}, not 'sparse_mqa'")
        return self._sparse_view(
            f"block{block_idx}",
            dsa=self.config.dsa,
            has_indexer=block.has_indexer,
        )

    def mtp(self) -> SparseMQACacheView:
        """Return typed paged KV and DSA cache views for the MTP speculative drafter."""
        if not self.include_mtp_pages or self.config.mtp is None:
            raise ValueError("MTP storage was not allocated in this Mistral5StatePool")
        mtp_dsa = self.config.mtp.dsa if self.config.mtp.dsa is not None else self.config.dsa
        return self._sparse_view(
            "mtp",
            dsa=mtp_dsa,
            has_indexer=self.config.mtp.dsa is not None,
        )

    def init_slots(self, slots: Sequence[int] | torch.Tensor) -> None:
        """Reset continuation rows at ``slots`` to zero (slot 0 is immutable)."""
        slot_ids = _normalize_slot_list(slots, limit=self.num_slots, allow_zero=False, label="init")
        for slot in slot_ids:
            self.backing[slot].zero_()

    def _lookup_physical_page(self, table: torch.Tensor, idx: int, logical_page: int, label: str) -> int:
        if not (0 <= logical_page < int(table.shape[1])):
            raise ValueError(f"{label} logical page {logical_page} out of table width {int(table.shape[1])}")
        physical_page = int(table[idx, logical_page].item())
        if not (0 <= physical_page < self.num_pages):
            raise ValueError(f"Invalid {label} physical page {physical_page} for logical page {logical_page}")
        return physical_page

    def _transfer_partial_pages(
        self,
        *,
        idx: int,
        saved_slot: int,
        consumed: int,
        page_tables: torch.Tensor,
        draft_page_tables: torch.Tensor | None,
        snapshot: bool,
    ) -> None:
        pt = self.page_tokens
        if consumed > 0 and consumed % pt != 0:
            logical_page = consumed // pt
            physical_page = self._lookup_physical_page(page_tables, idx, logical_page, "target")
            for name, page_plane in self.target_partial_pages():
                if snapshot:
                    self.region(name)[saved_slot].copy_(page_plane[physical_page])
                else:
                    page_plane[physical_page].copy_(self.region(name)[saved_slot])
        if draft_page_tables is None:
            return
        if self.mtp_trailing_pages:
            # Match PreparedStateTransfer's shifted two-page trailing draft contract.
            for part in (0, 1):
                logical = consumed // pt + part - 1
                active = consumed > 1 and logical >= 0 and (part == 0 or consumed % pt >= 2)
                if not active:
                    continue
                physical_page = self._lookup_physical_page(draft_page_tables, idx, logical, "draft")
                for name, page_plane in self.draft_pages():
                    if snapshot:
                        self.region(name)[saved_slot, part].copy_(page_plane[physical_page])
                    else:
                        page_plane[physical_page].copy_(self.region(name)[saved_slot, part])
        else:
            draft_consumed = consumed - 1
            if draft_consumed > 0 and draft_consumed % pt != 0:
                logical = draft_consumed // pt
                physical_page = self._lookup_physical_page(draft_page_tables, idx, logical, "draft")
                for name, page_plane in self.draft_pages():
                    if snapshot:
                        self.region(name)[saved_slot].copy_(page_plane[physical_page])
                    else:
                        page_plane[physical_page].copy_(self.region(name)[saved_slot])

    def snapshot_slots(
        self,
        source_slots: Sequence[int] | torch.Tensor,
        destination_slots: Sequence[int] | torch.Tensor,
        *,
        page_tables: torch.Tensor | None = None,
        consumed_tokens: Sequence[int] | torch.Tensor | None = None,
        draft_page_tables: torch.Tensor | None = None,
    ) -> None:
        """Snapshot continuation rows and optional trailing partial pages into ``destination_slots``."""
        src_ids = _normalize_slot_list(source_slots, limit=self.num_slots, allow_zero=False, label="snapshot source")
        dst_ids = _normalize_slot_list(
            destination_slots, limit=self.num_slots, allow_zero=False, label="snapshot destination"
        )
        if len(src_ids) != len(dst_ids):
            raise ValueError("source_slots and destination_slots must have equal length")
        if len(set(dst_ids)) != len(dst_ids):
            raise ValueError("destination_slots must be unique")
        if set(src_ids).intersection(dst_ids) and src_ids != dst_ids:
            raise ValueError("snapshot_slots does not permit overlapping non-identical source and destination slots")

        consumed_list: list[int] | None = None
        if consumed_tokens is not None:
            if isinstance(consumed_tokens, torch.Tensor):
                consumed_list = [int(v) for v in consumed_tokens.detach().cpu().reshape(-1).tolist()]
            else:
                consumed_list = [int(v) for v in consumed_tokens]
            if len(consumed_list) != len(src_ids):
                raise ValueError("consumed_tokens length must match slot count")
        if (page_tables is None) != (consumed_list is None):
            raise ValueError("page_tables and consumed_tokens must be provided together")
        if draft_page_tables is not None:
            if not self.include_mtp_pages:
                raise ValueError("draft_page_tables requires a Mistral5StatePool allocated with include_mtp=True")
            if page_tables is None or consumed_list is None:
                raise ValueError("draft_page_tables requires page_tables and consumed_tokens")
            if draft_page_tables.ndim != 2 or int(draft_page_tables.shape[0]) != len(src_ids):
                raise ValueError("draft_page_tables must be 2D with batch dimension matching slot count")

        for idx, (src, dst) in enumerate(zip(src_ids, dst_ids, strict=True)):
            if src != dst:
                self.backing[dst].copy_(self.backing[src])
            if page_tables is not None and consumed_list is not None:
                consumed = consumed_list[idx]
                self.consumed_tokens[dst].fill_(consumed)
                self._transfer_partial_pages(
                    idx=idx,
                    saved_slot=dst,
                    consumed=consumed,
                    page_tables=page_tables,
                    draft_page_tables=draft_page_tables,
                    snapshot=True,
                )

    def restore_slots(
        self,
        source_slots: Sequence[int] | torch.Tensor,
        destination_slots: Sequence[int] | torch.Tensor,
        *,
        page_tables: torch.Tensor | None = None,
        consumed_tokens: Sequence[int] | torch.Tensor | None = None,
        draft_page_tables: torch.Tensor | None = None,
    ) -> None:
        """Restore continuation rows and optional trailing partial pages from ``source_slots``."""
        src_ids = _normalize_slot_list(source_slots, limit=self.num_slots, allow_zero=False, label="restore source")
        dst_ids = _normalize_slot_list(
            destination_slots, limit=self.num_slots, allow_zero=False, label="restore destination"
        )
        if len(src_ids) != len(dst_ids):
            raise ValueError("source_slots and destination_slots must have equal length")
        if len(set(dst_ids)) != len(dst_ids):
            raise ValueError("destination_slots must be unique")
        if set(src_ids).intersection(dst_ids) and src_ids != dst_ids:
            raise ValueError("restore_slots does not permit overlapping non-identical source and destination slots")

        consumed_list: list[int] | None = None
        if consumed_tokens is not None:
            if isinstance(consumed_tokens, torch.Tensor):
                consumed_list = [int(v) for v in consumed_tokens.detach().cpu().reshape(-1).tolist()]
            else:
                consumed_list = [int(v) for v in consumed_tokens]
            if len(consumed_list) != len(src_ids):
                raise ValueError("consumed_tokens length must match slot count")
        if (page_tables is None) != (consumed_list is None):
            raise ValueError("page_tables and consumed_tokens must be provided together")
        if draft_page_tables is not None:
            if not self.include_mtp_pages:
                raise ValueError("draft_page_tables requires a Mistral5StatePool allocated with include_mtp=True")
            if page_tables is None or consumed_list is None:
                raise ValueError("draft_page_tables requires page_tables and consumed_tokens")
            if draft_page_tables.ndim != 2 or int(draft_page_tables.shape[0]) != len(src_ids):
                raise ValueError("draft_page_tables must be 2D with batch dimension matching slot count")

        for idx, (src, dst) in enumerate(zip(src_ids, dst_ids, strict=True)):
            if src != dst:
                self.backing[dst].copy_(self.backing[src])
            if page_tables is not None and consumed_list is not None:
                consumed = consumed_list[idx]
                self._transfer_partial_pages(
                    idx=idx,
                    saved_slot=src,
                    consumed=consumed,
                    page_tables=page_tables,
                    draft_page_tables=draft_page_tables,
                    snapshot=False,
                )


__all__ = [
    "GDPState",
    "INDEX_SCALE_BYTES",
    "KV_SCALE_BLOCK_SIZE",
    "Mistral5StatePool",
    "PAGE_TOKENS",
    "SparseMQACacheView",
    "continuation_layout",
    "index_page_bytes",
    "index_record_bytes",
    "page_bytes",
    "page_specs",
]
