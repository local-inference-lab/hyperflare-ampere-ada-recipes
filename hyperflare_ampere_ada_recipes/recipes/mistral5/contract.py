# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, KV codec layout, and frontend contract for Mistral 5."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS
from .frontend import VOCABULARY, frontend_contract


def checkpoint_encoding(name: str, dtype, shape) -> c.CodecEncoding:
    """Lossless KV codec encoding for one contiguous Mistral 5 checkpoint field."""
    dtype_name = str(dtype)
    dims = tuple(int(d) for d in shape)
    if dtype_name == "torch.uint8":
        # Planar 64-token FP8 DSA index-key pages (64 * 132 = 8448 bytes per page).
        if name.endswith(".index_k") and dims and dims[-1] == 8448:
            return c.CodecEncoding.INDEX_132
        # MTP KV planes store BF16 elements inside uint8 byte buffers (64 * 256 * 2 = 32768 bytes per page).
        if name.endswith(("mtp.key", "mtp.value")) and dims and dims[-1] % 2 == 0:
            return c.CodecEncoding.BFLOAT16
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int = VOCABULARY,
    draft_lag: int | None = None,
    page_tokens: int = PAGE_TOKENS,
    replicated: bool | None = None,
):
    """Build the version-3 Helios ModelContract for a prepared TP=1 Mistral 5 rank."""
    if replicated is not None and type(replicated) is not bool:
        raise ValueError("Mistral 5 history region replicated flag must be a bool or None")
    allow_replicated = (page_tokens == PAGE_TOKENS) if replicated is None else replicated
    kinds = {sig.kind for sig in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds}

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
    )

    config = getattr(pool, "config", None)
    kv_regions = [
        c.history_region(
            buffers,
            f"cache.{name}",
            tensor,
            p.PAGED_KEY_VALUE,
            replicated=(allow_replicated and (name.endswith(".index_k") or config is None or config.n_kv_heads == 1)),
        )
        for name, tensor in pool.pages.items()
    ]
    regions = [
        dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
        *kv_regions,
    ]
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    return c.model_contract(
        vocabulary=vocabulary,
        input_vocabulary=vocabulary,
        page_tokens=page_tokens,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=regions,
        graphs=graphs,
        vision=None,
        frontend=frontend_contract(),
    )


__all__ = [
    "checkpoint_encoding",
    "prepare",
]
