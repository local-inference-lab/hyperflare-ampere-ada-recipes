# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios model contract and lossless KV checkpoint codec layout for Muse Glimmer."""

from __future__ import annotations

from functools import partial
import math

import torch

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS
from .frontend import FRONTEND
from .pool import resolve_kv_dtype


def checkpoint_encoding(
    name: str,
    dtype,
    shape,
    *,
    kv_dtype: torch.dtype | str = torch.bfloat16,
):
    """Lossless KV codec encoding for one contiguous Muse Glimmer checkpoint field."""
    resolved = resolve_kv_dtype(kv_dtype)
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8" and base.endswith((".key", ".value")):
        if resolved == torch.bfloat16:
            num_elements = math.prod(dims)
            if num_elements > 0 and num_elements % 2 == 0:
                return c.CodecEncoding.BFLOAT16
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    draft_lag: int | None = None,
    kv_dtype: torch.dtype | str | None = None,
):
    resolved_kv = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.bfloat16) if kv_dtype is None else kv_dtype)
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds}
    for kind in ("decode", "speculative"):
        if kind in inputs:
            inputs[kind].pop("token_ids", None)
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
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_dtype=resolved_kv),
        ),
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        vision=None,
        frontend=FRONTEND,
    )
