# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# The shape of the vision capacity block and the selection of vision graph
# inputs are derived from the Muse Glimmer recipe in the WynnD/hyperflare-recipes
# repository on GitHub, commit 3c0835afc7c78c0469ebac6151eb8f96f9cf0d8e,
# Apache-2.0. The image slot validation was written for this repository.

"""Model and image-input contracts with lossless KV checkpoint layout for Muse Glimmer."""

from __future__ import annotations

from functools import partial
import math

import torch

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import (
    PAGE_TOKENS,
    VISION_FEATURES,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
)
from .frontend import FRONTEND, FRONTEND_VISION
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
    image_slots: int = 0,
):
    if type(image_slots) is not int or image_slots < 0:
        raise ValueError("image_slots requires a nonnegative integer")
    vision_enabled = image_slots > 0
    resolved_kv = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.bfloat16) if kv_dtype is None else kv_dtype)
    kinds = {s.kind for s in signatures.values()}
    if vision_enabled and "vision" not in kinds:
        raise ValueError("image feature slots require vision graphs; pass signatures with a vision graph")
    if "vision" in kinds and not vision_enabled:
        raise ValueError("vision graphs require image feature slots; pass image_slots > 0")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision_enabled:
        inputs["vision"] = c.vision_inputs(
            {
                field
                for signature in signatures.values()
                if signature.kind == "vision"
                for field in signature.inputs
            }
        )
        # Bracketed image layout places features by token index; the text graphs
        # need no left and right image context uploads.
        for kind, fields in inputs.items():
            if kind != "vision":
                fields.pop("vision_left", None)
                fields.pop("vision_right", None)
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
    vision = None
    frontend = FRONTEND
    if vision_enabled:
        vision = dict(
            feature_slots=image_slots,
            features_per_request=VISION_FEATURES,
            max_images=VISION_MAX_IMAGES,
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(VISION_PATCH_CAPACITIES),
            patch_features=VISION_PIXEL_WIDTH,
        )
        frontend = FRONTEND_VISION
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
        vision=vision,
        frontend=frontend,
    )
