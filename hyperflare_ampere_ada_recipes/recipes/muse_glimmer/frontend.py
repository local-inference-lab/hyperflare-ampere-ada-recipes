# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

# The image token ids, patch-merge image settings, and processor and tokenizer
# checks are derived from the Muse Glimmer recipe in the
# WynnD/hyperflare-recipes repository on GitHub, commit
# 3c0835afc7c78c0469ebac6151eb8f96f9cf0d8e, Apache-2.0.

"""Prompt, image preprocessing, template, and tool syntax for Muse Glimmer 1.5."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    annotated_template_asset,
    prepare_frontend as _prepare_frontend,
    verified_file_asset,
)

def _frontend(*, vision: bool) -> dict:
    """Return the serving frontend contract; image settings are declared only for vision."""
    images = (
        dict(
            image_preparation=p.PATCH_MERGE_IMAGE_PREPARATION,
            image_layout=p.BRACKETED_IMAGE_LAYOUT,
            image_tokens=dict(feature_token=200092, span=None),
        )
        if vision
        else {}
    )
    frontend = c.frontend(
        tools=p.ATEM,
        assistant_marker="<|start|>assistant",
        message_end_markers=["<|eom|>", "<|eot|>"],
        prefix_boundary=None,
        position_dimensions=0,
        rejected_tokens=[200091],
        reasoning_open="<|start|>assistant to=self<|message|>",
        reasoning_close="<|eom|>",
        wrapping_newlines=0,
        terminal_markers=(),
        reasoning_effort=("low", "medium", "high", "xhigh"),
        default_reasoning_effort="xhigh",
        **images,
    )
    frontend["reasoning"]["kind"] = p.RECIPIENT_HEADERS
    return frontend


FRONTEND = _frontend(vision=False)
FRONTEND_VISION = _frontend(vision=True)

_REQUIRED_TOKENS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|start|>": 200022,
    "<|message|>": 200023,
}
_IMAGE_TOKENS = {
    "<|image_start|>": 200080,
    "<|image_end|>": 200081,
    "<|video|>": 200091,
    "<|patch|>": 200092,
}


def prepare_frontend(snapshot: str | Path, *, eos_token_ids, vision: bool = False) -> dict:
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for marker, expected in _REQUIRED_TOKENS.items():
        if tokenizer.token_to_id(marker) != expected:
            raise ValueError(f"Muse-Glimmer requires {marker} token ID {expected}")
    eos_ids = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if 200007 in eos_ids:
        raise ValueError("Muse-Glimmer <|eom|> is an internal message boundary")
    settings = _prepare_frontend(
        snapshot, eos_token_ids=list(dict.fromkeys([*eos_ids, 200001, 200008]))
    )
    if not vision:
        return settings

    for marker, expected in _IMAGE_TOKENS.items():
        if tokenizer.token_to_id(marker) != expected:
            raise ValueError(f"Muse-Glimmer image frontend requires {marker} token ID {expected}")
    processor_path = snapshot / "processor_config.json"
    if not processor_path.is_file():
        raise ValueError("Muse-Glimmer image frontend requires processor_config.json")
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    if processor.get("processor_class") != "MuseGlimmerProcessor":
        raise ValueError("Muse-Glimmer requires MuseGlimmerProcessor")
    image = processor.get("image_processor")
    if not isinstance(image, dict):
        raise ValueError("Muse-Glimmer processor_config.json requires an image_processor mapping")
    max_image_tokens = image.get("max_image_tokens")
    if (
        image.get("image_processor_type") != "MuseGlimmerImageProcessor"
        or image.get("patch_size") != 14
        or image.get("merge_size") != 2
        or image.get("temporal_patch_size") != 2
        or image.get("image_mean") != [0.5, 0.5, 0.5]
        or image.get("image_std") != [0.5, 0.5, 0.5]
        or type(max_image_tokens) is not int
        or not 0 < max_image_tokens <= 4096
    ):
        raise ValueError("Muse-Glimmer image preprocessing settings are unsupported")
    settings["image"] = {
        "patch_merge": dict(
            patch_size=14,
            min_pixels=28 * 28,
            max_pixels=max_image_tokens * 28 * 28,
            image_mean=image["image_mean"],
            image_std=image["image_std"],
            image_token="<|patch|>",
            start_token="<|image_start|>",
            end_token="<|image_end|>",
        )
    }
    return settings


def template_asset(snapshot: str | Path) -> dict:
    """Replace training-only generation spans for MiniJinja and apply verified message marks."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    opening, closing = b"{%- generation %}", b"{%- endgeneration %}"
    if source.count(opening) != 1 or source.count(closing) != 1:
        raise ValueError("Muse-Glimmer chat template must contain one assistant generation span")
    stripped = source.replace(opening, b"{%- if true %}").replace(closing, b"{%- endif %}")
    return annotated_template_asset(
        stripped,
        Path(__file__).with_name("assets") / "chat_template.patch.json",
    )


def runtime_assets(snapshot: str | Path) -> dict:
    snapshot = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": template_asset(snapshot),
    }
