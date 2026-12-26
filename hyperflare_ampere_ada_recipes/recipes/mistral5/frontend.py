# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Language-model-only Mistral 5 frontend settings, contract metadata, and verified runtime assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import tokenizer_settings, verified_text_asset

from .tokenizer import convert_with_config

VOCABULARY = 262_144
EOS_TOKEN_IDS: tuple[int, ...] = (2,)

CONTROL_TOKEN_IDS: dict[str, int] = {
    "<s>": 1,
    "</s>": 2,
    "[INST]": 3,
    "[/INST]": 4,
    "[TOOL_CALLS]": 9,
    "[IMG]": 10,
    "[IMG_BREAK]": 12,
    "[IMG_END]": 13,
    "[ARGS]": 32,
    "[CALL_ID]": 33,
    "[THINK]": 34,
    "[/THINK]": 35,
    "[MODEL_SETTINGS]": 36,
    "[/MODEL_SETTINGS]": 37,
}

_CHAT_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "chat_template.jinja"


def chat_template_text() -> str:
    """Return the TokenSegments chat template body with leading SPDX comment headers removed."""
    raw = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
    text = raw.lstrip()
    while text.startswith("{#"):
        end = text.find("#}")
        if end < 0:
            raise ValueError(f"{_CHAT_TEMPLATE_PATH}: unterminated leading Jinja comment")
        text = text[end + 2 :].lstrip("\r\n")
    if not text:
        raise ValueError(f"{_CHAT_TEMPLATE_PATH}: chat template body is empty")
    return text


def verify_tokenizer(tokenizer) -> None:
    """Verify Tekken-converted tokenizer vocabulary size and required control token IDs."""
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    if vocab_size != VOCABULARY:
        raise ValueError(f"Mistral 5 tokenizer vocabulary size must be {VOCABULARY}, got {vocab_size}")
    for token_str, expected_id in CONTROL_TOKEN_IDS.items():
        actual_id = tokenizer.token_to_id(token_str)
        if actual_id != expected_id:
            raise ValueError(
                f"Mistral 5 control token {token_str!r} must map to ID {expected_id}, got {actual_id!r}"
            )


def frontend_contract() -> dict[str, Any]:
    """Return the language-model-only Helios FrontendContract using domain-agnostic parser primitives."""
    return c.frontend(
        tools=p.DELIMITED_ARGS_JSON,
        assistant_marker="[/INST]",
        message_end_markers=("</s>", "[/TOOL_RESULTS]"),
        prefix_boundary=None,
        wrapping_newlines=0,
        tool_open="[TOOL_CALLS]",
        tool_close="",
        args_marker="[ARGS]",
        call_id_marker="[CALL_ID]",
        reasoning_open="[THINK]",
        reasoning_close="[/THINK]",
        terminal_markers=("[TOOL_CALLS]",),
    )


def prepare(
    snapshot: str | Path,
    *,
    converted: tuple[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build verified language-model-only Helios FrontendSettings from ``tekken.json``."""
    snapshot_path = Path(snapshot)
    tokenizer, tok_config = convert_with_config(snapshot_path) if converted is None else converted
    verify_tokenizer(tokenizer)
    return {
        "tokenizer": tokenizer_settings(tok_config),
        "eos_token_ids": list(EOS_TOKEN_IDS),
        "template_encoding": int(p.TEMPLATE_TOKEN_SEGMENTS),
    }


def runtime_assets(
    snapshot: str | Path,
    *,
    tokenizer: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return verified inline ``tokenizer`` and ``chat_template`` assets for Helios export."""
    snapshot_path = Path(snapshot)
    if tokenizer is None:
        tokenizer, _ = convert_with_config(snapshot_path)
    verify_tokenizer(tokenizer)
    return {
        "tokenizer": verified_text_asset(tokenizer.to_str(pretty=False)),
        "chat_template": verified_text_asset(chat_template_text()),
    }


__all__ = [
    "CONTROL_TOKEN_IDS",
    "EOS_TOKEN_IDS",
    "VOCABULARY",
    "chat_template_text",
    "frontend_contract",
    "prepare",
    "runtime_assets",
    "verify_tokenizer",
]
