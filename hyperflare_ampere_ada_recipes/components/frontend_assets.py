# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verified frontend asset descriptors shared by model recipes."""

from __future__ import annotations

import hashlib
from pathlib import Path


def verified_file_asset(path: str | Path) -> dict[str, str]:
    """Describe a frontend asset file with its absolute path and SHA-256."""
    if isinstance(path, str) and not path:
        raise ValueError("frontend asset path must be nonempty")
    candidate = Path(path)
    absolute = candidate if candidate.is_absolute() else candidate.absolute()
    with absolute.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(absolute), "sha256": digest}


def verified_text_asset(text: str) -> dict[str, str]:
    """Describe an inline UTF-8 frontend asset with its SHA-256."""
    if not isinstance(text, str):
        raise TypeError("frontend asset text must be a string")
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


__all__ = [
    "verified_file_asset",
    "verified_text_asset",
]
