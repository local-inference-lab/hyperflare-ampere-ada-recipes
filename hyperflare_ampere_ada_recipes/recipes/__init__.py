# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Model recipe registry for NVIDIA Ampere (SM80/SM86) and Ada (SM89) GPUs."""

from pathlib import Path

from ignition.declaration import Recipe
from ignition.registry import (
    ResolvedModel,
    aliases as _aliases,
    resolve as _resolve,
)

from .mistral5 import RECIPE as MISTRAL5_RECIPE
from .muse_glimmer.recipe import RECIPE as MUSE_GLIMMER_RECIPE


def recipes() -> tuple[Recipe, ...]:
    """Return registered Ampere/Ada model recipes."""
    return (MUSE_GLIMMER_RECIPE, MISTRAL5_RECIPE)


def aliases() -> tuple[str, ...]:
    """Return all checkpoint aliases declared by registered recipes."""
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    """Resolve a model alias, repository id, or checkpoint directory."""
    return _resolve(model, hub_cache, recipes=recipes())
