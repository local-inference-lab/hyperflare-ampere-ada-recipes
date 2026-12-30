# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for EXL3 checkpoint metadata and pack geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import pytest

from hyperflare_ampere_ada_recipes.components.exl3_metadata import EXL3_MUL1_SENTINEL


def _draft_module_names(layers):
    return ["fc"] + [
        f"layers.{layer}.{group}.{projection}_proj"
        for layer in range(layers)
        for group, projection in (
            ("self_attn", "q"), ("self_attn", "k"), ("self_attn", "v"), ("self_attn", "o"),
            ("mlp", "gate"), ("mlp", "up"), ("mlp", "down"),
        )
    ]


def _draft_storage(names):
    return {
        module: {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
            "stored_tensors": {f"{module}.trellis": {"shape": [2, 3, 64], "n_bytes": 768}},
        }
        for module in names
    }



def _header_tensor(dtype, shape):
    return {"dtype": dtype, "shape": shape, "data_offsets": [0, 2 * math.prod(shape)]}


def _write_header(path: Path, tensors: dict) -> None:
    header = {"__metadata__": {"format": "pt"}, **tensors}
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded)


def test_read_safetensors_headers_reads_indexed_and_single_packs(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    indexed = tmp_path / "indexed"
    indexed.mkdir()
    first = {
        "model.language_model.layers.0.self_attn.q_proj.trellis": {
            "dtype": "I16",
            "shape": [2, 3, 64],
            "data_offsets": [0, 768],
        }
    }
    second = {
        "model.vision_tower.norm.weight": {
            "dtype": "F16",
            "shape": [4],
            "data_offsets": [0, 8],
        }
    }
    _write_header(indexed / "model-00001-of-00002.safetensors", first)
    _write_header(indexed / "model-00002-of-00002.safetensors", second)
    (indexed / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 776},
                "weight_map": {
                    "model.language_model.layers.0.self_attn.q_proj.trellis": "model-00001-of-00002.safetensors",
                    "model.vision_tower.norm.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    entries = read_safetensors_headers(indexed)
    assert entries == {
        "model.language_model.layers.0.self_attn.q_proj.trellis": ((2, 3, 64), 768),
        "model.vision_tower.norm.weight": ((4,), 8),
    }

    single = tmp_path / "single"
    single.mkdir()
    _write_header(single / "model.safetensors", second)
    assert read_safetensors_headers(single) == {
        "model.vision_tower.norm.weight": ((4,), 8)
    }

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "missing.safetensors"}}), encoding="utf-8"
    )
    assert read_safetensors_headers(incomplete) is None


def test_read_safetensors_headers_rejects_truncated_header(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    (tmp_path / "model.safetensors").write_bytes(b"\x20\x00")
    with pytest.raises(ValueError, match="truncated safetensors header"):
        read_safetensors_headers(tmp_path)


def test_tensor_storage_entries_preserves_missing_shape():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import tensor_storage_entries

    entries = tensor_storage_entries(
        {
            "proj": {
                "stored_tensors": {
                    "proj.trellis": {"shape": [2, 3, 64], "n_bytes": 768},
                    "proj.norm.weight": {"n_bytes": 12},
                }
            }
        }
    )
    assert entries == {
        "proj.trellis": ((2, 3, 64), 768),
        "proj.norm.weight": (None, 12),
    }


def test_exl3_bits_and_sentinel_validation():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        EXL3_DENSE_BITS,
        EXL3_MUL1_SENTINEL,
        exl3_bits_from_shape,
        validate_mul1_sentinel_value,
    )

    assert exl3_bits_from_shape((2, 3, 56), name="proj", allowed=EXL3_DENSE_BITS) == 3.5
    validate_mul1_sentinel_value(EXL3_MUL1_SENTINEL | (1 << 32), name="proj.mul1")
    with pytest.raises(ValueError, match="3D"):
        exl3_bits_from_shape((2, 64), name="bad.trellis", allowed=EXL3_DENSE_BITS)


def test_exl3_pack_geometry_groups_and_decodes_widths():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import Exl3PackGeometry

    entries = {
        "text.a.trellis": ((2, 3, 48), 100),
        "text.a.mul1": ((), 4),
        "text.b.trellis": ((2, 3, 56), 200),
        "text.bad.trellis": ((2, 64), 8),
        "vision.v.trellis": ((2, 3, 96), 300),
        "ignored.weight": ((4,), 999),
    }

    def classify(name: str):
        if name.startswith("text."):
            return "text"
        if name.startswith("vision."):
            return "vision"
        return None

    geometry = Exl3PackGeometry.from_entries(entries, classify)
    assert geometry.tensors == len(entries)
    assert geometry.stored_bytes == sum(nbytes for _, nbytes in entries.values())
    assert geometry.groups == ("text", "vision")
    text = geometry.group("text")
    assert text.tensors == 4
    assert text.stored_bytes == 312
    assert dict(text.trellis_widths) == {48: 1, 56: 1}
    assert text.bitrates == (3, 3.5)
    assert text.invalid_trellis == 1
    vision = geometry.group("vision")
    assert vision.tensors == 1
    assert vision.stored_bytes == 300
    assert dict(vision.trellis_widths) == {96: 1}
    assert vision.bitrates == (6,)
    assert vision.invalid_trellis == 0

    with pytest.raises(ValueError, match="unsupported.*bad.trellis|bad.trellis.*unsupported"):
        Exl3PackGeometry.from_entries(
            {"text.bad.trellis": ((2, 3, 144), 1)}, classify
        )


def test_validate_exl3_modules_checks_projection_metadata():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        EXL3_MUL1_SENTINEL,
        validate_exl3_modules,
    )

    def module(**overrides):
        value = {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
            "stored_tensors": {"proj.trellis": {"shape": [2, 3, 64]}},
        }
        value.update(overrides)
        return value

    storage = {
        "proj": module(),
        "norm": {"stored_tensors": {"norm.weight": {"shape": [4]}}},
    }
    assert validate_exl3_modules(storage) == ("proj",)

    for bad, field in (
        (module(quant_format="mcg"), "quant_format"),
        (module(bits_per_weight=2.6), "bits_per_weight"),
        (module(mul1_multiplier=0), "mul1_multiplier"),
        (module(stored_tensors={"proj.trellis": {"shape": [2, 3, 80]}}), "trellis"),
        (module(stored_tensors={"proj.trellis": {"shape": [2, 64]}}), "trellis"),
        ({"stored_tensors": {"proj.trellis": {"shape": [2, 3, 64]}}}, "quant_format"),
    ):
        with pytest.raises(ValueError, match=field):
            validate_exl3_modules({"proj": bad})


def test_exl3_component_reuses_torch_free_metadata_definitions():
    import torch

    from hyperflare_ampere_ada_recipes.components import exl3
    from hyperflare_ampere_ada_recipes.components import exl3_metadata

    assert exl3.EXL3_MUL1_SENTINEL is exl3_metadata.EXL3_MUL1_SENTINEL
    assert exl3.EXL3_DENSE_BITS is exl3_metadata.EXL3_DENSE_BITS
    assert exl3._normalize_exl3_bits is exl3_metadata._normalize_exl3_bits
    assert exl3.exl3_bits_from_trellis(
        torch.zeros((2, 3, 56), dtype=torch.int16), allowed=exl3.EXL3_DENSE_BITS
    ) == 3.5
    exl3.validate_mul1_sentinel(
        torch.tensor(exl3.EXL3_MUL1_SENTINEL, dtype=torch.int64), name="proj.mul1"
    )


def test_draft_config_validates_exl3_module_layout():
    from tests.test_muse_glimmer_dflash2 import _sample_draft_dict, _sample_target_config

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    storage = _draft_storage(_draft_module_names(5))
    raw = _sample_draft_dict(fmt="exl3")
    raw["quantization_config"]["tensor_storage"] = storage
    target = _sample_target_config()
    assert DraftConfig.from_dict(raw, target).weights_format == "exl3"

    for broken, match in (
        (dict(list(storage.items())[:-1]), "missing.*layers.4.mlp.down_proj"),
        (dict(storage, fc=dict(storage["fc"], mul1_multiplier=0)), "fc.*mul1_multiplier"),
        ({f"bogus.{i}": e for i, e in enumerate(storage.values())}, "missing.*fc"),
    ):
        raw = _sample_draft_dict(fmt="exl3")
        raw["quantization_config"]["tensor_storage"] = broken
        with pytest.raises(ValueError, match=match):
            DraftConfig.from_dict(raw, target)

    raw = _sample_draft_dict(fmt="exl3")
    with pytest.raises(ValueError, match="missing"):
        DraftConfig.from_dict(
            raw,
            target,
            sidecar_quant={
                "quant_method": "exl3",
                "tensor_storage": dict(list(storage.items())[:-1]),
            },
        )


def test_draft_config_without_a_sidecar_keeps_the_exl3_format():
    from tests.test_muse_glimmer_dflash2 import _sample_draft_dict, _sample_target_config

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    raw = _sample_draft_dict(fmt="exl3")
    assert "tensor_storage" not in raw["quantization_config"]
    assert DraftConfig.from_dict(raw, _sample_target_config()).weights_format == "exl3"


_HIDDEN = 6656
_INTERMEDIATE = 19968
_VOCAB = 202048
_LAYERS = 52
_ITEMSIZE = {"BF16": 2, "F16": 2, "I16": 2, "I32": 4}
_ROW = ("q", "k", "v", "gate", "o", "mlp_gate", "mlp_up", "mlp_down")
_ROW_PATH = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "gate": "self_attn.gate_proj",
    "o": "self_attn.o_proj",
    "mlp_gate": "mlp.gate_proj",
    "mlp_up": "mlp.up_proj",
    "mlp_down": "mlp.down_proj",
}
_ROW_BLOCKS = {
    "q": (416, 256),
    "k": (416, 16),
    "v": (416, 16),
    "gate": (416, 256),
    "o": (256, 416),
    "mlp_gate": (416, 1248),
    "mlp_up": (416, 1248),
    "mlp_down": (1248, 416),
}
_MIXED_WIDTH_ROWS = (
    (8, (80, 80, 80, 80, 96, 64, 64, 64)),
    (5, (64, 64, 64, 64, 96, 64, 64, 64)),
    (5, (96, 96, 96, 96, 96, 64, 64, 64)),
    (3, (96, 96, 96, 96, 96, 48, 48, 56)),
    (3, (64, 64, 64, 64, 96, 56, 56, 64)),
    (3, (96, 96, 96, 96, 96, 64, 64, 80)),
    (3, (80, 80, 80, 80, 96, 56, 56, 64)),
    (2, (64, 64, 64, 64, 96, 56, 56, 56)),
    (2, (96, 96, 96, 96, 80, 48, 48, 56)),
    (2, (64, 64, 64, 64, 80, 48, 48, 56)),
    (2, (64, 64, 64, 64, 96, 64, 64, 80)),
    (1, (56, 56, 56, 56, 80, 48, 48, 56)),
    (1, (56, 56, 56, 56, 80, 48, 48, 80)),
    (1, (56, 56, 56, 56, 96, 48, 48, 64)),
    (1, (96, 96, 96, 96, 80, 48, 48, 64)),
    (1, (56, 56, 56, 56, 96, 56, 56, 56)),
    (1, (64, 64, 64, 64, 80, 56, 56, 56)),
    (1, (64, 64, 64, 64, 96, 48, 48, 48)),
    (1, (80, 80, 80, 80, 80, 48, 48, 48)),
    (1, (64, 64, 64, 64, 80, 48, 48, 48)),
    (1, (64, 64, 64, 64, 80, 56, 56, 64)),
    (1, (80, 80, 80, 80, 96, 80, 80, 80)),
    (1, (64, 64, 64, 64, 96, 80, 80, 80)),
    (1, (80, 80, 80, 80, 96, 64, 64, 56)),
    (1, (96, 96, 96, 96, 96, 56, 56, 64)),
)
_THREE_WIDTH_ROWS = (
    (23, (80, 80, 80, 80, 96, 80, 80, 80)),
    (11, (80, 80, 80, 80, 80, 80, 80, 80)),
    (6, (80, 80, 80, 80, 96, 64, 64, 80)),
    (6, (96, 96, 96, 96, 96, 80, 80, 80)),
    (2, (80, 80, 80, 80, 96, 80, 80, 96)),
    (1, (80, 80, 80, 80, 80, 64, 64, 80)),
    (1, (80, 80, 80, 80, 80, 64, 64, 96)),
    (1, (80, 80, 80, 80, 96, 96, 96, 96)),
    (1, (64, 64, 64, 64, 80, 80, 80, 80)),
)
_EXPECTED = {
    "mixed_widths": {"stored": 17_745_280_576, "text": 16_294_852_996, "vision": 1_450_427_580},
    "three_widths": {"stored": 20_892_237_376, "text": 19_441_809_796, "vision": 1_450_427_580},
}
_EXPECTED_WIDTHS = {
    "mixed_widths": {48: 31, 56: 53, 64: 152, 80: 79, 96: 102},
    "three_widths": {64: 20, 80: 328, 96: 69},
}


def _exl3_linear(prefix, in_blocks, out_blocks, width, *, bias=False):
    result = {
        f"{prefix}.trellis": ("I16", (in_blocks, out_blocks, width)),
        f"{prefix}.suh": ("F16", (in_blocks * 16,)),
        f"{prefix}.svh": ("F16", (out_blocks * 16,)),
        f"{prefix}.mul1": ("I32", ()),
    }
    if bias:
        result[f"{prefix}.bias"] = ("F16", (out_blocks * 16,))
    return result


def _vision_layout():
    tensors = {}
    for block in range(50):
        base = f"model.vision_tower.layers.{block}"
        for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"):
            tensors.update(_exl3_linear(f"{base}.{name}", 96, 96, 96, bias=True))
        tensors.update(_exl3_linear(f"{base}.mlp.fc1", 96, 560, 96, bias=True))
        tensors.update(_exl3_linear(f"{base}.mlp.fc2", 560, 96, 96, bias=True))
        for norm in ("norm1", "norm2"):
            for kind in ("weight", "bias"):
                tensors[f"{base}.{norm}.{kind}"] = ("F16", (1536,))
    for norm in ("ln_pre", "ln_post"):
        for kind in ("weight", "bias"):
            tensors[f"model.vision_tower.{norm}.{kind}"] = ("F16", (1536,))
    tensors["model.vision_tower.patch_embedder.patch_embedding.weight"] = ("F16", (1536, 1176))
    tensors["model.vision_tower.patch_embedder.position_embedding_table.weight"] = ("BF16", (1024, 1536))
    tensors.update(_exl3_linear("model.vision_adapter.fc1", 384, 256, 96))
    tensors.update(_exl3_linear("model.vision_adapter.fc2", 256, 256, 96))
    tensors.update(_exl3_linear("model.vision_projection", 256, 416, 96))
    return tensors


def pack_layout(pack):
    rows = _MIXED_WIDTH_ROWS if pack == "mixed_widths" else _THREE_WIDTH_ROWS
    assert sum(count for count, _ in rows) == _LAYERS
    tensors = {
        "model.language_model.embed_tokens.weight": ("BF16", (_VOCAB, _HIDDEN)),
        "model.language_model.norm.weight": ("BF16", (_HIDDEN,)),
        "lm_head.trellis": ("I16", (416, 12_632, 96)),
        "lm_head.suh": ("F16", (_HIDDEN,)),
        "lm_head.svh": ("F16", (202_112,)),
        "lm_head.mul1": ("I32", ()),
    }
    layer = 0
    for count, widths in rows:
        for _ in range(count):
            base = f"model.language_model.layers.{layer}"
            for name, width in zip(_ROW, widths):
                in_blocks, out_blocks = _ROW_BLOCKS[name]
                tensors.update(_exl3_linear(f"{base}.{_ROW_PATH[name]}", in_blocks, out_blocks, width))
            for norm in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                tensors[f"{base}.{norm}.weight"] = ("BF16", (_HIDDEN,))
            layer += 1
    tensors.update(_vision_layout())
    return tensors


def _nbytes(dtype, shape):
    size = _ITEMSIZE[dtype]
    for dim in shape:
        size *= dim
    return size


def _entries(layout):
    return {name: (shape, _nbytes(dtype, shape)) for name, (dtype, shape) in layout.items()}


def _quantization(pack):
    return {
        "quant_method": "exl3",
        "bits": 4.0 if pack == "mixed_widths" else 5.0,
        "head_bits": 6,
        "codebook": "mul1",
        "vision_bits": 6,
    }


def _config(pack):
    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "quantization_config": _quantization(pack),
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": _HIDDEN,
            "intermediate_size": _INTERMEDIATE,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": _LAYERS,
            "vocab_size": _VOCAB,
            "sliding_window": 2048,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "max_position_embeddings": 1_048_576,
        },
    }


def _write_checkpoint(root, pack, extra=None):
    """Write a synthetic checkpoint; ``extra`` maps tensor names to ``(dtype, shape)`` in shard 1."""
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(_config(pack)), encoding="utf-8")
    layout = pack_layout(pack)
    names = sorted(layout)
    shards = {
        "model-00001-of-00002.safetensors": list(names[: len(names) // 2]),
        "model-00002-of-00002.safetensors": list(names[len(names) // 2 :]),
    }
    for name in sorted(extra or {}):
        dtype, shape = extra[name]
        layout[name] = (dtype, shape)
        shards["model-00001-of-00002.safetensors"].append(name)
    weight_map = {}
    total = 0
    for shard, members in shards.items():
        header = {"__metadata__": {"format": "pt"}}
        offset = 0
        for name in members:
            dtype, shape = layout[name]
            size = _nbytes(dtype, shape)
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [offset, offset + size],
            }
            offset += size
            weight_map[name] = shard
        total += offset
        encoded = json.dumps(header).encode("utf-8")
        (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return total


def _test_tensor_group(name):
    if name.startswith("model.language_model.") or name.startswith("lm_head."):
        return "text"
    if name.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
        return "vision"
    return None


@pytest.mark.parametrize("pack", ("mixed_widths", "three_widths"))
def test_synthetic_pack_layouts_and_byte_inspection(tmp_path: Path, pack: str):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import Exl3PackGeometry
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    layout = pack_layout(pack)
    geometry = Exl3PackGeometry.from_entries(_entries(layout), _test_tensor_group)
    assert geometry.tensors == 3596
    assert geometry.stored_bytes == _EXPECTED[pack]["stored"]
    assert geometry.groups == ("text", "vision")
    text = geometry.group("text")
    vision = geometry.group("vision")
    assert text.tensors == 1878 and text.stored_bytes == _EXPECTED[pack]["text"]
    assert vision.tensors == 1718 and vision.stored_bytes == _EXPECTED[pack]["vision"]
    assert dict(text.trellis_widths) == _EXPECTED_WIDTHS[pack]
    assert dict(vision.trellis_widths) == {96: 303}
    assert text.invalid_trellis == vision.invalid_trellis == 0

    root = tmp_path / pack
    assert _write_checkpoint(root, pack) == _EXPECTED[pack]["stored"]
    cfg = ModelConfig.load(root)
    stored, device, mapped = _inspect_exl3_byte_sizes(root, cfg)
    assert stored == _EXPECTED[pack]["stored"]
    assert device == _EXPECTED[pack]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES


def test_inspection_rejects_invalid_sidecar_module(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "invalid-module"
    _write_checkpoint(root, "mixed_widths")
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        "lm_head": {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "mul1_multiplier": 0,
            "stored_tensors": {"lm_head.trellis": {"shape": [2, 3, 64], "n_bytes": 768}},
        }
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    with pytest.raises(UsageError, match="lm_head.*mul1_multiplier"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_inspection_rejects_unsupported_header_trellis_width(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    (tmp_path / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model.safetensors",
        {
            "model.language_model.layers.0.self_attn.q_proj.trellis": {
                "dtype": "I16",
                "shape": [2, 3, 144],
                "data_offsets": [0, 768],
            }
        },
    )
    with pytest.raises(UsageError, match="q_proj.trellis.*unsupported|unsupported.*q_proj.trellis"):
        _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))


def test_sidecar_byte_path_and_embedded_draft_reader(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import EXL3_MUL1_SENTINEL
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import INT4_CONTEXT_KV_EXTRA_BYTES
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_bytes,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "sidecar"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    embed = "model.language_model.embed_tokens.weight"
    trellis = "model.language_model.layers.0.self_attn.q_proj.trellis"
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        "embed": {"stored_tensors": {embed: {"shape": [2, 3], "n_bytes": 100}}},
        "proj": {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
            "stored_tensors": {trellis: {"shape": [2, 3, 64], "n_bytes": 768}},
        },
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 10_000}, "weight_map": {}}), encoding="utf-8"
    )
    assert _inspect_exl3_byte_sizes(root, ModelConfig.load(root)) == (10_000, 768, 100)

    assistant = tmp_path / "embedded" / "assistant"
    assistant.mkdir(parents=True)
    (assistant / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fractional_q4"}}), encoding="utf-8"
    )
    _write_header(
        assistant / "model.safetensors",
        {"weight": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
    )
    assert _inspect_embedded_draft_bytes(assistant.parent) == 4 + INT4_CONTEXT_KV_EXTRA_BYTES


def test_header_reader_falls_back_to_a_single_shard_when_indexed_shards_are_missing(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    _write_header(tmp_path / "model.safetensors", {"a": _header_tensor("F16", [2])})
    assert read_safetensors_headers(tmp_path) == {"a": ((2,), 4)}


def test_embedded_draft_reader_sums_globbed_shards_without_an_index(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_embedded_draft_bytes

    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}", encoding="utf-8")
    _write_header(
        assistant / "model-00001-of-00002.safetensors", {"a": _header_tensor("F16", [2])}
    )
    _write_header(
        assistant / "model-00002-of-00002.safetensors", {"b": _header_tensor("F16", [3])}
    )
    assert _inspect_embedded_draft_bytes(tmp_path) == 4 + 6


def test_inspection_rejects_shaped_trellis_sidecar_without_module_declarations(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "undeclared"
    _write_checkpoint(root, "mixed_widths")
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        "model.language_model.layers.0.self_attn.q_proj": {
            "stored_tensors": {
                "model.language_model.layers.0.self_attn.q_proj.trellis": {
                    "shape": [2, 3, 64],
                    "n_bytes": 768,
                }
            }
        }
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    with pytest.raises(UsageError, match="q_proj.*quant_format"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


@pytest.mark.parametrize("shape", ([2, 64], [2, 3, 12]))
def test_inspection_rejects_malformed_header_trellis_shapes(tmp_path: Path, shape):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    (tmp_path / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model.safetensors",
        {
            "model.language_model.layers.0.self_attn.q_proj.trellis": {
                "dtype": "I16",
                "shape": shape,
                "data_offsets": [0, 768],
            }
        },
    )
    with pytest.raises(UsageError, match="q_proj.trellis"):
        _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))


def test_header_totals_ignore_an_unreadable_sidecar(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "bad-sidecar"
    total = _write_checkpoint(root, "three_widths")
    (root / "quantization_config.json").write_text("{not json", encoding="utf-8")
    stored, _, _ = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total


@pytest.mark.parametrize("shape", ([2, 3, 64.9], [2, 3, "64"], [2, 3, True]))
def test_non_integer_shape_dimensions_are_rejected(shape, tmp_path):
    shard = _write_shard(tmp_path / "model.safetensors", shape)
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        read_shard_headers,
        tensor_storage_entries,
        validate_exl3_modules,
    )

    with pytest.raises(ValueError, match="malformed safetensors entry 'a'"):
        read_shard_headers([shard])
    with pytest.raises(ValueError, match="integers"):
        tensor_storage_entries({"proj": {"stored_tensors": {"proj.trellis": {"shape": shape}}}})
    with pytest.raises(ValueError, match="invalid shape"):
        validate_exl3_modules(
            {
                "proj": {
                    "quant_format": "exl3",
                    "bits_per_weight": 4,
                    "mul1_multiplier": EXL3_MUL1_SENTINEL,
                    "stored_tensors": {"proj.trellis": {"shape": shape}},
                }
            }
        )


def test_duplicate_tensor_names_across_shards_are_rejected(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    first = tmp_path / "model-00001-of-00002.safetensors"
    second = tmp_path / "model-00002-of-00002.safetensors"
    _write_header(first, {"a": _header_tensor("F16", [2])})
    _write_header(second, {"a": _header_tensor("F16", [2])})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": first.name, "b": second.name}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate.*'a'"):
        read_safetensors_headers(tmp_path)


def test_indexed_headers_without_text_tensors_fall_back_to_the_single_shard(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    (tmp_path / "config.json").write_text(json.dumps(_config("three_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model-00001-of-00002.safetensors",
        {"model.vision_tower.patch.weight": _header_tensor("F16", [10])},
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"model.vision_tower.patch.weight": "model-00001-of-00002.safetensors"}}
        ),
        encoding="utf-8",
    )
    embed = "model.language_model.embed_tokens.weight"
    _write_header(tmp_path / "model.safetensors", {embed: _header_tensor("F16", [4])})
    assert read_safetensors_headers(tmp_path) is not None
    stored, device, mapped = _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))
    assert (stored, device, mapped) == (8, 0, 8)


def test_embedded_draft_reader_reports_malformed_globbed_headers(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_embedded_draft_bytes

    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}", encoding="utf-8")
    (assistant / "model-00001-of-00002.safetensors").write_bytes(b"\x00")
    with pytest.raises(UsageError, match="truncated"):
        _inspect_embedded_draft_bytes(tmp_path)


def _write_shard(path, shape):
    _write_header(path, {"a": {"dtype": "I16", "shape": shape, "data_offsets": [0, 8]}})
    return path


def test_embedded_draft_with_missing_indexed_shards_returns_the_default(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DEFAULT_DRAFT_BYTES
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_embedded_draft_bytes

    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}", encoding="utf-8")
    (assistant / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    _write_header(assistant / "model.safetensors", {"a": _header_tensor("F16", [2])})
    assert _inspect_embedded_draft_bytes(tmp_path) == DEFAULT_DRAFT_BYTES


def test_sidecar_duplicate_tensor_names_keep_every_stored_byte(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "duplicates"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    name = "model.language_model.layers.0.input_layernorm.weight"
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        "first": {"stored_tensors": {name: {"n_bytes": 4}}},
        "second": {"stored_tensors": {name: {"n_bytes": 6}}},
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    assert _inspect_exl3_byte_sizes(root, ModelConfig.load(root)) == (10, 10, _EMBEDDING_BF16_BYTES)


def test_indexed_headers_with_zero_text_bytes_fall_back_to_the_single_shard(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    (tmp_path / "config.json").write_text(json.dumps(_config("three_widths")), encoding="utf-8")
    empty = "model.language_model.norm.weight"
    _write_header(
        tmp_path / "model-00001-of-00002.safetensors",
        {empty: {"dtype": "F16", "shape": [0], "data_offsets": [0, 0]}},
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {empty: "model-00001-of-00002.safetensors"}}), encoding="utf-8"
    )
    embed = "model.language_model.embed_tokens.weight"
    _write_header(tmp_path / "model.safetensors", {embed: _header_tensor("F16", [4])})
    assert _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path)) == (8, 0, 8)


def test_header_totals_ignore_an_unreadable_sidecar_file(tmp_path: Path, monkeypatch):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "locked-sidecar"
    total = _write_checkpoint(root, "three_widths")
    (root / "quantization_config.json").write_text("{}", encoding="utf-8")
    read_text = Path.read_text

    def failing_read_text(self, *args, **kwargs):
        if self.name == "quantization_config.json":
            raise OSError("permission denied")
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", failing_read_text)
    stored, _, _ = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total


def test_inspection_ignores_an_invalid_vision_trellis_without_text_tensors(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    (tmp_path / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model.safetensors",
        {"model.vision_tower.encoder.trellis": {"dtype": "I16", "shape": [2, 3, 12], "data_offsets": [0, 144]}},
    )
    stored, device, mapped = _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))
    assert mapped == _EMBEDDING_BF16_BYTES
    assert device > 0
    assert stored == device + mapped


def test_inspection_accepts_an_unused_vision_trellis_outside_dense_bits(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    extra = {"model.vision_adapter.fc3.trellis": ("I16", (7, 3, 112))}
    root = tmp_path / "vision-7bpw"
    added = _nbytes("I16", (7, 3, 112))
    written = _write_checkpoint(root, "mixed_widths", extra=extra)
    assert written == _EXPECTED["mixed_widths"]["stored"] + added
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == _EXPECTED["mixed_widths"]["stored"] + added
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES


def test_inspection_accepts_a_declared_vision_module_outside_dense_bits(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "vision-7bpw-sidecar"
    total = _write_checkpoint(root, "mixed_widths")
    prefix = "model.vision_tower.layers.0.attn.q_proj"
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        prefix: {
            "quant_format": "exl3",
            "bits_per_weight": 7,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
            "stored_tensors": {
                f"{prefix}.trellis": {"shape": [96, 96, 112], "n_bytes": 96 * 96 * 112 * 2}
            },
        }
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES


def test_pack_geometry_skip_and_allowed_parameters():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import Exl3PackGeometry

    def classify(name):
        return name.split(".", 1)[0]

    entries = {"vision.a.trellis": ((2, 3, 112), 1), "text.a.trellis": ((2, 3, 80), 1)}
    geometry = Exl3PackGeometry.from_entries(
        entries,
        classify,
        reject_invalid_trellis=True,
        skip=lambda n: n.startswith("vision."),
    )
    assert geometry.group("vision").bitrates == ()
    assert dict(geometry.group("vision").trellis_widths) == {112: 1}
    assert geometry.group("vision").invalid_trellis == 0
    assert geometry.group("text").bitrates == (5,)

    widened = Exl3PackGeometry.from_entries(
        {"a.trellis": ((2, 3, 112), 1)}, classify, reject_invalid_trellis=True, allowed=(7,)
    )
    assert widened.group("a").bitrates == (7,)


def test_inspection_validates_declared_modules_without_headers_or_text_tensors(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "unrecognized"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text(
        json.dumps(
            {
                "tensor_storage": {
                    "lm_head": {
                        "quant_format": "exl3",
                        "bits_per_weight": 4,
                        "mul1_multiplier": 0,
                        "stored_tensors": {"lm_head.trellis": {"shape": [2, 3, 64], "n_bytes": 768}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UsageError, match="lm_head.*mul1_multiplier"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_byte_only_sidecar_keeps_the_base_byte_sum(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "byte-only"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    text = "model.language_model.layers.0.input_layernorm.weight"
    vision = "model.vision_tower.patch.weight"
    (root / "quantization_config.json").write_text(
        json.dumps(
            {
                "tensor_storage": {
                    "a": {"stored_tensors": {text: {"n_bytes": 8}}},
                    "b": {"stored_tensors": {vision: {"n_bytes": -4}}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert _inspect_exl3_byte_sizes(root, ModelConfig.load(root)) == (8, 8, _EMBEDDING_BF16_BYTES)


@pytest.mark.parametrize("index", (b"[]", b"{not json"))
def test_reader_rejects_a_malformed_index_instead_of_using_the_single_shard(tmp_path: Path, index):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    (tmp_path / "model.safetensors.index.json").write_bytes(index)
    _write_header(tmp_path / "model.safetensors", {"a": _header_tensor("F16", [2])})
    with pytest.raises(ValueError, match="malformed safetensors index"):
        read_safetensors_headers(tmp_path)


def test_inspection_accepts_an_invalid_trellis_outside_the_text_tensors(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    (tmp_path / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model.safetensors",
        {"other.trellis": {"dtype": "I16", "shape": [2, 3, 12], "data_offsets": [0, 144]}},
    )
    stored, device, mapped = _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))
    assert mapped == _EMBEDDING_BF16_BYTES
    assert device > 0
    assert stored == device + mapped


@pytest.mark.parametrize(
    ("path", "tensor", "match"),
    (
        ("header", "lm_head.trellis", r"lm_head\.trellis.*width 12"),
        ("header", "model.language_model.layers.0.self_attn.q_proj.trellis", r"q_proj\.trellis.*width 12"),
        ("sidecar", "lm_head", r"lm_head: trellis lm_head\.trellis width 12"),
        (
            "sidecar",
            "model.language_model.layers.0.self_attn.q_proj",
            r"q_proj: trellis .*q_proj\.trellis width 12",
        ),
    ),
)
def test_inspection_rejects_an_invalid_width_on_text_tensors(tmp_path: Path, path, tensor, match):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / path
    if path == "header":
        (root).mkdir()
        (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
        _write_header(
            root / "model.safetensors",
            {tensor: {"dtype": "I16", "shape": [2, 3, 12], "data_offsets": [0, 144]}},
        )
    else:
        _write_checkpoint(root, "mixed_widths")
        quant = _quantization("mixed_widths")
        quant["tensor_storage"] = {
            tensor: {
                "quant_format": "exl3",
                "bits_per_weight": 4,
                "mul1_multiplier": EXL3_MUL1_SENTINEL,
                "stored_tensors": {f"{tensor}.trellis": {"shape": [2, 3, 12], "n_bytes": 144}},
            }
        }
        (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    with pytest.raises(UsageError, match=match):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_inspection_accepts_an_unknown_prefix_trellis_outside_dense_bits(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    extra = {"model.audio_tower.enc.trellis": ("I16", (7, 3, 112))}
    root = tmp_path / "unknown-prefix-header"
    added = _nbytes("I16", (7, 3, 112))
    written = _write_checkpoint(root, "mixed_widths", extra=extra)
    assert written == _EXPECTED["mixed_widths"]["stored"] + added
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == _EXPECTED["mixed_widths"]["stored"] + added
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES


def test_inspection_accepts_an_unknown_prefix_sidecar_module_outside_dense_bits(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "unknown-prefix-sidecar"
    total = _write_checkpoint(root, "mixed_widths")
    quant = _quantization("mixed_widths")
    quant["tensor_storage"] = {
        "model.audio_tower.enc": {
            "quant_format": "exl3",
            "bits_per_weight": 7,
            "stored_tensors": {
                "model.audio_tower.enc.trellis": {"shape": [7, 3, 112], "n_bytes": 7 * 3 * 112 * 2}
            },
        }
    }
    (root / "quantization_config.json").write_text(json.dumps(quant), encoding="utf-8")
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES


@pytest.mark.parametrize(
    "entry",
    (
        {"shape": [2, 3, 64], "data_offsets": [0, 768]},
        {"dtype": "I16", "shape": [2, 3, 64], "data_offsets": [0, "768"]},
        {"dtype": "I16", "shape": [2, 3, 64], "data_offsets": [0, float("inf")]},
        {"dtype": "I16", "shape": [2, 3, 64], "data_offsets": [768, 0]},
    ),
)
def test_reader_rejects_malformed_safetensors_entries(tmp_path: Path, entry):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_shard_headers

    _write_header(tmp_path / "model.safetensors", {"a": entry})
    with pytest.raises(ValueError, match="malformed safetensors entry 'a'"):
        read_shard_headers([tmp_path / "model.safetensors"])


@pytest.mark.parametrize("index", ({"weight_map": []}, {"weight_map": {"a": 1}}))
def test_reader_rejects_a_malformed_weight_map(tmp_path: Path, index):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import read_safetensors_headers

    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_header(tmp_path / "model.safetensors", {"a": _header_tensor("F16", [2])})
    with pytest.raises(ValueError, match="weight_map"):
        read_safetensors_headers(tmp_path)


def test_sidecar_without_headers_must_be_an_object(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "list-sidecar"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(UsageError, match="JSON object"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_declared_module_with_a_non_mapping_stored_tensors_is_rejected(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "stored-list"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text(
        json.dumps(
            {
                "tensor_storage": {
                    "lm_head": {
                        "quant_format": "exl3",
                        "bits_per_weight": 4,
                        "mul1_multiplier": EXL3_MUL1_SENTINEL,
                        "stored_tensors": ["lm_head.trellis"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UsageError, match="lm_head.*trellis tensor is required"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


@pytest.mark.parametrize("index", (b"[]", json.dumps({"weight_map": []}).encode()))
def test_embedded_draft_reader_rejects_a_malformed_index(tmp_path: Path, index):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_embedded_draft_bytes

    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}", encoding="utf-8")
    (assistant / "model.safetensors.index.json").write_bytes(index)
    _write_header(assistant / "model.safetensors", {"a": _header_tensor("F16", [2])})
    with pytest.raises(UsageError, match="malformed safetensors index"):
        _inspect_embedded_draft_bytes(tmp_path)


def test_sidecar_without_headers_must_not_be_json_null(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "null-sidecar"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text("null", encoding="utf-8")
    with pytest.raises(UsageError, match="JSON object"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_malformed_declared_sidecar_shape_is_a_usage_error(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "bad-shape"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text(
        json.dumps(
            {
                "tensor_storage": {
                    "m": {
                        "quant_format": "exl3",
                        "bits_per_weight": 4,
                        "mul1_multiplier": EXL3_MUL1_SENTINEL,
                        "stored_tensors": {"m.trellis": {"shape": [2, 3, 64.5], "n_bytes": 768}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UsageError, match="integers"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))

def test_pack_geometry_accepts_embedding_tables_with_signs():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import Exl3PackGeometry

    entries = {
        "model.language_model.embed_tokens.trellis": (
            (202_048, 65 * 26),
            202_048 * 65 * 26 * 2,
        ),
        "model.language_model.embed_tokens.signs": ((26, 256), 26 * 256 * 2),
        "model.language_model.layers.0.self_attn.q_proj.trellis": ((416, 256, 80), 1),
    }
    geometry = Exl3PackGeometry.from_entries(
        entries, _test_tensor_group, reject_invalid_trellis=True
    )
    assert geometry.group("text").embedding_tables == 1
    assert geometry.group("text").invalid_trellis == 0
    assert geometry.group("text").bitrates == (5,)

    without_signs = {name: entry for name, entry in entries.items() if not name.endswith(".signs")}
    with pytest.raises(ValueError, match="expected 3D EXL3 trellis shape"):
        Exl3PackGeometry.from_entries(without_signs, _test_tensor_group, reject_invalid_trellis=True)
    lenient = Exl3PackGeometry.from_entries(without_signs, _test_tensor_group)
    assert lenient.group("text").invalid_trellis == 1
    assert lenient.group("text").embedding_tables == 0


def test_validate_exl3_modules_accepts_embedding_tables():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import validate_exl3_modules

    def module():
        return {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "mul1_multiplier": EXL3_MUL1_SENTINEL,
            "stored_tensors": {"proj.trellis": {"shape": [2, 3, 64]}},
        }

    storage = {
        "model.language_model.embed_tokens": {
            "stored_tensors": {
                "model.language_model.embed_tokens.trellis": {
                    "shape": [202_048, 1_690],
                    "n_bytes": 1,
                },
                "model.language_model.embed_tokens.signs": {"shape": [26, 256], "n_bytes": 2},
            }
        },
        "proj": module(),
    }
    assert validate_exl3_modules(storage) == ("proj",)

    without_signs = {
        "model.language_model.embed_tokens": {
            "stored_tensors": {
                "model.language_model.embed_tokens.trellis": {"shape": [202_048, 1_690]}
            }
        }
    }
    with pytest.raises(ValueError, match="quant_format"):
        validate_exl3_modules(without_signs)


def test_inspection_accepts_a_header_embedding_table(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import Exl3PackGeometry
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    extra = {
        "model.language_model.embed_tokens.trellis": ("I16", (202_048, 1_690)),
        "model.language_model.embed_tokens.signs": ("F16", (26, 256)),
    }
    added = sum(_nbytes(dtype, shape) for dtype, shape in extra.values())
    root = tmp_path / "header-embedding"
    total = _write_checkpoint(root, "mixed_widths", extra=extra)
    assert total == _EXPECTED["mixed_widths"]["stored"] + added
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == _EXPECTED["mixed_widths"]["stored"] + added
    # Only embed_tokens.weight is offloaded; the trellis table stays on device.
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES + added
    assert mapped == _EMBEDDING_BF16_BYTES

    def classify(name: str):
        return "ple" if name.startswith("a.ple.") else _test_tensor_group(name)

    ngram = {
        "a.ple.ngram_embedding.shard_0.trellis": ((131_072, 65 * 8), 1),
        "a.ple.ngram_embedding.shard_0.signs": ((8, 256), 1),
    }
    geometry = Exl3PackGeometry.from_entries(ngram, classify, reject_invalid_trellis=True)
    assert geometry.group("ple").embedding_tables == 1
    assert geometry.group("ple").invalid_trellis == 0
    assert geometry.group("ple").bitrates == ()


@pytest.mark.parametrize("shadowing", (None, {}))
def test_draft_config_null_tensor_storage_falls_back_to_the_sidecar(shadowing):
    from tests.test_muse_glimmer_dflash2 import _sample_draft_dict, _sample_target_config

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    raw = _sample_draft_dict(fmt="exl3")
    raw["quantization_config"]["tensor_storage"] = shadowing
    target = _sample_target_config()
    sidecar = {"tensor_storage": _draft_storage(_draft_module_names(5))}
    assert DraftConfig.from_dict(raw, target, sidecar_quant=sidecar).weights_format == "exl3"

    incomplete = {"tensor_storage": dict(list(sidecar["tensor_storage"].items())[:-1])}
    with pytest.raises(ValueError, match="missing"):
        DraftConfig.from_dict(raw, target, sidecar_quant=incomplete)


def test_draft_config_byte_only_sidecar_keeps_the_exl3_format():
    from tests.test_muse_glimmer_dflash2 import _sample_draft_dict, _sample_target_config

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    raw = _sample_draft_dict(fmt="exl3")
    assert "tensor_storage" not in raw["quantization_config"]
    sidecar = {"tensor_storage": {"fc": {"stored_tensors": {"fc.trellis": {"n_bytes": 768}}}}}
    assert (
        DraftConfig.from_dict(raw, _sample_target_config(), sidecar_quant=sidecar).weights_format
        == "exl3"
    )


def test_validate_exl3_modules_accepts_a_top_level_mul1_codebook():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import validate_exl3_modules

    storage = {
        "proj": {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "stored_tensors": {"proj.trellis": {"shape": [2, 3, 64]}},
        }
    }
    assert validate_exl3_modules(storage, default_codebook="mul1") == ("proj",)
    assert validate_exl3_modules(storage, default_codebook=" MUL1 ") == ("proj",)
    with pytest.raises(ValueError, match="mul1_multiplier"):
        validate_exl3_modules(storage)
    with pytest.raises(ValueError, match="mul1_multiplier"):
        validate_exl3_modules(storage, default_codebook="mcg")


def test_draft_config_accepts_modules_without_per_module_mul1_with_a_mul1_codebook():
    from tests.test_muse_glimmer_dflash2 import _sample_draft_dict, _sample_target_config

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    storage = {
        module: {key: value for key, value in entry.items() if key != "mul1_multiplier"}
        for module, entry in _draft_storage(_draft_module_names(5)).items()
    }
    target = _sample_target_config()
    raw = _sample_draft_dict(fmt="exl3")
    assert raw["quantization_config"]["codebook"] == "mul1"
    raw["quantization_config"]["tensor_storage"] = storage
    assert DraftConfig.from_dict(raw, target).weights_format == "exl3"

    del raw["quantization_config"]["codebook"]
    with pytest.raises(ValueError, match="mul1_multiplier"):
        DraftConfig.from_dict(raw, target)


def test_inspection_accepts_a_sidecar_with_a_top_level_mul1_codebook(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    root = tmp_path / "top-level-codebook"
    total = _write_checkpoint(root, "mixed_widths")
    module = {
        "quant_format": "exl3",
        "bits_per_weight": 4,
        "stored_tensors": {"lm_head.trellis": {"shape": [2, 3, 64], "n_bytes": 768}},
    }
    (root / "quantization_config.json").write_text(
        json.dumps({"quant_method": "exl3", "codebook": "mul1", "tensor_storage": {"lm_head": module}}),
        encoding="utf-8",
    )
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES

    # Without a sidecar codebook the config.json codebook is the default; the
    # module is only rejected when neither source names one.
    without_codebook = {"quant_method": "exl3", "tensor_storage": {"lm_head": module}}
    (root / "quantization_config.json").write_text(json.dumps(without_codebook), encoding="utf-8")
    config = _config("mixed_widths")
    del config["quantization_config"]["codebook"]
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(UsageError, match="mul1_multiplier"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


def test_inspection_reads_the_default_codebook_from_config_json(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    sidecar = {
        "quant_method": "exl3",
        "tensor_storage": {
            "lm_head": {
                "quant_format": "exl3",
                "bits_per_weight": 6,
                "stored_tensors": {"lm_head.trellis": {"shape": [2, 3, 96], "n_bytes": 1152}},
            }
        },
    }
    assert "codebook" not in sidecar

    root = tmp_path / "config-codebook-sidecar"
    root.mkdir()
    config = _config("mixed_widths")
    assert config["quantization_config"]["codebook"] == "mul1"
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "quantization_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    assert _inspect_exl3_byte_sizes(root, ModelConfig.load(root)) == (
        1152,
        1152,
        _EMBEDDING_BF16_BYTES,
    )

    root = tmp_path / "config-codebook-headers"
    total = _write_checkpoint(root, "mixed_widths")
    (root / "quantization_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    stored, device, mapped = _inspect_exl3_byte_sizes(root, ModelConfig.load(root))
    assert stored == total
    assert device == _EXPECTED["mixed_widths"]["text"] - _EMBEDDING_BF16_BYTES
    assert mapped == _EMBEDDING_BF16_BYTES

    del config["quantization_config"]["codebook"]
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(UsageError, match="lm_head.*mul1_multiplier"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


@pytest.mark.parametrize("bad", ("abc", None, 768.5, True))
def test_byte_only_sidecar_with_a_non_integer_n_bytes_is_a_usage_error(tmp_path: Path, bad):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    root = tmp_path / "bad-n-bytes"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    (root / "quantization_config.json").write_text(
        json.dumps(
            {
                "tensor_storage": {
                    "a": {"stored_tensors": {"model.language_model.norm.weight": {"n_bytes": bad}}}
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(UsageError, match="invalid n_bytes"):
        _inspect_exl3_byte_sizes(root, ModelConfig.load(root))


@pytest.mark.parametrize("bad", ("abc", None, 768.5, True, "7.5", [], {}))
def test_tensor_storage_entries_and_bytes_reject_non_integer_counts(bad):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        tensor_storage_bytes,
        tensor_storage_entries,
    )

    storage = {"proj": {"stored_tensors": {"proj.trellis": {"shape": [2, 3, 64], "n_bytes": bad}}}}
    with pytest.raises(ValueError, match="invalid n_bytes"):
        tensor_storage_entries(storage)
    with pytest.raises(ValueError, match="invalid n_bytes"):
        tensor_storage_bytes(storage)


@pytest.mark.parametrize("good", (768, "768", " 768 ", 0, -4, 768.0, 0.0))
def test_stored_byte_count_keeps_integer_inputs(good):
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        stored_byte_count,
        tensor_storage_bytes,
    )

    assert stored_byte_count("a", {"n_bytes": good}) == int(good)
    assert stored_byte_count("a", {}) == 0
    assert tensor_storage_bytes({"proj": {"stored_tensors": {"a": {"n_bytes": good}}}}) == int(good)


def test_inspection_rejects_an_embedding_table_without_the_bf16_weight(tmp_path: Path):
    from ignition.errors import UsageError

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import _inspect_exl3_byte_sizes

    (tmp_path / "config.json").write_text(json.dumps(_config("mixed_widths")), encoding="utf-8")
    _write_header(
        tmp_path / "model.safetensors",
        {
            "model.language_model.embed_tokens.trellis": {
                "dtype": "I16",
                "shape": [202_048, 1_690],
                "data_offsets": [0, 202_048 * 1_690 * 2],
            },
            "model.language_model.embed_tokens.signs": {
                "dtype": "F16",
                "shape": [26, 256],
                "data_offsets": [202_048 * 1_690 * 2, 202_048 * 1_690 * 2 + 26 * 256 * 2],
            },
        },
    )
    with pytest.raises(UsageError, match=r"requires the BF16 `model\.language_model\.embed_tokens\.weight`"):
        _inspect_exl3_byte_sizes(tmp_path, ModelConfig.load(tmp_path))


def test_validate_exl3_modules_accepts_a_signs_sibling_in_another_module():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import validate_exl3_modules

    storage = {
        "model.language_model.embed_tokens": {
            "stored_tensors": {
                "model.language_model.embed_tokens.trellis": {"shape": [202_048, 1_690], "n_bytes": 1}
            }
        },
        "model.language_model.embed_tokens.signs": {
            "stored_tensors": {
                "model.language_model.embed_tokens.signs": {"shape": [26, 256], "n_bytes": 2}
            }
        },
    }
    assert validate_exl3_modules(storage) == ()


def test_validate_exl3_modules_skips_projection_fields_on_an_embedding_only_module():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import validate_exl3_modules

    storage = {
        "model.language_model.embed_tokens": {
            "quant_format": "exl3",
            "bits_per_weight": 4,
            "stored_tensors": {
                "model.language_model.embed_tokens.trellis": {
                    "shape": [202_048, 1_690],
                    "n_bytes": 1,
                },
                "model.language_model.embed_tokens.signs": {"shape": [26, 256], "n_bytes": 2},
            },
        }
    }
    assert validate_exl3_modules(storage) == ()


def test_embedding_table_detection_requires_embed_in_the_tensor_stem():
    from hyperflare_ampere_ada_recipes.components.exl3_metadata import (
        Exl3PackGeometry,
        validate_exl3_modules,
    )

    prefix = "model.language_model.layers.0.self_attn.q_proj.alt"
    entries = {f"{prefix}.trellis": ((4, 64), 1), f"{prefix}.signs": ((26, 256), 1)}
    with pytest.raises(ValueError, match="expected 3D EXL3 trellis shape"):
        Exl3PackGeometry.from_entries(entries, _test_tensor_group, reject_invalid_trellis=True)
    lenient = Exl3PackGeometry.from_entries(entries, _test_tensor_group)
    assert lenient.group("text").invalid_trellis == 1
    assert lenient.group("text").embedding_tables == 0
    with pytest.raises(ValueError, match="quant_format"):
        validate_exl3_modules({prefix: {"stored_tensors": {
            f"{prefix}.trellis": {"shape": [4, 64]}, f"{prefix}.signs": {"shape": [26, 256]}
        }}})
