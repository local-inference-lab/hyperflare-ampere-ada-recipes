# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU and opt-in CUDA verification tests for Muse Glimmer DFlash2 on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from ignition import planning

from hyperflare_ampere_ada_recipes import recipes as recipe_registry
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import (
    DEFAULT_DRAFT_BYTES,
    DEFAULT_DRAFT_CONTEXT_BYTES,
    DraftConfig,
    has_draft_checkpoint_files,
)
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE


def _sample_target_config() -> ModelConfig:
    return ModelConfig.from_dict(
        {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_activation": "silu",
                "attention_bias": False,
                "tie_word_embeddings": False,
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "num_hidden_layers": 52,
                "vocab_size": 202048,
                "sliding_window": 2048,
                "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
                "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "eos_token_id": 200001,
                "max_position_embeddings": 1048576,
            },
            "quantization_config": {
                "quant_method": "fractional_q4",
                "bits": 4,
                "group_size": 256,
            },
        }
    )


def _sample_draft_dict(*, fmt: str = "int4") -> dict:
    raw: dict = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048,
        "num_target_layers": 52,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 5,
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    if fmt == "int4":
        raw["quantization_config"] = {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
            "format": "packed",
        }
    elif fmt == "nvfp4":
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        }
    elif fmt == "exl3":
        raw["quantization_config"] = {
            "quant_method": "exl3",
            "codebook": "mul1",
            "bits": 4.0,
        }
    elif fmt == "bf16":
        pass
    return raw


def _int4_tensor_specs(cfg: DraftConfig, vocabulary: int) -> dict[str, tuple[tuple[int, ...], str]]:
    """Describe the tensors read by DraftWeights.load without allocating them."""
    hidden = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    specs: dict[str, tuple[tuple[int, ...], str]] = {}

    def bf16(name: str, shape: tuple[int, ...]) -> None:
        specs[name] = (shape, "BF16")

    def linear(prefix: str, shape_n: int, shape_k: int) -> None:
        group_size = cfg.int4_group_size
        specs[f"{prefix}.weight_packed"] = ((shape_n, shape_k // 2), "U8")
        specs[f"{prefix}.weight_scale"] = ((shape_n, shape_k // group_size), "F16")
        specs[f"{prefix}.weight_offset"] = ((shape_n, shape_k // group_size), "F16")

    linear("fc", hidden, len(cfg.target_layer_ids) * hidden)
    bf16("hidden_norm.weight", (hidden,))
    bf16("norm.weight", (hidden,))
    bf16("candidate_selector.hidden_projection.weight", (cfg.selector_rank, hidden))
    bf16("candidate_selector.predecessor_codebook", (vocabulary, cfg.selector_rank))
    bf16("candidate_selector.successor_codebook", (vocabulary, cfg.selector_rank))
    conv_projection_rows = 2 * cfg.conv_taps * (hidden // cfg.conv_group)
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        bf16(f"{base}.input_layernorm.weight", (hidden,))
        bf16(f"{base}.post_attention_layernorm.weight", (hidden,))
        for conv in ("attention_conv", "mlp_conv"):
            bf16(f"{base}.{conv}.base_kernel", (2, cfg.conv_taps, hidden))
            bf16(f"{base}.{conv}.kernel_projection.weight", (conv_projection_rows, hidden))
        bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,))
        bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,))
        linear(f"{base}.self_attn.q_proj", q_dim, hidden)
        linear(f"{base}.self_attn.k_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.v_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.o_proj", hidden, q_dim)
        linear(f"{base}.mlp.gate_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.up_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.down_proj", hidden, cfg.intermediate)
    return specs


def _small_int4_draft_config() -> DraftConfig:
    raw = _sample_draft_dict(fmt="int4")
    raw.update(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=512,
        num_target_layers=1,
    )
    raw["dflash_config"] = {
        "block_size": 16,
        "mask_token_id": 201818,
        "target_layer_ids": [0],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
    }
    return DraftConfig(raw=raw, weights_format="int4", group_size=256)


def _write_small_int4_draft(directory: Path, cfg: DraftConfig) -> None:
    import torch
    from safetensors.torch import save_file

    dtypes = {"U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16}
    tensors = {
        name: torch.zeros(shape, dtype=dtypes[dtype])
        for name, (shape, dtype) in _int4_tensor_specs(cfg, 512).items()
    }
    save_file(tensors, str(directory / "model.safetensors"))


def _write_sparse_int4_draft(
    directory: Path, cfg: DraftConfig, vocabulary: int, *, overrides=None
) -> int:
    """Write a complete header and a sparse payload with no tensor data allocation."""
    import math
    import struct

    dtype_bytes = {"U8": 1, "BF16": 2, "F16": 2, "F32": 4}
    specs = _int4_tensor_specs(cfg, vocabulary)
    if overrides:
        specs.update(overrides)
    header = {}
    offset = 0
    for name, (shape, dtype) in specs.items():
        nbytes = math.prod(shape) * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path = directory / "model.safetensors"
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        handle.truncate(8 + len(raw) + offset)
    return offset


def _non_int4_tensor_specs(
    cfg: DraftConfig, vocabulary: int, *, bitrates=None
) -> tuple[dict, dict]:
    """Describe the public loader's required and optional non-INT4 tensors."""
    hidden = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    required = {}
    optional = {}
    raw_dtypes = ("BF16", "F16") if cfg.weights_format == "exl3" else ("BF16",)

    def bf16(name: str, shape: tuple[int, ...]) -> None:
        required[name] = (shape, raw_dtypes)

    def linear(prefix: str, shape_n: int, shape_k: int) -> None:
        if cfg.weights_format == "bf16":
            required[f"{prefix}.weight"] = ((shape_n, shape_k), ("BF16",))
        elif cfg.weights_format == "nvfp4":
            required[f"{prefix}.weight"] = ((shape_n, shape_k // 2), ("U8",))
            required[f"{prefix}.weight_scale"] = (
                (shape_n, shape_k // 16),
                ("F8_E4M3",),
            )
            required[f"{prefix}.weight_scale_2"] = ((), ("F32",))
        elif cfg.weights_format == "exl3":
            default_bits = cfg.raw["quantization_config"]["bits"]
            bits = default_bits if bitrates is None else bitrates.get(prefix, default_bits)
            padded_n = ((shape_n + 127) // 128) * 128
            required[f"{prefix}.trellis"] = (
                (shape_k // 16, padded_n // 16, int(bits * 16)),
                ("I16",),
            )
            required[f"{prefix}.suh"] = ((shape_k,), ("F16",))
            required[f"{prefix}.svh"] = ((padded_n,), ("F16",))
            optional[f"{prefix}.mul1"] = ((), ("I32", "U32", "I64"))
        else:
            raise ValueError(cfg.weights_format)

    linear("fc", hidden, len(cfg.target_layer_ids) * hidden)
    bf16("hidden_norm.weight", (hidden,))
    bf16("norm.weight", (hidden,))
    bf16("candidate_selector.hidden_projection.weight", (cfg.selector_rank, hidden))
    bf16("candidate_selector.predecessor_codebook", (vocabulary, cfg.selector_rank))
    bf16("candidate_selector.successor_codebook", (vocabulary, cfg.selector_rank))
    conv_projection_rows = 2 * cfg.conv_taps * (hidden // cfg.conv_group)
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        bf16(f"{base}.input_layernorm.weight", (hidden,))
        bf16(f"{base}.post_attention_layernorm.weight", (hidden,))
        for conv in ("attention_conv", "mlp_conv"):
            bf16(f"{base}.{conv}.base_kernel", (2, cfg.conv_taps, hidden))
            bf16(f"{base}.{conv}.kernel_projection.weight", (conv_projection_rows, hidden))
        bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,))
        bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,))
        linear(f"{base}.self_attn.q_proj", q_dim, hidden)
        linear(f"{base}.self_attn.k_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.v_proj", kv_dim, hidden)
        linear(f"{base}.self_attn.o_proj", hidden, q_dim)
        linear(f"{base}.mlp.gate_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.up_proj", cfg.intermediate, hidden)
        linear(f"{base}.mlp.down_proj", hidden, cfg.intermediate)
    return required, optional


def _write_sparse_non_int4_draft(
    directory: Path,
    cfg: DraftConfig,
    vocabulary: int,
    *,
    bitrates=None,
    sidecar=None,
    overrides=None,
) -> int:
    required, optional = _non_int4_tensor_specs(cfg, vocabulary, bitrates=bitrates)
    specs = {**required, **optional}
    if overrides:
        specs.update(overrides)
    dtype_bytes = {
        "U8": 1,
        "I16": 2,
        "I32": 4,
        "U32": 4,
        "I64": 8,
        "F16": 2,
        "BF16": 2,
        "F32": 4,
        "F8_E4M3": 1,
    }
    header = {}
    offset = 0
    for name, (shape, dtypes) in specs.items():
        dtype = dtypes[0]
        nbytes = math.prod(shape) * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(cfg.raw), encoding="utf-8")
    if sidecar is not None:
        (directory / "quantization_config.json").write_text(
            json.dumps(sidecar), encoding="utf-8"
        )
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path = directory / "model.safetensors"
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        handle.truncate(8 + len(raw) + offset)
    return offset


def _gpu(index: int, *, capability: tuple[int, int], total_gib: int = 24, free_gib: float = 23.5) -> planning.Gpu:
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        total_bytes=total_gib << 30,
        free_bytes=int(free_gib * (1 << 30)),
        capability=capability,
    )


def test_draft_config_validates_all_supported_formats_and_rejects_invalid(tmp_path: Path):
    target = _sample_target_config()
    for fmt in ("int4", "nvfp4", "exl3", "bf16"):
        cfg = DraftConfig.from_dict(_sample_draft_dict(fmt=fmt), target)
        assert cfg.weights_format == fmt
        assert cfg.layers == 5
        assert cfg.block_size == 16
        assert cfg.mask_token_id == 201818
        assert cfg.target_layer_ids == (1, 13, 25, 37, 49)

    average_raw = _sample_draft_dict(fmt="exl3")
    average_raw["quantization_config"]["bits"] = 3.99
    average_cfg = DraftConfig.from_dict(average_raw, target)
    assert average_cfg.exl3_default_bits == 3.99
    average_raw["quantization_config"]["bits"] = 16
    assert DraftConfig.from_dict(average_raw, target).exl3_default_bits == 16
    average_raw["quantization_config"]["tensor_storage"] = {
        "fc": {"bits_per_weight": 3.99}
    }
    with pytest.raises(ValueError, match="bitrate"):
        DraftConfig.from_dict(average_raw, target)

    # Also detect fractional_q4 via sidecar packed_quant_config.json when config.json omits quantization_config.
    raw_no_q = _sample_draft_dict(fmt="bf16")
    cfg_packed = DraftConfig.from_dict(
        raw_no_q,
        target,
        packed_quant={"format": "fractional_q4 packed INT4", "group_size": 256},
    )
    assert cfg_packed.weights_format == "int4"
    assert cfg_packed.int4_group_size == 256
    assert cfg_packed.fractional_q4_projection_bytes(2, 512) == 528
    with pytest.raises(ValueError, match="group_size.*256"):
        DraftConfig.from_dict(
            raw_no_q,
            target,
            packed_quant={"format": "fractional_q4 packed INT4", "group_size": 128},
        )

    # Reject causal=True, bad softcap, bad group_size, bad codebook, and vocab mismatch.
    bad_causal = _sample_draft_dict(fmt="int4")
    bad_causal["is_causal"] = True
    with pytest.raises(ValueError, match="geometry or arithmetic"):
        DraftConfig.from_dict(bad_causal, target)

    bad_softcap = _sample_draft_dict(fmt="int4")
    bad_softcap["dflash_config"]["final_logit_softcapping"] = 20.0
    with pytest.raises(ValueError, match="unsoftcapped"):
        DraftConfig.from_dict(bad_softcap, target)

    bad_nvfp4 = _sample_draft_dict(fmt="nvfp4")
    bad_nvfp4["quantization_config"]["group_size"] = 32
    with pytest.raises(ValueError, match="quantization_config"):
        DraftConfig.from_dict(bad_nvfp4, target)

    bad_exl3 = _sample_draft_dict(fmt="exl3")
    bad_exl3["quantization_config"]["codebook"] = "mcg"
    with pytest.raises(ValueError, match="MUL1"):
        DraftConfig.from_dict(bad_exl3, target)

    bad_vocab = _sample_draft_dict(fmt="int4")
    bad_vocab["vocab_size"] = 128000
    with pytest.raises(ValueError, match="vocab_size"):
        DraftConfig.from_dict(bad_vocab, target)

    # has_draft_checkpoint_files checks config + safetensors presence.
    d = tmp_path / "assistant"
    assert not has_draft_checkpoint_files(d)
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_sample_draft_dict(fmt="int4")), encoding="utf-8")
    assert not has_draft_checkpoint_files(d)
    (d / "model.safetensors").write_bytes(b"")
    assert has_draft_checkpoint_files(d)


def test_exl3_average_only_planner_requires_per_tensor_metadata(tmp_path: Path):
    raw = _sample_draft_dict(fmt="exl3")
    raw["quantization_config"]["bits"] = 3.99
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    cfg = DraftConfig.load(tmp_path, _sample_target_config())
    assert cfg.exl3_tensor_bits is None
    assert cfg.exl3_header_bits is None

    with pytest.raises(
        ValueError, match="per-tensor EXL3 bitrate metadata required.*tensor shapes"
    ):
        cfg.exl3_payload_bytes(cfg.raw["vocab_size"])


@pytest.mark.parametrize(
    "bits",
    ("4", True, False, None, float("nan"), float("inf"), -float("inf"), 0, -1, 16.01),
)
def test_draft_config_rejects_invalid_exl3_average_bitrate(bits: object):
    raw = _sample_draft_dict(fmt="exl3")
    raw["quantization_config"]["bits"] = bits
    with pytest.raises(ValueError, match="bitrate"):
        DraftConfig.from_dict(raw, _sample_target_config())


def test_int4_byte_derivations_match_loader_shapes():
    target = _sample_target_config()
    cfg = DraftConfig.from_dict(_sample_draft_dict(fmt="int4"), target)
    assert cfg.fractional_q4_projection_bytes(6656, 33280) == 114_216_960
    assert cfg.int4_payload_bytes(target.vocabulary) == 1_750_399_488
    assert cfg.context_kv_bytes() == 35_143_680
    assert DEFAULT_DRAFT_BYTES == 1_750_399_488
    assert DEFAULT_DRAFT_CONTEXT_BYTES == 35_143_680
    exl3 = DraftConfig.from_dict(_sample_draft_dict(fmt="exl3"), target)
    assert exl3.context_kv_bytes() == 0


def test_int4_loader_cpu_agrees_with_byte_derivations(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import weights as weight_module
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import draft_weights as draft_weight_module
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_weights import DraftWeights

    cfg = _small_int4_draft_config()
    _write_small_int4_draft(tmp_path, cfg)
    original_make_int4 = weight_module.make_fractional_q4_humming_weight
    original_load_int4 = draft_weight_module._load_int4_linear
    group_sizes = []
    loader_group_sizes = []

    def record_group_size(*args, **kwargs):
        group_sizes.append(kwargs.get("group_size"))
        return original_make_int4(*args, **kwargs)

    def record_loader_group_size(*args, **kwargs):
        loader_group_sizes.append(kwargs.get("group_size"))
        return original_load_int4(*args, **kwargs)

    monkeypatch.setattr(weight_module, "make_fractional_q4_humming_weight", record_group_size)
    monkeypatch.setattr(draft_weight_module, "_load_int4_linear", record_loader_group_size)
    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )
    loaded = DraftWeights.load(
        tmp_path, SimpleNamespace(vocabulary=512), device="cpu"
    )
    assert len(loaded.layers) == 1
    assert loaded.context_kv is not None
    manifest = inspect_indexed_checkpoint(tmp_path)
    stored_bytes = sum(tensor.nbytes for tensor in manifest.tensors.values())
    assert stored_bytes == 451_072
    assert cfg.int4_payload_bytes(512) == stored_bytes
    context_names = [
        f"layers.{layer}.self_attn.{kind}_proj.{suffix}"
        for layer in range(cfg.layers)
        for kind in ("k", "v")
        for suffix in ("weight_packed", "weight_scale", "weight_offset")
    ]
    context_stored_bytes = sum(manifest.tensors[name].nbytes for name in context_names)
    assert context_stored_bytes == 33_792
    assert cfg.context_kv_bytes() == context_stored_bytes
    assert group_sizes
    assert set(group_sizes) == {256}
    assert loader_group_sizes
    assert set(loader_group_sizes) == {cfg.int4_group_size}


def test_int4_loader_forwards_non_default_group_size(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import weights as weight_module

    tensors = {
        "proj.weight_packed": torch.randint(
            0, 256, (256, 256), dtype=torch.uint8
        ),
        "proj.weight_scale": torch.ones((256, 4), dtype=torch.float16),
        "proj.weight_offset": torch.ones((256, 4), dtype=torch.float16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    original_make_int4 = weight_module.make_fractional_q4_humming_weight
    observed_group_sizes = []

    def record_group_size(*args, **kwargs):
        observed_group_sizes.append(kwargs.get("group_size"))
        return original_make_int4(*args, **kwargs)

    monkeypatch.setattr(weight_module, "make_fractional_q4_humming_weight", record_group_size)
    with weight_module._CheckpointReader(inspect_indexed_checkpoint(tmp_path)) as reader:
        loaded = weight_module._load_int4_linear(
            reader,
            ("proj",),
            shape_k=512,
            expected_ns=(256,),
            device=torch.device("cpu"),
            group_size=128,
        )
    assert observed_group_sizes == [128]
    assert loaded.weight_schema.weight_scale_group_size == 128
    assert (loaded.shape_n, loaded.shape_k) == (256, 512)


def test_dflash2_pool_layout_and_contract_cursor():
    import torch
    from ignition.preparation.execution import GraphSignature

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare as prepare_contract
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.pool import ContinuationPool, continuation_layout

    target = _sample_target_config()
    fp8_layout = continuation_layout(target, kv_dtype="fp8", dflash=True)
    bf16_layout = continuation_layout(target, kv_dtype="bf16", dflash=True)
    assert fp8_layout.row_bytes == (60 << 20)
    assert bf16_layout.row_bytes == (100 << 20)
    for layer in range(5):
        for kind in ("key", "value"):
            reg = fp8_layout.region(f"draft{layer}.{kind}")
            assert reg.shape == (2048, 8, 128)
            assert reg.dtype == torch.float8_e4m3fn

    pool = ContinuationPool.allocate(target, slots=2, pages=2, device="cpu", kv_dtype="fp8", dflash=True)
    assert pool.has_dflash
    assert pool.draft_cache(0, "key").shape == (2, 2048, 8, 128)
    assert pool.draft_cache(4, "value").dtype == torch.float8_e4m3fn

    # Verify draft_lag=0 cursor is bound on speculative graphs and token_ids is omitted on speculative/decode.
    sigs = {
        "prefill64": GraphSignature(
            "prefill", 1, 64, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "query_lengths", "token_ids", "page_tables", "sample_enabled", "sampling_grammar_mask"), speculation_enabled=True
        ),
        "decode1w8": GraphSignature(
            "speculative", 1, 8, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", "query_lengths", "page_tables", "sample_enabled", "sampling_grammar_mask"), speculation_enabled=True, packed_token_capacity=8, draft_tokens=7
        ),
    }
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 8), dtype=torch.int32),
        **{f"cache.{name}": tensor for name, tensor in pool.pages.items()},
    }
    contract = prepare_contract(sigs, buffers, pool, vocabulary=target.vocabulary, draft_lag=0, kv_dtype="fp8")
    by_name = {g["graph"]: g for g in contract["graphs"]}
    assert by_name["prefill64"]["draft_cursor"] is None
    assert by_name["decode1w8"]["draft_cursor"] is not None
    assert by_name["decode1w8"]["draft_cursor"]["lag_tokens"] == 0
    spec_input_names = {entry["buffer"] for entry in by_name["decode1w8"]["inputs"]}
    assert "token_ids" not in spec_input_names
    assert "query_lengths" in spec_input_names


def test_dflash2_planning_fit_on_24gib_sm86_and_plain_fallback(monkeypatch):
    ampere_caps = (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))
    sm86 = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)

    assert ampere_recipe.parameters.speculation is not None
    assert ampere_recipe.parameters.speculation.method == "dflash2"
    assert ampere_recipe.parameters.speculation.draft_tokens == 7
    assert ampere_recipe.parameters.speculation.max_draft_tokens == 15
    assert ampere_recipe.parameters.speculation.packed_verification is True

    exl3_ckpt = recipe_registry.resolve("muse-glimmer-1.5-30b-exl3").checkpoint
    assert exl3_ckpt.draft_bytes == DEFAULT_DRAFT_BYTES

    dflash_plan = planning.fit(ampere_recipe, exl3_ckpt, sm86, parameters=ampere_recipe.parameters)
    assert dflash_plan.fits
    assert dflash_plan.tokens >= 1_048_576

    plain_params = replace(ampere_recipe.parameters, speculation=None)
    plain_plan = planning.fit(ampere_recipe, exl3_ckpt, sm86, parameters=plain_params)
    assert plain_plan.fits
    assert plain_plan.pages > dflash_plan.pages


@pytest.mark.parametrize("checkpoint_index", (0, 2))
@pytest.mark.parametrize("invalid_field", ("context", "overlay"))
def test_muse_glimmer_checkpoints_keep_base_validation(checkpoint_index: int, invalid_field: str):
    checkpoint = RECIPE.checkpoints[checkpoint_index]
    if invalid_field == "context":
        with pytest.raises(ValueError, match="checkpoint context"):
            replace(checkpoint, context=63)
    else:
        with pytest.raises(ValueError, match="checkpoint overlay"):
            replace(checkpoint, overlay=object())


def test_speculative_plans_use_shard_aware_draft_and_context_bytes(monkeypatch):
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import recipe as recipe_module
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    monkeypatch.setattr(
        planning,
        "ENGINE_CAPABILITIES",
        (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6)),
    )
    sm86 = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)
    two_gpus = (
        _gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),
        _gpu(1, capability=(8, 6), total_gib=24, free_gib=23.5),
    )
    checkpoint = recipe_registry.resolve("muse-glimmer-1.5-30b-exl3").checkpoint
    plain_parameters = replace(RECIPE.parameters, speculation=None)

    plain_plan = planning.fit(RECIPE, checkpoint, sm86, parameters=plain_parameters)
    speculative_plan = planning.fit(RECIPE, checkpoint, sm86, parameters=RECIPE.parameters)
    two_gpu_plan = planning.fit(RECIPE, checkpoint, two_gpus, parameters=RECIPE.parameters)
    assert plain_plan.world_size == 1
    assert speculative_plan.world_size == 1
    assert two_gpu_plan.world_size == 2

    import ignition.preparation.rank_group as rank_group

    captured = {}

    def fake_prepare_group(snapshot, config, prepare, **kwargs):
        captured.update(snapshot=snapshot, config=config, prepare=prepare, **kwargs)
        return "prepared-group"

    monkeypatch.setattr(
        recipe_module, "_resolve_draft_snapshot", lambda snapshot, plan: Path("draft")
    )
    monkeypatch.setattr(rank_group, "prepare_group", fake_prepare_group)
    assert recipe_module.prepare(
        "snapshot",
        two_gpu_plan,
        compile_forwards=False,
        kernel_cache=None,
        progress=None,
    ) == "prepared-group"
    assert captured["config"].devices == (0, 1)
    assert captured["config"].dflash
    with pytest.raises(UsageError, match="two-host TP2"):
        recipe_module.prepare(
            "snapshot",
            two_gpu_plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=("host-a", "host-b"),
        )
    assert speculative_plan.weights_bytes - plain_plan.weights_bytes == 1_785_543_168

    world2_context = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=2,
        gpus=two_gpus,
    )
    RECIPE.parameters.validate(world2_context)
    base = RECIPE.base_weights_bytes(checkpoint, 2, RECIPE.parameters.speculation)
    draft_free_base = RECIPE.base_weights_bytes(checkpoint, 2, None)
    target_allowance = _exl3_tp2_replicated_weight_bytes(checkpoint.head_bits)
    draft_config = DraftConfig.from_dict(
        _sample_draft_dict(fmt="int4"), _sample_target_config()
    )
    shard = TensorParallelShard(0, 2)
    shard_draft_bytes = draft_config.int4_payload_bytes(
        draft_config.raw["vocab_size"], shard
    ) + draft_config.context_kv_bytes(shard)
    assert RECIPE.parameters.adjust_weights_bytes(base, world2_context) == (
        draft_free_base + target_allowance + shard_draft_bytes
    )


@pytest.mark.parametrize("fmt", ("int4", "exl3"))
def test_world2_speculative_hook_matches_shard_aware_loader(fmt, monkeypatch):
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    target = _sample_target_config()
    monkeypatch.setattr(
        planning,
        "ENGINE_CAPABILITIES",
        (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6)),
    )
    draft_config = DraftConfig.from_dict(_sample_draft_dict(fmt=fmt), target)
    shard = TensorParallelShard(0, 2)
    sentinel_bytes = 8 if fmt == "exl3" else 0
    projection_count = 1 + draft_config.layers * 7
    context_projection_count = draft_config.layers * 2
    if fmt == "int4":
        whole_draft_bytes = draft_config.int4_payload_bytes(target.vocabulary)
        whole_context_bytes = draft_config.context_kv_bytes()
        shard_draft_bytes = (
            draft_config.int4_payload_bytes(target.vocabulary, shard)
            + draft_config.context_kv_bytes(shard)
        )
    else:
        whole_draft_bytes = draft_config.exl3_payload_bytes(
            target.vocabulary, sentinel_bytes=sentinel_bytes
        )
        whole_context_bytes = draft_config.context_kv_bytes()
        shard_draft_bytes = (
            draft_config.exl3_payload_bytes(
                target.vocabulary, shard, sentinel_bytes=sentinel_bytes
            )
            + draft_config.context_kv_bytes(shard, sentinel_bytes=sentinel_bytes)
        )
    checkpoint = replace(
        RECIPE.checkpoints[2],
        device_bytes=whole_draft_bytes + 101,
        expansion_bytes=7,
        draft_bytes=whole_draft_bytes,
        draft_context_bytes=whole_context_bytes,
        draft_config=draft_config,
        draft_sentinel_bytes=projection_count * sentinel_bytes,
        draft_context_sentinel_bytes=context_projection_count * sentinel_bytes,
    )
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=2,
        gpus=(_gpu(0, capability=(8, 6)), _gpu(1, capability=(8, 6))),
    )
    RECIPE.parameters.validate(context)
    two_gpu_plan = planning.fit(
        RECIPE, checkpoint, context.gpus, parameters=RECIPE.parameters
    )
    assert two_gpu_plan.world_size == 2
    speculative_base = RECIPE.base_weights_bytes(
        checkpoint, 2, RECIPE.parameters.speculation
    )
    draft_free_base = RECIPE.base_weights_bytes(checkpoint, 2, None)
    expected = (
        draft_free_base
        + _exl3_tp2_replicated_weight_bytes(checkpoint.head_bits)
        + shard_draft_bytes
    )
    assert RECIPE.parameters.adjust_weights_bytes(speculative_base, context) == expected


def test_draft_free_plans_ignore_draft_accounting_metadata():
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    checkpoint = recipe_registry.resolve("muse-glimmer-1.5-30b-exl3").checkpoint
    tagged = replace(checkpoint, draft_context_bytes=checkpoint.draft_context_bytes + 123)
    one_gpu = (_gpu(0, capability=(8, 6)),)
    two_gpus = (_gpu(0, capability=(8, 6)), _gpu(1, capability=(8, 6)))
    for world_size, gpus in ((1, one_gpu), (2, two_gpus)):
        plain_parameters = replace(RECIPE.parameters, speculation=None)
        context = ParameterContext(
            recipe=RECIPE,
            checkpoint=checkpoint,
            root=plain_parameters,
            defaults=RECIPE.parameters,
            world_size=world_size,
            gpus=gpus,
        )
        tagged_context = replace(context, checkpoint=tagged)
        base = RECIPE.base_weights_bytes(checkpoint, world_size, None)
        target_allowance = (
            _exl3_tp2_replicated_weight_bytes(checkpoint.head_bits) if world_size == 2 else 0
        )
        expected = base + target_allowance
        assert RECIPE.parameters.adjust_weights_bytes(base, context) == expected
        assert RECIPE.parameters.adjust_weights_bytes(base, tagged_context) == expected


def test_embedded_assistant_header_separates_payload_and_context_copy(tmp_path: Path):
    import torch
    from safetensors.torch import save_file
    from ignition.errors import UsageError
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    root_config = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": target.text,
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.6},
    }
    (tmp_path / "config.json").write_text(json.dumps(root_config), encoding="utf-8")
    assistant = tmp_path / "assistant"
    assistant.mkdir()
    draft_raw = _sample_draft_dict(fmt="int4")
    (assistant / "config.json").write_text(json.dumps(draft_raw), encoding="utf-8")
    draft_cfg = DraftConfig.from_dict(draft_raw, target)
    payload_bytes = _write_sparse_int4_draft(assistant, draft_cfg, target.vocabulary)
    assert payload_bytes == 1_750_399_488

    assert _inspect_embedded_draft_accounting(tmp_path, target) == (
        1_750_399_488,
        35_143_680,
    )
    replacement = replace(
        RECIPE.checkpoints[2], repository="custom-exl3-target", served_model_name=""
    )
    inspected = RECIPE.inspect_replacement(tmp_path, replacement)
    assert inspected.draft_bytes == 1_750_399_488
    assert inspected.draft_context_bytes == 35_143_680
    assert inspected.draft_config.weights_format == "int4"
    assert inspected.draft_sentinel_bytes == 0
    assert inspected.draft_context_sentinel_bytes == 0

    # A payload-only header is not a complete loader checkpoint and must not
    # acquire a full context-K/V estimate from the draft configuration.
    save_file(
        {"payload": torch.ones((4,), dtype=torch.float32)},
        str(assistant / "model.safetensors"),
    )
    with pytest.raises(UsageError, match="tensor metadata"):
        _inspect_embedded_draft_accounting(tmp_path, target)


def test_embedded_assistant_accepts_f32_int4_scale_and_offset(tmp_path: Path):
    import json
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    root_config = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": target.text,
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.6},
    }
    (tmp_path / "config.json").write_text(json.dumps(root_config), encoding="utf-8")
    assistant = tmp_path / "assistant"
    assistant.mkdir()
    draft_raw = _sample_draft_dict(fmt="int4")
    (assistant / "config.json").write_text(json.dumps(draft_raw), encoding="utf-8")
    cfg = DraftConfig.from_dict(draft_raw, target)
    specs = _int4_tensor_specs(cfg, target.vocabulary)
    overrides = {
        name: (specs[name][0], "F32")
        for name in ("fc.weight_scale", "fc.weight_offset")
    }
    payload_bytes = _write_sparse_int4_draft(
        assistant, cfg, target.vocabulary, overrides=overrides
    )
    assert _inspect_embedded_draft_accounting(tmp_path, target) == (
        payload_bytes,
        cfg.context_kv_bytes(),
    )


def test_inspected_exl3_draft_preserves_shard_accounting(tmp_path: Path):
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    target = _sample_target_config()
    root_config = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": target.text,
        "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.6},
    }
    (tmp_path / "config.json").write_text(json.dumps(root_config), encoding="utf-8")
    assistant = tmp_path / "assistant"
    draft_config = DraftConfig.from_dict(_sample_draft_dict(fmt="exl3"), target)
    _write_sparse_non_int4_draft(assistant, draft_config, target.vocabulary)
    replacement = replace(
        RECIPE.checkpoints[2], repository="custom-exl3-target", served_model_name=""
    )
    inspected = RECIPE.inspect_replacement(tmp_path, replacement)
    assert inspected.draft_config == draft_config
    assert inspected.draft_sentinel_bytes == 36 * 4
    assert inspected.draft_context_sentinel_bytes == 10 * 4

    shard = TensorParallelShard(0, 2)
    shard_draft_bytes = (
        draft_config.exl3_payload_bytes(target.vocabulary, shard)
        + inspected.draft_sentinel_bytes
        + draft_config.context_kv_bytes(shard)
        + inspected.draft_context_sentinel_bytes
    )
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=inspected,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=2,
    )
    base = RECIPE.base_weights_bytes(inspected, 2, RECIPE.parameters.speculation)
    draft_free_base = RECIPE.base_weights_bytes(inspected, 2, None)
    assert RECIPE.parameters.adjust_weights_bytes(base, context) == (
        draft_free_base
        + _exl3_tp2_replicated_weight_bytes(inspected.head_bits)
        + shard_draft_bytes
    )


def test_embedded_assistant_rejects_incomplete_exl3_header(tmp_path: Path):
    import torch
    from safetensors.torch import save_file
    from ignition.errors import UsageError
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text(
        json.dumps(_sample_draft_dict(fmt="exl3")), encoding="utf-8"
    )
    save_file(
        {"payload": torch.ones((4,), dtype=torch.float32)},
        str(assistant / "model.safetensors"),
    )
    with pytest.raises(UsageError, match="tensor metadata"):
        _inspect_embedded_draft_accounting(tmp_path, target)


@pytest.mark.parametrize("fmt", ("exl3", "nvfp4", "bf16"))
@pytest.mark.parametrize("mutation", ("shape", "dtype"))
def test_embedded_assistant_rejects_malformed_non_int4_metadata(
    tmp_path: Path, fmt: str, mutation: str
):
    from ignition.errors import UsageError
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    raw = _sample_draft_dict(fmt=fmt)
    if fmt == "exl3":
        raw["quantization_config"]["bits"] = 3
    cfg = DraftConfig.from_dict(raw, target)
    required, _ = _non_int4_tensor_specs(cfg, target.vocabulary)
    _write_sparse_non_int4_draft(tmp_path / "assistant", cfg, target.vocabulary)
    total, context = _inspect_embedded_draft_accounting(tmp_path, target)
    assert total > 0
    assert context == 0

    name = "fc.trellis" if fmt == "exl3" else "fc.weight"
    shape, dtypes = required[name]
    overrides = {
        name: ((1,), dtypes) if mutation == "shape" else (shape, ("F32",))
    }
    _write_sparse_non_int4_draft(
        tmp_path / "assistant", cfg, target.vocabulary, overrides=overrides
    )
    with pytest.raises(UsageError, match="tensor metadata"):
        _inspect_embedded_draft_accounting(tmp_path, target)


@pytest.mark.parametrize(
    ("fmt", "name", "dtype"),
    (("nvfp4", "fc.weight_scale_2", "F32"), ("exl3", "fc.mul1", "I64")),
)
def test_embedded_assistant_accepts_one_element_scalar_metadata(
    tmp_path: Path, fmt: str, name: str, dtype: str
):
    from ignition.errors import UsageError
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    raw = _sample_draft_dict(fmt=fmt)
    if fmt == "exl3":
        raw["quantization_config"]["bits"] = 3
    cfg = DraftConfig.from_dict(raw, target)
    assistant = tmp_path / "assistant"
    _write_sparse_non_int4_draft(
        assistant,
        cfg,
        target.vocabulary,
        overrides={name: ((1,), (dtype,))},
    )
    assert _inspect_embedded_draft_accounting(tmp_path, target)[0] > 0

    _write_sparse_non_int4_draft(
        assistant,
        cfg,
        target.vocabulary,
        overrides={name: ((2,), (dtype,))},
    )
    with pytest.raises(UsageError, match="tensor metadata"):
        _inspect_embedded_draft_accounting(tmp_path, target)


def test_embedded_assistant_rejects_exl3_bitrate_mismatch(tmp_path: Path):
    from ignition.errors import UsageError
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    target = _sample_target_config()
    raw = _sample_draft_dict(fmt="exl3")
    cfg = DraftConfig.from_dict(raw, target)
    bitrates = {"fc": 5}
    sidecar = {
        "tensor_storage": {
            "fc": {"quant_format": "exl3", "bits_per_weight": 5}
        }
    }
    required, _ = _non_int4_tensor_specs(
        cfg, target.vocabulary, bitrates=bitrates
    )
    assistant = tmp_path / "assistant"
    _write_sparse_non_int4_draft(
        assistant, cfg, target.vocabulary, bitrates=bitrates, sidecar=sidecar
    )
    assert _inspect_embedded_draft_accounting(tmp_path, target)[0] > 0

    shape = required["fc.trellis"][0]
    malformed_shape = (shape[0], shape[1], 48)
    _write_sparse_non_int4_draft(
        assistant,
        cfg,
        target.vocabulary,
        bitrates=bitrates,
        sidecar=sidecar,
        overrides={"fc.trellis": (malformed_shape, ("I16",))},
    )
    with pytest.raises(UsageError, match="tensor metadata"):
        _inspect_embedded_draft_accounting(tmp_path, target)


@pytest.mark.parametrize("shard", (None, "tp1"))
def test_nvfp4_draft_ignores_unrelated_int4_group_size(
    tmp_path: Path, monkeypatch, shard
):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_weights import DraftWeights

    raw = _sample_draft_dict(fmt="nvfp4")
    raw.update(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=512,
        num_target_layers=1,
        layer_types=["sliding_attention"],
    )
    raw["dflash_config"] = {
        "block_size": 16,
        "mask_token_id": 201818,
        "target_layer_ids": [0],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
    }
    raw["quantization_config"]["group_size"] = 0
    cfg = DraftConfig(raw=raw, weights_format="nvfp4")
    _write_sparse_non_int4_draft(tmp_path, cfg, 512)
    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )
    shard_value = None if shard is None else TensorParallelShard(0, 1)
    loaded = DraftWeights.load(
        tmp_path,
        SimpleNamespace(vocabulary=512, layers=1),
        "cpu",
        shard=shard_value,
    )
    assert loaded.fc.shape_n == 256
    assert loaded.context_kv is None


def test_preparation_config_validates_dflash_constraints(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig

    # Missing draft_snapshot with default DFlash2 parameters raises ValueError.
    with pytest.raises(ValueError, match="draft_snapshot"):
        PreparationConfig(devices=(0,))

    # Valid DFlash2 config computes packed parallel speculative shapes.
    cfg = PreparationConfig(devices=(0,), draft_snapshot=tmp_path)
    assert cfg.dflash is True
    shapes = cfg.speculative_round_shapes
    assert (1, 1, 1) in shapes
    assert any(b == 1 and w == 8 and p == 8 for b, w, p in shapes)
    assert cfg.completion_token_capacity == 8

    # Plain config (speculation=None) needs no draft_snapshot.
    plain_cfg = PreparationConfig(devices=(0,), parameters=replace(RECIPE.parameters, speculation=None))
    assert plain_cfg.dflash is False
    assert plain_cfg.speculative_round_shapes == ()
    assert plain_cfg.completion_token_capacity == 1


def test_dflash2_kernels_cpu_numerical_parity():
    import torch

    from hyperflare_ampere_ada_recipes.components.dflash2_kernels import (
        fused_context_kv_norm_rope_scatter,
        fused_draft_qk_norm_rope,
        grouped_conv_2d,
        grouped_conv_residual_norm,
        qwen3_rmsnorm,
        shortlist_topk,
        triton_commit_swa_verify,
        triton_stage_windows_fp8,
    )

    torch.manual_seed(42)

    # 1. qwen3_rmsnorm (plain + indexed)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    w = torch.randn(64, dtype=torch.bfloat16)
    idx = torch.tensor([1, 3, 5], dtype=torch.int32)
    y = qwen3_rmsnorm(x, w, 1e-5, indices=idx)
    xf = x[idx.long()].float()
    ref = ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)

    # 2. grouped_conv_2d: verify zero leak across block boundary (width=4, two blocks of 4)
    h, group, width, taps = 64, 16, 4, 2
    cx = torch.randn(8, h, dtype=torch.bfloat16)
    delta = torch.randn(8, 2 * taps * (h // group), dtype=torch.bfloat16) * 0.1
    base = torch.randn(2, taps, h, dtype=torch.bfloat16) * 0.1
    cy = grouped_conv_2d(cx, delta, base, group=group, width=width, taps=taps, side=0)
    # Row 4 is start of block 1 (row % 4 == 0) so tap=1 must NOT read row 3!
    cx_pert = cx.clone()
    cx_pert[3] = 999.0
    cy_pert = grouped_conv_2d(cx_pert, delta, base, group=group, width=width, taps=taps, side=0)
    torch.testing.assert_close(cy[4], cy_pert[4], atol=0, rtol=0)

    # 3. grouped_conv_residual_norm (plain + indexed)
    res = torch.randn(8, h, dtype=torch.bfloat16)
    out_res, out_norm = grouped_conv_residual_norm(
        cx, delta, base, res, w, group=group, width=width, taps=taps, side=1, eps=1e-5
    )
    conv1 = grouped_conv_2d(cx, delta, base, group=group, width=width, taps=taps, side=1)
    ref_res = (res + conv1).to(torch.bfloat16)
    torch.testing.assert_close(out_res, ref_res, atol=0, rtol=0)
    torch.testing.assert_close(out_norm, qwen3_rmsnorm(ref_res, w, 1e-5), atol=0, rtol=0)

    # 4. fused_draft_qk_norm_rope + fused_context_kv_norm_rope_scatter
    toks, nq, nkv, hd = 4, 4, 2, 16
    q_in = torch.randn(toks, nq * hd, dtype=torch.bfloat16)
    k_in = torch.randn(toks, nkv * hd, dtype=torch.bfloat16)
    v_in = torch.randn(toks, nkv * hd, dtype=torch.bfloat16)
    qw = torch.ones(hd, dtype=torch.bfloat16)
    qw = torch.randn(hd, dtype=torch.bfloat16)
    kw = torch.randn(hd, dtype=torch.bfloat16)
    cos = torch.randn(toks, hd // 2, dtype=torch.bfloat16)
    sin = torch.randn(toks, hd // 2, dtype=torch.bfloat16)
    qo = torch.empty(toks, nq, hd, dtype=torch.bfloat16)
    ko = torch.empty(toks, nkv, hd, dtype=torch.bfloat16)
    fused_draft_qk_norm_rope(q_in, k_in, qw, kw, cos, sin, qo, ko, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd, eps=1e-5)
    # Verify weighted Qwen3 RMSNorm + NeoX RoPE against explicit reference
    q3_ref = q_in.reshape(toks, nq, hd).float()
    qn_ref = (q3_ref * torch.rsqrt(q3_ref.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    qn_ref = (qn_ref.float() * qw.float()).to(torch.bfloat16).float()
    c_ref = cos.to(torch.bfloat16).float()[:, None, :]
    s_ref = sin.to(torch.bfloat16).float()[:, None, :]
    qo_ref = torch.cat(
        (qn_ref[..., : hd // 2] * c_ref - qn_ref[..., hd // 2 :] * s_ref, qn_ref[..., hd // 2 :] * c_ref + qn_ref[..., : hd // 2] * s_ref),
        dim=-1,
    ).to(torch.bfloat16)
    torch.testing.assert_close(qo, qo_ref, atol=1e-2, rtol=1e-2)
    assert torch.isfinite(ko).all()

    ring_size = 16
    k_ring = torch.zeros(2, ring_size, nkv, hd, dtype=torch.float8_e4m3fn)
    v_ring = torch.zeros_like(k_ring)
    slots = torch.tensor([1 * ring_size + 3, -1, 1 * ring_size + 15, 1 * ring_size + 0], dtype=torch.int64)
    fused_context_kv_norm_rope_scatter(
        k_in, v_in, kw, cos, sin, k_ring, v_ring, slots, num_kv_heads=nkv, head_dim=hd, eps=1e-5, ring_size=ring_size
    )
    # Row 0 must remain untouched, slot -1 ignored, row 1 pos {0,3,15} populated
    assert (k_ring[0].float() == 0).all()
    assert (k_ring[1, 1].float() == 0).all()
    torch.testing.assert_close(k_ring[1, 3].float(), ko[0].float().clamp(-448, 448).to(torch.float8_e4m3fn).float())

    # 5. triton_stage_windows_fp8 + triton_commit_swa_verify wrap-around
    ring_k = torch.zeros(2, 16, 2, 16, dtype=torch.bfloat16)
    ring_v = torch.zeros_like(ring_k)
    for pos in range(20):
        ring_k[1, pos % 16].fill_(float(pos))
        ring_v[1, pos % 16].fill_(float(pos + 100))
    cur_k = torch.full((4, 2, 16), 99.0, dtype=torch.bfloat16)
    cur_v = torch.full((4, 2, 16), 199.0, dtype=torch.bfloat16)
    dst_k = torch.zeros(3, 8, 2, 16, dtype=torch.bfloat16)
    dst_v = torch.zeros_like(dst_k)
    triton_stage_windows_fp8(
        ring_k, ring_v, cur_k, cur_v,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([20], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        dst_k, dst_v,
        ring_size=16, page_size=8, pages_per_row=3,
    )
    # Linearized history [4..19] followed by 4 current tokens (99.0)
    flat_k = dst_k.view(-1, 2, 16)
    for idx_p in range(16):
        assert float(flat_k[idx_p, 0, 0].item()) == float(4 + idx_p)
    for idx_c in range(4):
        assert float(flat_k[16 + idx_c, 0, 0].item()) == 99.0

    # Commit only 2 accepted tokens out of 4; slots for offsets 2 & 3 must stay untouched
    cur_k[0].fill_(50.0)
    cur_k[1].fill_(51.0)
    cur_k[2].fill_(52.0)
    cur_k[3].fill_(53.0)
    triton_commit_swa_verify(
        cur_k, cur_v, ring_k, ring_v,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([20], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        ring_size=16,
    )
    assert float(ring_k[1, 20 % 16, 0, 0].item()) == 50.0
    assert float(ring_k[1, 21 % 16, 0, 0].item()) == 51.0
    assert float(ring_k[1, 22 % 16, 0, 0].item()) == 6.0  # untouched!

    # Negative base_positions must be skipped cleanly, and unsupported cache dtypes rejected
    ring_k_snap = ring_k.clone()
    triton_commit_swa_verify(
        cur_k, cur_v, ring_k, ring_v,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([-5], dtype=torch.int64),
        torch.tensor([2], dtype=torch.int64),
        torch.tensor([0, 0, 0, 0], dtype=torch.int64),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        ring_size=16,
    )
    assert torch.equal(ring_k, ring_k_snap)
    with pytest.raises(ValueError, match="float8_e4m3fn or bfloat16"):
        triton_commit_swa_verify(
            cur_k, cur_v, ring_k.half(), ring_v.half(),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            ring_size=16,
        )

    # 6. shortlist_topk respects valid_vocab slicing
    logits = torch.zeros(2, 40, dtype=torch.bfloat16)
    logits[:, 35] = 100.0  # padded column beyond valid_vocab=32
    logits[:, 7] = 10.0
    vals, top_ids = shortlist_topk(logits, k=4, valid_vocab=32)
    assert int(top_ids[0, 0].item()) == 7
    assert (top_ids < 32).all()


def test_sparse_draft_verification_cpu_exactness_and_fail_closed():
    import torch
    from ignition.components.sampling import DeviceRequestState, RUNNING

    from hyperflare_ampere_ada_recipes.components.sparse_verification import PreparedSparseDraftVerification
    from hyperflare_ampere_ada_recipes.components.speculation import SpeculativeRngState

    vocab = 32
    req = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    req.generation[0] = 1
    req.status[0] = RUNNING
    req.seed[0] = 12345
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    slots = torch.tensor([0, -1], dtype=torch.int32)
    gens = torch.tensor([1, 0], dtype=torch.int64)
    live = torch.tensor([1], dtype=torch.int32)

    # 1. Width == 1 target-only draw
    v1 = PreparedSparseDraftVerification(batch=2, width=1, support_width=4, vocab_size=vocab, requests=req, rng=rng, device="cpu")
    p1 = torch.zeros(2, 1, vocab, dtype=torch.float32)
    p1[0, 0, 13] = 1.0
    p1[1, 0, 0] = 1.0
    tval1 = torch.ones(2, 1, dtype=torch.bool)
    out1 = v1.run(
        draft_support_ids=None, draft_support_probs=None, draft_tokens=None, draft_valid=None,
        target_probs=p1, target_valid=tval1, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([1, 1], dtype=torch.int32),
    )
    assert bool(out1.valid[0].item()) is True and bool(out1.valid[1].item()) is False
    assert int(out1.token_ids[0, 0].item()) == 13
    assert int(out1.proposed_count[0].item()) == 1
    assert int(out1.accepted_drafts[0].item()) == 0
    assert int(out1.rng_increment[0].item()) == 4

    # 2. Width == 4: accept step 0 (p=1, q=1), reject step 1 (q puts 1.0 on tok 5, p puts 1.0 on tok 9)
    v4 = PreparedSparseDraftVerification(batch=2, width=4, support_width=4, vocab_size=vocab, requests=req, rng=rng, device="cpu")
    sup_ids = torch.zeros(2, 3, 4, dtype=torch.int64)
    sup_probs = torch.zeros(2, 3, 4, dtype=torch.float32)
    sup_ids[0, 0, 0] = 3
    sup_probs[0, 0, 0] = 1.0
    sup_ids[0, 1, 0] = 5
    sup_probs[0, 1, 0] = 1.0
    sup_ids[0, 2, 0] = 7
    sup_probs[0, 2, 0] = 1.0
    d_tok = torch.tensor([[3, 5, 7], [0, 0, 0]], dtype=torch.int64)
    d_val = torch.ones(2, 3, dtype=torch.bool)
    p4 = torch.zeros(2, 4, vocab, dtype=torch.float32)
    p4[0, 0, 3] = 1.0
    p4[0, 1, 9] = 1.0  # disjoint from q(5)=1 -> guaranteed reject at k=1, residual picks 9!
    p4[0, 2, 7] = 1.0
    p4[0, 3, 11] = 1.0
    tval4 = torch.ones(2, 4, dtype=torch.bool)
    out4 = v4.run(
        draft_support_ids=sup_ids, draft_support_probs=sup_probs, draft_tokens=d_tok, draft_valid=d_val,
        target_probs=p4, target_valid=tval4, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([4, 1], dtype=torch.int32),
    )
    assert bool(out4.valid[0].item()) is True
    assert int(out4.accepted_drafts[0].item()) == 1
    assert int(out4.proposed_count[0].item()) == 2
    assert out4.token_ids[0, :2].tolist() == [3, 9]
    assert float(out4.survival[0, 0].item()) == pytest.approx(1.0)
    assert float(out4.survival[0, 1].item()) == pytest.approx(0.0)
    assert float(out4.survival[0, 2].item()) == pytest.approx(0.0)  # cumulative prefix product!

    # 3. Fail-closed on invalid target distribution (bad mass on ANY active column) and OOB support IDs
    p4_bad = p4.clone()
    p4_bad[0, 3, 11] = 0.5  # corrupt column k=3 != reject_step(1) -> must still fail closed!
    out_bad = v4.run(
        draft_support_ids=sup_ids, draft_support_probs=sup_probs, draft_tokens=d_tok, draft_valid=d_val,
        target_probs=p4_bad, target_valid=tval4, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([4, 1], dtype=torch.int32),
    )
    assert bool(out_bad.valid[0].item()) is False
    assert int(out_bad.proposed_count[0].item()) == 0
    assert out_bad.token_ids[0].tolist() == [-1, -1, -1, -1]
    assert out_bad.survival[0].tolist() == [-1.0, -1.0, -1.0]

    # 4. Impossible token (p_tok == 0 and q_tok == 0) MUST be rejected, never accepted!
    sup_ids_zero = sup_ids.clone()
    sup_ids_zero[0, 0, 0] = 4  # q puts 1.0 on tok 4; draft token is 3 -> q(3)=0, p(3)=0!
    p4_zero = p4.clone()
    p4_zero[0, 0, 3] = 0.0
    p4_zero[0, 0, 12] = 1.0
    out_zero = v4.run(
        draft_support_ids=sup_ids_zero, draft_support_probs=sup_probs, draft_tokens=d_tok, draft_valid=d_val,
        target_probs=p4_zero, target_valid=tval4, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([4, 1], dtype=torch.int32),
    )
    assert bool(out_zero.valid[0].item()) is True
    assert int(out_zero.accepted_drafts[0].item()) == 0
    assert int(out_zero.token_ids[0, 0].item()) == 12

    # 5. OOB support ID with positive prob fails closed
    sup_ids_oob = sup_ids.clone()
    sup_ids_oob[0, 0, 0] = vocab + 5
    out_oob = v4.run(
        draft_support_ids=sup_ids_oob, draft_support_probs=sup_probs, draft_tokens=d_tok, draft_valid=d_val,
        target_probs=p4, target_valid=tval4, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([4, 1], dtype=torch.int32),
    )
    assert bool(out_oob.valid[0].item()) is False

    # 6. Residual total_mass == 0 fallback picks argmax(p_vec), not token 0
    p4_eq = p4.clone()
    p4_eq[0, 0, :] = 0.0
    p4_eq[0, 0, 15] = 0.4
    p4_eq[0, 0, 16] = 0.6
    sup_ids_eq = sup_ids.clone()
    sup_probs_eq = sup_probs.clone()
    sup_ids_eq[0, 0, :] = 0
    sup_probs_eq[0, 0, :] = 0.0
    sup_ids_eq[0, 0, 0] = 15
    sup_probs_eq[0, 0, 0] = 0.4
    sup_ids_eq[0, 0, 1] = 16
    sup_probs_eq[0, 0, 1] = 0.6
    # Force draft token = 17 (not in support -> q=0, p=0 -> guaranteed reject at k=0, residual max(p-q, 0)=0 -> argmax(p)=16!)
    d_tok_eq = d_tok.clone()
    d_tok_eq[0, 0] = 17
    out_eq = v4.run(
        draft_support_ids=sup_ids_eq, draft_support_probs=sup_probs_eq, draft_tokens=d_tok_eq, draft_valid=d_val,
        target_probs=p4_eq, target_valid=tval4, slots=slots, generations=gens, live_rows=live,
        token_limits=torch.tensor([4, 1], dtype=torch.int32),
    )
    assert bool(out_eq.valid[0].item()) is True
    assert int(out_eq.accepted_drafts[0].item()) == 0
    assert int(out_eq.token_ids[0, 0].item()) == 16

    # 7. Full 64-bit seed and advancing target_offset alter Philox draws deterministically, strictly in (0, 1)
    from hyperflare_ampere_ada_recipes.components.sparse_verification import _philox4x32_uniform_f32_cpu

    u_lo = _philox4x32_uniform_f32_cpu(0x00000001_0000002A, 0)
    u_hi = _philox4x32_uniform_f32_cpu(0x00000002_0000002A, 0)
    u_off = _philox4x32_uniform_f32_cpu(0x00000001_0000002A, 8)
    assert 0.0 < u_lo < 1.0 and 0.0 < u_hi < 1.0 and 0.0 < u_off < 1.0
    assert u_lo != u_hi, "upper 32 bits of 64-bit seed must affect Philox output"
    assert u_lo != u_off, "advancing RNG offset must affect Philox output"

    # 8. Duplicate draft_support_ids accumulate q(tok), partial token_limits ignores corrupt inactive columns,
    #    and zero-prob tokens (including token 0 and token V-1) are never sampled from residual
    sup_dup = torch.zeros(2, 3, 4, dtype=torch.int64)
    sup_dup_p = torch.zeros(2, 3, 4, dtype=torch.float32)
    sup_dup[0, 0, 0] = 9
    sup_dup[0, 0, 1] = 9
    sup_dup_p[0, 0, 0] = 0.6
    sup_dup_p[0, 0, 1] = 0.4  # q(9) = 1.0 across duplicates
    d_tok_dup = torch.tensor([[9, 0, 0], [0, 0, 0]], dtype=torch.int64)
    d_val_dup = torch.tensor([[True, False, False], [False, False, False]], dtype=torch.bool)
    p_part = torch.zeros(2, 4, vocab, dtype=torch.float32)
    p_part[0, 0, 9] = 0.2
    p_part[0, 0, 19] = 0.8  # residual mass strictly on token 19 (tokens 0 and V-1 have p=0)
    p_part[0, 1, 21] = 1.0
    p_part[0, 2, 0] = float("nan")  # corrupt inactive column beyond token_limits=2
    tval_part = torch.tensor([[True, True, False, False], [False, False, False, False]], dtype=torch.bool)
    for seed_try in range(8):
        req.seed[0] = 100 + seed_try
        out_part = v4.run(
            draft_support_ids=sup_dup,
            draft_support_probs=sup_dup_p,
            draft_tokens=d_tok_dup,
            draft_valid=d_val_dup,
            target_probs=p_part,
            target_valid=tval_part,
            slots=slots,
            generations=gens,
            live_rows=live,
            token_limits=torch.tensor([2, 1], dtype=torch.int32),
        )
        assert bool(out_part.valid[0].item()) is True
        if int(out_part.accepted_drafts[0].item()) == 0:
            assert int(out_part.token_ids[0, 0].item()) == 19
        else:
            assert out_part.token_ids[0, :2].tolist() == [9, 21]


def test_draft_weights_declare_weights_has_no_duplicate_views():
    import torch
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    from hyperflare_ampere_ada_recipes.components.linear import DenseLinearWeight
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_weights import (
        DraftConvWeights,
        DraftLayerWeights,
        DraftSelectorWeights,
        DraftWeights,
    )

    cfg = DraftConfig.from_dict(_sample_draft_dict(fmt="bf16"), _sample_target_config())

    def _dw(n: int, k: int) -> DenseLinearWeight:
        return DenseLinearWeight(weight=torch.zeros((n, k), dtype=torch.bfloat16))

    conv = DraftConvWeights(base_kernel=torch.zeros((2, 2, 8), dtype=torch.bfloat16), kernel_projection=_dw(4, 8))
    q_w, k_w, v_w = _dw(8, 8), _dw(4, 8), _dw(4, 8)
    layer = DraftLayerWeights(
        input_layernorm=torch.ones(8, dtype=torch.bfloat16),
        post_attention_layernorm=torch.ones(8, dtype=torch.bfloat16),
        attention_conv=conv,
        mlp_conv=DraftConvWeights(base_kernel=torch.zeros((2, 2, 8), dtype=torch.bfloat16), kernel_projection=_dw(4, 8)),
        q_norm=torch.ones(4, dtype=torch.bfloat16),
        k_norm=torch.ones(4, dtype=torch.bfloat16),
        qkv=(q_w, k_w, v_w),
        o_proj=_dw(8, 8),
        mlp_gate_up=(_dw(16, 8), _dw(16, 8)),
        mlp_down=_dw(8, 16),
    )
    assert layer.k_proj is k_w and layer.v_proj is v_w
    dw = DraftWeights(
        config=cfg,
        fc=_dw(8, 40),
        hidden_norm=torch.ones(8, dtype=torch.bfloat16),
        norm=torch.ones(8, dtype=torch.bfloat16),
        selector=DraftSelectorWeights(
            hidden_projection=_dw(4, 8),
            predecessor_codebook=torch.zeros((16, 4), dtype=torch.bfloat16),
            successor_codebook=torch.zeros((16, 4), dtype=torch.bfloat16),
        ),
        layers=(layer,),
        context_kv=None,
    )
    decl = declare_weights({"draft": dw}, components={"draft": "draft"})
    views = declared_views(decl)
    tensors = [
        next(elem for elem in item if isinstance(elem, torch.Tensor))
        if isinstance(item, tuple)
        else item.tensor
        for item in views
    ]
    ptrs = [t.data_ptr() for t in tensors]
    assert len(ptrs) == 21 and len(ptrs) == len(set(ptrs)), (
        f"DraftWeights must emit 21 unique weight views without aliased duplicates, got {len(ptrs)}"
    )


def _require_sm8x_cuda() -> None:
    import os
    import torch

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM80/SM86/SM89 CUDA tests")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cap = torch.cuda.get_device_capability()
    if cap not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"requires SM80/SM86/SM89 GPU, got SM{cap[0]}{cap[1]}")


def test_dflash2_triton_kernels_and_sparse_verify_cuda_parity():
    import torch
    from ignition.components.sampling import DeviceRequestState, RUNNING

    _require_sm8x_cuda()

    from hyperflare_ampere_ada_recipes.components.dflash2_kernels import (
        fused_context_kv_norm_rope_scatter,
        fused_draft_qk_norm_rope,
        grouped_conv_2d,
        grouped_conv_residual_norm,
        qwen3_rmsnorm,
        shortlist_topk,
        triton_commit_swa_verify,
        triton_stage_windows_fp8,
    )
    from hyperflare_ampere_ada_recipes.components.sparse_verification import PreparedSparseDraftVerification
    from hyperflare_ampere_ada_recipes.components.speculation import SpeculativeRngState

    dev = torch.device("cuda")
    torch.manual_seed(123)

    # Compare every GPU Triton kernel against CPU reference
    x_cpu = torch.randn(16, 256, dtype=torch.bfloat16)
    w_cpu = torch.randn(256, dtype=torch.bfloat16)
    idx_cpu = torch.tensor([1, 2, 3, 5, 9, 15], dtype=torch.int32)
    torch.testing.assert_close(
        qwen3_rmsnorm(x_cpu.to(dev), w_cpu.to(dev), 1e-5, indices=idx_cpu.to(dev)).cpu(),
        qwen3_rmsnorm(x_cpu, w_cpu, 1e-5, indices=idx_cpu),
        atol=1e-2,
        rtol=1e-2,
    )

    delta_cpu = torch.randn(16, 2 * 2 * (256 // 16), dtype=torch.bfloat16) * 0.2
    base_cpu = torch.randn(2, 2, 256, dtype=torch.bfloat16) * 0.2
    res_cpu = torch.randn(16, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(
        grouped_conv_2d(x_cpu.to(dev), delta_cpu.to(dev), base_cpu.to(dev), group=16, width=16, taps=2, side=0).cpu(),
        grouped_conv_2d(x_cpu, delta_cpu, base_cpu, group=16, width=16, taps=2, side=0),
        atol=1e-2,
        rtol=1e-2,
    )
    gr_gpu, gn_gpu = grouped_conv_residual_norm(
        x_cpu.to(dev), delta_cpu.to(dev), base_cpu.to(dev), res_cpu.to(dev), w_cpu.to(dev),
        group=16, width=16, taps=2, side=1, eps=1e-5,
    )
    gr_cpu, gn_cpu = grouped_conv_residual_norm(
        x_cpu, delta_cpu, base_cpu, res_cpu, w_cpu,
        group=16, width=16, taps=2, side=1, eps=1e-5,
    )
    torch.testing.assert_close(gr_gpu.cpu(), gr_cpu, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gn_gpu.cpu(), gn_cpu, atol=2e-2, rtol=2e-2)

    # Draft QK norm + RoPE + FP8 context ring scatter + staging + verify commit
    toks, nq, nkv, hd = 16, 32, 8, 128
    q_in = torch.randn(toks, nq * hd, dtype=torch.bfloat16)
    k_in = torch.randn(toks, nkv * hd, dtype=torch.bfloat16)
    v_in = torch.randn(toks, nkv * hd, dtype=torch.bfloat16)
    qw = torch.randn(hd, dtype=torch.bfloat16)
    kw = torch.randn(hd, dtype=torch.bfloat16)
    cos = torch.randn(toks, hd // 2, dtype=torch.bfloat16)
    sin = torch.randn(toks, hd // 2, dtype=torch.bfloat16)
    qo_c, ko_c = torch.empty(toks, nq, hd, dtype=torch.bfloat16), torch.empty(toks, nkv, hd, dtype=torch.bfloat16)
    qo_g, ko_g = qo_c.to(dev), ko_c.to(dev)
    fused_draft_qk_norm_rope(q_in, k_in, qw, kw, cos, sin, qo_c, ko_c, num_q_heads=nq, num_kv_heads=nkv, head_dim=hd, eps=1e-5)
    fused_draft_qk_norm_rope(
        q_in.to(dev), k_in.to(dev), qw.to(dev), kw.to(dev), cos.to(dev), sin.to(dev), qo_g, ko_g,
        num_q_heads=nq, num_kv_heads=nkv, head_dim=hd, eps=1e-5,
    )
    torch.testing.assert_close(qo_g.cpu(), qo_c, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ko_g.cpu(), ko_c, atol=2e-2, rtol=2e-2)

    ring_k_c = torch.zeros(2, 2048, nkv, hd, dtype=torch.float8_e4m3fn)
    ring_v_c = torch.zeros_like(ring_k_c)
    ring_k_g, ring_v_g = ring_k_c.to(dev), ring_v_c.to(dev)
    slots_c = torch.arange(toks, dtype=torch.int64) + 2048
    fused_context_kv_norm_rope_scatter(
        k_in, v_in, kw, cos, sin, ring_k_c, ring_v_c, slots_c, num_kv_heads=nkv, head_dim=hd, eps=1e-5, ring_size=2048
    )
    fused_context_kv_norm_rope_scatter(
        k_in.to(dev), v_in.to(dev), kw.to(dev), cos.to(dev), sin.to(dev), ring_k_g, ring_v_g, slots_c.to(dev),
        num_kv_heads=nkv, head_dim=hd, eps=1e-5, ring_size=2048,
    )
    torch.testing.assert_close(ring_k_g.cpu().float(), ring_k_c.float(), atol=0.125, rtol=0.05)
    torch.testing.assert_close(ring_v_g.cpu().float(), ring_v_c.float(), atol=0.125, rtol=0.05)

    # Staging + commit FP8 parity
    dst_k_c = torch.zeros(17, 128, nkv, hd, dtype=torch.float8_e4m3fn)
    dst_v_c = torch.zeros_like(dst_k_c)
    dst_k_g, dst_v_g = dst_k_c.to(dev), dst_v_c.to(dev)
    sr = torch.tensor([1], dtype=torch.int64)
    hs = torch.tensor([16], dtype=torch.int32)
    req_ids = torch.zeros(toks, dtype=torch.int64)
    offs = torch.arange(toks, dtype=torch.int64)
    triton_stage_windows_fp8(
        ring_k_c, ring_v_c, ko_c, v_in.view(toks, nkv, hd), sr, hs, req_ids, offs, dst_k_c, dst_v_c,
        ring_size=2048, page_size=128, pages_per_row=17,
    )
    triton_stage_windows_fp8(
        ring_k_g, ring_v_g, ko_g, v_in.view(toks, nkv, hd).to(dev), sr.to(dev), hs.to(dev),
        req_ids.to(dev), offs.to(dev), dst_k_g, dst_v_g,
        ring_size=2048, page_size=128, pages_per_row=17,
    )
    torch.testing.assert_close(dst_k_g[0, :32].cpu().float(), dst_k_c[0, :32].float(), atol=0.125, rtol=0.05)
    torch.testing.assert_close(dst_v_g[0, :32].cpu().float(), dst_v_c[0, :32].float(), atol=0.125, rtol=0.05)

    triton_commit_swa_verify(
        ko_g, v_in.view(toks, nkv, hd).to(dev), ring_k_g, ring_v_g,
        sr.to(dev), torch.tensor([16], dtype=torch.int64, device=dev),
        torch.tensor([5], dtype=torch.int64, device=dev), req_ids.to(dev), offs.to(dev), ring_size=2048,
    )
    assert (ring_k_g[1, 21:32].cpu().float() == 0).all()

    # Sparse verification on GPU (accept-all, mid-chain reject, and width == 1)
    vocab = 2048
    req_g = DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=4)
    req_g.generation[0] = 3
    req_g.status[0] = RUNNING
    req_g.seed[0] = 777
    rng_g = SpeculativeRngState.allocate(dev, capacity=4)
    slots_g = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    gens_g = torch.tensor([3, 0], dtype=torch.int64, device=dev)
    live_g = torch.tensor([1], dtype=torch.int32, device=dev)

    verifier = PreparedSparseDraftVerification(
        batch=2, width=8, support_width=16, vocab_size=vocab, requests=req_g, rng=rng_g, device=dev
    )
    sup_ids_g = torch.zeros(2, 7, 16, dtype=torch.int64, device=dev)
    sup_probs_g = torch.zeros(2, 7, 16, dtype=torch.float32, device=dev)
    for k in range(7):
        sup_ids_g[0, k, 0] = 10 + k
        sup_probs_g[0, k, 0] = 1.0
    d_tok_g = torch.tensor([[10, 11, 12, 13, 14, 15, 16], [0] * 7], dtype=torch.int64, device=dev)
    d_val_g = torch.ones(2, 7, dtype=torch.bool, device=dev)
    p_g = torch.zeros(2, 8, vocab, dtype=torch.float32, device=dev)
    p_g[0, 0, 10] = 1.0
    p_g[0, 1, 11] = 1.0
    p_g[0, 2, 999] = 1.0  # guaranteed rejection at k=2 -> residual picks 999
    for k in range(3, 8):
        p_g[0, k, 10 + k] = 1.0
    tval_g = torch.ones(2, 8, dtype=torch.bool, device=dev)
    acc = verifier.run(
        draft_support_ids=sup_ids_g,
        draft_support_probs=sup_probs_g,
        draft_tokens=d_tok_g,
        draft_valid=d_val_g,
        target_probs=p_g,
        target_valid=tval_g,
        slots=slots_g,
        generations=gens_g,
        live_rows=live_g,
        token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc.valid[0].item()) is True and bool(acc.valid[1].item()) is False
    assert int(acc.accepted_drafts[0].item()) == 2
    assert int(acc.proposed_count[0].item()) == 3
    assert acc.token_ids[0, :3].cpu().tolist() == [10, 11, 999]
    assert float(acc.survival[0, 1].item()) == pytest.approx(1.0)
    assert float(acc.survival[0, 2].item()) == pytest.approx(0.0)

    # shortlist_topk on GPU (BF16 direct top-k -> FP32 output values)
    lg = torch.randn(4, 2100, dtype=torch.bfloat16, device=dev)
    lg[:, 2060] = 1000.0
    vals_g, ids_g = shortlist_topk(lg, k=16, valid_vocab=2048)
    assert vals_g.shape == (4, 16) and vals_g.dtype == torch.float32 and ids_g.shape == (4, 16)
    assert (ids_g < 2048).all()

    # GPU fail-closed & edge-case verification parity:
    # (a) p_tok == 0 & q_tok == 0 MUST reject (never accept)
    sup_ids_zero_g = sup_ids_g.clone()
    sup_ids_zero_g[0, 0, 0] = 42  # draft token is 10 -> q(10)=0, p(10)=0
    p_zero_g = p_g.clone()
    p_zero_g[0, 0, 10] = 0.0
    p_zero_g[0, 0, 777] = 1.0
    acc_zero = verifier.run(
        draft_support_ids=sup_ids_zero_g, draft_support_probs=sup_probs_g, draft_tokens=d_tok_g, draft_valid=d_val_g,
        target_probs=p_zero_g, target_valid=tval_g, slots=slots_g, generations=gens_g, live_rows=live_g,
        token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc_zero.valid[0].item()) is True
    assert int(acc_zero.accepted_drafts[0].item()) == 0
    assert int(acc_zero.token_ids[0, 0].item()) == 777

    # (b) total_mass == 0 fallback MUST pick argmax(p_vec) (not token 0)
    p_eq_g = p_g.clone()
    p_eq_g[0, 0, :] = 0.0
    p_eq_g[0, 0, 500] = 0.3
    p_eq_g[0, 0, 600] = 0.7
    sup_ids_eq_g = sup_ids_g.clone()
    sup_probs_eq_g = sup_probs_g.clone()
    sup_ids_eq_g[0, 0, :] = 0
    sup_probs_eq_g[0, 0, :] = 0.0
    sup_ids_eq_g[0, 0, 0] = 500
    sup_probs_eq_g[0, 0, 0] = 0.3
    sup_ids_eq_g[0, 0, 1] = 600
    sup_probs_eq_g[0, 0, 1] = 0.7
    d_tok_eq_g = d_tok_g.clone()
    d_tok_eq_g[0, 0] = 700  # p=0, q=0 -> reject at k=0, residual max(p-q, 0)=0 -> argmax(p)=600
    acc_eq = verifier.run(
        draft_support_ids=sup_ids_eq_g, draft_support_probs=sup_probs_eq_g, draft_tokens=d_tok_eq_g, draft_valid=d_val_g,
        target_probs=p_eq_g, target_valid=tval_g, slots=slots_g, generations=gens_g, live_rows=live_g,
        token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc_eq.valid[0].item()) is True
    assert int(acc_eq.token_ids[0, 0].item()) == 600

    # (c) Corrupt target column k=7 (!= reject_step) fails closed and resets survival to -1.0
    p_bad_g = p_g.clone()
    p_bad_g[0, 7, 17] = 0.5
    acc_bad = verifier.run(
        draft_support_ids=sup_ids_g, draft_support_probs=sup_probs_g, draft_tokens=d_tok_g, draft_valid=d_val_g,
        target_probs=p_bad_g, target_valid=tval_g, slots=slots_g, generations=gens_g, live_rows=live_g,
        token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc_bad.valid[0].item()) is False
    assert acc_bad.survival[0].cpu().tolist() == [-1.0] * 7

    # (d) GPU width == 1 target-only draw + accept-all on width == 8
    v1_g = PreparedSparseDraftVerification(
        batch=2, width=1, support_width=16, vocab_size=vocab, requests=req_g, rng=rng_g, device=dev
    )
    v1_g.prepare()
    p1_g = torch.zeros(2, 1, vocab, dtype=torch.float32, device=dev)
    p1_g[0, 0, 1337] = 1.0
    p1_g[1, 0, 0] = 1.0
    acc_w1 = v1_g.run(
        draft_support_ids=None, draft_support_probs=None, draft_tokens=None, draft_valid=None,
        target_probs=p1_g, target_valid=torch.ones(2, 1, dtype=torch.bool, device=dev),
        slots=slots_g, generations=gens_g, live_rows=live_g,
        token_limits=torch.tensor([1, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc_w1.valid[0].item()) is True and int(acc_w1.token_ids[0, 0].item()) == 1337

    p_all_g = torch.zeros(2, 8, vocab, dtype=torch.float32, device=dev)
    for k in range(8):
        p_all_g[0, k, 10 + k] = 1.0
    acc_all = verifier.run(
        draft_support_ids=sup_ids_g, draft_support_probs=sup_probs_g, draft_tokens=d_tok_g, draft_valid=d_val_g,
        target_probs=p_all_g, target_valid=tval_g, slots=slots_g, generations=gens_g, live_rows=live_g,
        token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
    )
    assert bool(acc_all.valid[0].item()) is True and int(acc_all.accepted_drafts[0].item()) == 7
    assert acc_all.token_ids[0].cpu().tolist() == [10, 11, 12, 13, 14, 15, 16, 17]

    # (e) Stochastic GPU-vs-CPU bit-exact verification parity across 12 seeds on multi-block V=2048
    req_c = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    req_c.generation[0] = 3
    req_c.status[0] = RUNNING
    rng_c = SpeculativeRngState.allocate("cpu", capacity=4)
    verifier_c = PreparedSparseDraftVerification(
        batch=2, width=8, support_width=16, vocab_size=vocab, requests=req_c, rng=rng_c, device="cpu"
    )
    torch.manual_seed(999)
    p_stoch_c = torch.zeros(2, 8, vocab, dtype=torch.float32)
    # Place sparse positive residual mass across multiple 1024-token blocks (leaving 0 and V-1 at 0.0)
    nz_cols = torch.tensor([5, 17, 513, 1024, 1500, 2000], dtype=torch.int64)
    for k in range(8):
        w_rand = torch.rand(nz_cols.numel(), dtype=torch.float32) + 0.05
        p_stoch_c[0, k, nz_cols] = w_rand / w_rand.sum()
        p_stoch_c[1, k, 5] = 1.0
    sup_ids_sc = torch.zeros(2, 7, 16, dtype=torch.int64)
    sup_probs_sc = torch.zeros(2, 7, 16, dtype=torch.float32)
    d_tok_sc = torch.zeros(2, 7, dtype=torch.int64)
    for k in range(7):
        q_rand = torch.rand(nz_cols.numel(), dtype=torch.float32) + 0.05
        q_rand = q_rand / q_rand.sum()
        sup_ids_sc[0, k, : nz_cols.numel()] = nz_cols
        sup_probs_sc[0, k, : nz_cols.numel()] = q_rand
        d_tok_sc[0, k] = nz_cols[k % nz_cols.numel()]
    for seed_val in range(12):
        req_c.seed[0] = 0x1000_0000_0000_0000 + seed_val * 7919
        req_g.seed[0] = 0x1000_0000_0000_0000 + seed_val * 7919
        out_c = verifier_c.run(
            draft_support_ids=sup_ids_sc, draft_support_probs=sup_probs_sc, draft_tokens=d_tok_sc,
            draft_valid=torch.ones(2, 7, dtype=torch.bool),
            target_probs=p_stoch_c, target_valid=torch.ones(2, 8, dtype=torch.bool),
            slots=torch.tensor([0, -1], dtype=torch.int32),
            generations=torch.tensor([3, 0], dtype=torch.int64),
            live_rows=torch.tensor([1], dtype=torch.int32),
            token_limits=torch.tensor([8, 1], dtype=torch.int32),
        )
        out_g = verifier.run(
            draft_support_ids=sup_ids_sc.to(dev), draft_support_probs=sup_probs_sc.to(dev), draft_tokens=d_tok_sc.to(dev),
            draft_valid=d_val_g, target_probs=p_stoch_c.to(dev), target_valid=tval_g,
            slots=slots_g, generations=gens_g, live_rows=live_g,
            token_limits=torch.tensor([8, 1], dtype=torch.int32, device=dev),
        )
        assert int(out_g.accepted_drafts[0].item()) == int(out_c.accepted_drafts[0].item())
        cnt = int(out_c.proposed_count[0].item())
        assert out_g.token_ids[0, :cnt].cpu().tolist() == out_c.token_ids[0, :cnt].tolist()
        assert all(tok in nz_cols.tolist() for tok in out_g.token_ids[0, :cnt].cpu().tolist())


def test_sparse_verify_and_compact_commit_cuda_graph_capture_and_pool_disjointness():
    import torch
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.scratch import GraphBufferPool

    _require_sm8x_cuda()

    from hyperflare_ampere_ada_recipes.components.draft_sampling import draft_block_layout
    from hyperflare_ampere_ada_recipes.components.sparse_verification import PreparedSparseDraftVerification
    from hyperflare_ampere_ada_recipes.components.speculation import (
        PreparedSpeculativeCommit,
        PreparedSpeculativeDistributions,
        SpeculativeRngState,
    )

    dev = torch.device("cuda")
    batch, width, packed_tokens, vocab = 2, 4, 6, 1024
    pool_buf = GraphBufferPool(dev, chunk_bytes=1 << 20)
    round_cursor = pool_buf.cursor()

    # Allocate block_state BEFORE forking draft_cursor / verify_cursor (matching PreparedDFlashRound)
    blk_layout = draft_block_layout(batch, width - 1, support_width=16, compact=True)
    block_state = {k: round_cursor.zeros(shape, dt) for k, (shape, dt) in blk_layout.items()}
    draft_cursor = round_cursor.fork()
    verify_cursor = round_cursor.fork()
    draft_dummy = draft_cursor.zeros((batch, width - 1, 16), torch.float32)

    req = DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=4)
    req.generation[0] = 5
    req.status[0] = RUNNING
    req.pending_token[0] = 11
    req.max_new_tokens[0] = 16
    req.parameters[0, 0] = 1.0  # temperature
    req.parameters[0, 1] = 1.0  # top_p
    req.parameters[0, 2] = 0.0  # min_p
    req.parameters[0, 3] = 1.0  # repetition_penalty
    req.seed[0] = 0x1234_5678_9ABC_DEF0
    rng = SpeculativeRngState.allocate(dev, capacity=4)
    completion = CompletionOutputs.allocate((2, 4, VECTOR_TOKENS_FIELD + width), device=dev)
    frame = torch.zeros((1,), dtype=torch.int32, device=dev)
    sequence = torch.tensor([1], dtype=torch.int64, device=dev)

    slots = torch.tensor([0, -1], dtype=torch.int32, device=dev)
    gens = torch.tensor([5, 0], dtype=torch.int64, device=dev)
    live = torch.tensor([1], dtype=torch.int32, device=dev)
    limits = torch.tensor([width, 1], dtype=torch.int32, device=dev)
    candidates = torch.tensor([[11, 21, 22, 23], [0, 0, 0, 0]], dtype=torch.int64, device=dev)
    sample_indices = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int64, device=dev)
    logits_2d = torch.zeros((packed_tokens, vocab), dtype=torch.bfloat16, device=dev)
    logits_2d[0, 21] = 12.0
    logits_2d[1, 22] = 12.0
    logits_2d[2, 23] = 12.0
    logits_2d[3, 24] = 12.0

    dist_layout = PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab)
    dist_ws = {k: verify_cursor.zeros(shape, dt) for k, (shape, dt) in dist_layout.items()}
    target_dist = PreparedSpeculativeDistributions(
        logits_2d,
        req,
        slots,
        gens,
        live,
        block_state["sampled"],
        token_limits=limits,
        workspace=dist_ws,
        sample_indices=sample_indices,
        batch=batch,
        width=width,
    )
    target_dist.prepare()
    verify_op = PreparedSparseDraftVerification(
        batch=batch, width=width, support_width=16, vocab_size=vocab, requests=req, rng=rng, device=dev, buffers=verify_cursor
    )
    verify_op.prepare()
    commit_op = PreparedSpeculativeCommit(
        req,
        verify_op.output,
        candidates,
        slots,
        gens,
        live,
        completion,
        frame,
        sequence,
        logits=logits_2d,
        compact_logits=True,
        rng=rng,
        token_limits=limits,
        draft_context_lag=0,
        buffers=verify_cursor,
    )
    commit_op.prepare()
    round_cursor.join(draft_cursor, verify_cursor)

    # Assert ZERO byte overlap between block_state and EVERY verify_cursor / draft_cursor buffer!
    def _span(t: torch.Tensor) -> tuple[int, int]:
        return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()

    def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] < b[1] and b[0] < a[1]

    protected = [_span(t) for t in block_state.values()]
    check_targets = [draft_dummy, *dist_ws.values(), verify_op.output.token_ids, verify_op._seeds, verify_op._offsets]
    for tgt in check_targets:
        sp = _span(tgt)
        for p in protected:
            assert not _overlaps(sp, p), "block_state must never alias draft_cursor or verify_cursor"

    # Populate block_state and capture + replay a real CUDA graph (including compact_logits logprobs path with requested > 0!)
    block_state["support_ids"].zero_()
    block_state["support_probabilities"].zero_()
    for k, tok in enumerate((21, 22, 23)):
        block_state["support_ids"][0, k, 0] = tok
        block_state["support_probabilities"][0, k, 0] = 1.0
    block_state["sampled"][0].copy_(torch.tensor([21, 22, 23], dtype=torch.int64, device=dev))
    block_state["valid"][0].fill_(True)
    if commit_op.requested is not None:
        commit_op.requested[0] = 4

    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        # Reset request state for clean capture (verify_op.prepare() & commit_op.prepare() compiled kernels eagerly)
        req.status[0] = RUNNING
        req.consumed_tokens[0] = 10
        req.generated_tokens[0] = 0
        req.pending_token[0] = 11
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            target_dist()
            verify_op.run(
                draft_support_ids=block_state["support_ids"],
                draft_support_probs=block_state["support_probabilities"],
                draft_tokens=block_state["sampled"],
                draft_valid=block_state["valid"],
                target_probs=target_dist.probabilities,
                target_valid=target_dist.valid,
                slots=slots,
                generations=gens,
                live_rows=live,
                token_limits=limits,
            )
            commit_op(logits_2d, sample_indices=sample_indices)
        # Reset and replay captured graph
        req.status[0] = RUNNING
        req.consumed_tokens[0] = 10
        req.generated_tokens[0] = 0
        req.pending_token[0] = 11
        graph.replay()
    torch.cuda.synchronize(dev)

    assert int(commit_op.emitted_count[0].item()) == 4
    assert commit_op.emitted_ids[0].cpu().tolist() == [21, 22, 23, 24]
    assert int(req.consumed_tokens[0].item()) == 14
    assert int(req.pending_token[0].item()) == 24
    # Verify completion record reports draft_cursor = consumed (draft_context_lag=0)
    assert int(completion.records[0, 0, 13].item()) == 14


def test_flashinfer_fa2_noncausal_swa2048_fp8_parity():
    import math
    import torch

    _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        FlashInferFA2PagedAttention,
        FlashInferFA2Workspace,
    )

    dev = torch.device("cuda")
    torch.manual_seed(42)
    nq, nkv, hd, page_size, hist_len, q_len = 32, 8, 128, 128, 2048, 16
    kv_len = hist_len + q_len
    pages = (kv_len + page_size - 1) // page_size
    k_cache = torch.randn(pages, page_size, nkv, hd, dtype=torch.bfloat16, device=dev).clamp(-448, 448).to(
        torch.float8_e4m3fn
    )
    v_cache = torch.randn(pages, page_size, nkv, hd, dtype=torch.bfloat16, device=dev).clamp(-448, 448).to(
        torch.float8_e4m3fn
    )
    q = torch.randn(q_len, nq, hd, dtype=torch.bfloat16, device=dev)
    ws = FlashInferFA2Workspace(dev)
    fa2 = FlashInferFA2PagedAttention(
        num_qo_heads=nq,
        num_kv_heads=nkv,
        head_dim_qk=hd,
        head_dim_vo=hd,
        page_size=page_size,
        max_tokens=q_len,
        batch_size=1,
        max_pages=pages,
        workspace=ws,
        k_cache_sample=k_cache,
        v_cache_sample=v_cache,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        causal=False,
        window_left=-1,
    )
    qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
    page_table = torch.arange(pages, dtype=torch.int32, device=dev).unsqueeze(0)
    kv_lengths = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    out = torch.empty((q_len, nq, hd), dtype=torch.bfloat16, device=dev)
    fa2(q, k_cache, v_cache, page_table, kv_lengths, qo_indptr, out)
    k_flat = k_cache.reshape(-1, nkv, hd)[:kv_len].float().repeat_interleave(nq // nkv, dim=1)
    v_flat = v_cache.reshape(-1, nkv, hd)[:kv_len].float().repeat_interleave(nq // nkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_flat) / math.sqrt(hd)
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v_flat).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

