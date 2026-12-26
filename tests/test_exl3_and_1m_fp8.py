# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract, planning, and EXL3/1M FP8 KV tests for Ampere and Ada."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3_DENSE_BITS,
    EXL3LinearWeight,
    Exl3Scratch,
    PreparedExl3Linear,
    exl3_bits_from_trellis,
    is_exl3_quantization,
)
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import (
    WEIGHTS_FORMATS,
    ModelConfig,
)
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    _EMBEDDING_BF16_BYTES,
    inspect_replacement,
)

_REAL_EXL3_CHECKPOINT = Path("/data/models/Muse-Glimmer-1.5-30B-exl3-2.60bpw-ptq")


def _sample_exl3_config(*, include_inline_quant: bool = True, codebook: str = "mul1") -> dict:
    raw: dict = {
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
    }
    if include_inline_quant:
        raw["quantization_config"] = {
            "quant_method": "exl3",
            "version": "1.7.5",
            "bits": 2.47,
            "head_bits": 5,
            "codebook": codebook,
        }
    return raw


def _gpu(index: int, *, capability: tuple[int, int], total_gib: int = 24, free_gib: float = 23.5) -> planning.Gpu:
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        total_bytes=total_gib << 30,
        free_bytes=int(free_gib * (1 << 30)),
        capability=capability,
    )


def _write_fake_safetensors_header(path: Path, tensors: dict[str, int]) -> None:
    """Write a minimal valid safetensors file header with exact byte spans (empty payload)."""
    offset = 0
    header: dict[str, object] = {}
    for name, nbytes in tensors.items():
        header[name] = {"dtype": "U8", "shape": [nbytes], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)


# ---------------------------------------------------------------------------
# Offline import purity (subprocess verified)
# ---------------------------------------------------------------------------


def test_exl3_and_recipe_offline_imports_stay_free_of_gpu_and_blackwell_modules():
    worktree_root = Path(__file__).resolve().parents[1]
    script = f"""
import contextlib
import io
from pathlib import Path
import sys

from hyperflare_ampere_ada_recipes import cli, components, parameters, recipes
from hyperflare_ampere_ada_recipes.components import exl3
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import config, recipe

expected_root = Path({str(worktree_root)!r}).resolve()
assert Path(exl3.__file__).resolve().is_relative_to(expected_root)
assert components.EXL3_DENSE_BITS == (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
assert components.is_exl3_quantization({{"quantization_config": {{"quant_method": "exl3"}}}})
assert components.exl3_bits_from_trellis((416, 1248, 40)) == 2.5
assert config.WEIGHTS_FORMATS == ("int4", "nvfp4", "exl3")
assert recipe.RECIPE.context == 1_048_576

with contextlib.redirect_stdout(io.StringIO()):
    try:
        cli.main(["export", "muse-glimmer-1.5-30b-int4", "--help"])
    except SystemExit as exc:
        assert exc.code == 0

blocked = {{
    "torch",
    "triton",
    "flashinfer",
    "humming",
    "exllamav3",
    "exllamav3_ext",
    "hyperflare_recipes",
    "b12x",
    "cuda",
}}
loaded = blocked & set(sys.modules)
assert not loaded, f"unexpected offline imports: {{loaded}}"
"""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{worktree_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(worktree_root)
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# components/exl3.py unit contracts
# ---------------------------------------------------------------------------


def test_exl3_bits_and_quantization_detection():
    assert EXL3_DENSE_BITS == (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
    for bits in EXL3_DENSE_BITS:
        tile_width = int(round(16 * bits))
        assert exl3_bits_from_trellis((16, 32, tile_width)) == bits

    for bad_shape in ((16, 32), (0, 32, 64), (16, 32, 0), (16, 32, 20), (16, 32, 72), (16, 32, 144)):
        with pytest.raises(ValueError):
            exl3_bits_from_trellis(bad_shape)

    assert is_exl3_quantization({"quant_method": "exl3"})
    assert is_exl3_quantization({"quantization_config": {"quant_method": "EXL3"}})
    assert is_exl3_quantization({"quant_format": "exl3"})
    assert not is_exl3_quantization({"quant_method": "fractional_q4"})
    assert not is_exl3_quantization({"quantization_config": {"quant_method": "modelopt"}})
    assert not is_exl3_quantization(None)


def test_exl3_linear_weight_validation_and_128_padded_lm_head():
    import torch

    # Valid unpadded half-integer MUL1 projection (2.5 bpw).
    w = EXL3LinearWeight(
        shape_n=256,
        shape_k=128,
        trellis=torch.zeros((8, 16, 40), dtype=torch.int16),
        suh=torch.ones((128,), dtype=torch.float16),
        svh=torch.ones((256,), dtype=torch.float16),
        bits=2.5,
        mul1=True,
    )
    assert w.bits == 2.5
    assert w.padded_out_features == 256
    assert w.torch_dtype == torch.bfloat16

    # Valid 128-padded head (e.g. vocab 192 -> padded 256, mirroring 202048 -> 202112).
    w_head = EXL3LinearWeight(
        shape_n=192,
        shape_k=128,
        trellis=torch.zeros((8, 16, 80), dtype=torch.int16),
        suh=torch.ones((128,), dtype=torch.float16),
        svh=torch.ones((256,), dtype=torch.float16),
        bits=5,
        mul1=True,
        padded_out_features=256,
    )
    assert w_head.out_features == 192
    assert w_head.padded_out_features == 256

    # Half-integer bitrate without mul1 fails closed.
    with pytest.raises(ValueError, match="requires mul1=True"):
        EXL3LinearWeight(
            shape_n=256,
            shape_k=128,
            trellis=torch.zeros((8, 16, 40), dtype=torch.int16),
            suh=torch.ones((128,), dtype=torch.float16),
            svh=torch.ones((256,), dtype=torch.float16),
            bits=2.5,
            mul1=False,
        )

    # Mutually exclusive codebooks fail closed.
    with pytest.raises(ValueError, match="both mul1 and mcg"):
        EXL3LinearWeight(
            shape_n=256,
            shape_k=128,
            trellis=torch.zeros((8, 16, 64), dtype=torch.int16),
            suh=torch.ones((128,), dtype=torch.float16),
            svh=torch.ones((256,), dtype=torch.float16),
            bits=4,
            mul1=True,
            mcg=True,
        )

    # Wrong trellis dtype fails closed.
    with pytest.raises(ValueError, match="3D int16"):
        EXL3LinearWeight(
            shape_n=256,
            shape_k=128,
            trellis=torch.zeros((8, 16, 64), dtype=torch.int32),
            suh=torch.ones((128,), dtype=torch.float16),
            svh=torch.ones((256,), dtype=torch.float16),
            bits=4,
        )

    # Mismatched suh / svh dtypes or shapes fail closed.
    with pytest.raises(ValueError, match="suh expected float16"):
        EXL3LinearWeight(
            shape_n=256,
            shape_k=128,
            trellis=torch.zeros((8, 16, 64), dtype=torch.int16),
            suh=torch.ones((128,), dtype=torch.bfloat16),
            svh=torch.ones((256,), dtype=torch.float16),
            bits=4,
        )
    with pytest.raises(ValueError, match="svh expected float16"):
        EXL3LinearWeight(
            shape_n=256,
            shape_k=128,
            trellis=torch.zeros((8, 16, 64), dtype=torch.int16),
            suh=torch.ones((128,), dtype=torch.float16),
            svh=torch.ones((128,), dtype=torch.float16),
            bits=4,
        )


def test_prepared_exl3_linear_weight_container_and_padded_forward(monkeypatch):
    import torch
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    import hyperflare_ampere_ada_recipes.components.exl3 as exl3_mod

    trellis = torch.zeros((8, 16, 80), dtype=torch.int16)
    suh = torch.ones((128,), dtype=torch.float16)
    svh = torch.ones((256,), dtype=torch.float16)
    bias = torch.linspace(-0.5, 0.5, 192, dtype=torch.float16)

    scratch = Exl3Scratch.allocate(max_input_elems=4 * 128, max_output_elems=4 * 256, device="cpu")
    linear = PreparedExl3Linear(
        EXL3LinearWeight(
            shape_n=192,
            shape_k=128,
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=5,
            mul1=True,
            bias=bias,
            padded_out_features=256,
        ),
        scratch=scratch,
        persist=False,
    )

    @dataclass
    class _Root:
        head: PreparedExl3Linear

    views = list(declared_views(declare_weights(_Root(head=linear), components=("head",), layers=())))
    names = {name for name, _, _, _, _ in views}
    tensors = [tensor for _, _, tensor, _, _ in views]
    assert names == {
        "weights.head.trellis",
        "weights.head.suh",
        "weights.head.svh",
        "weights.head.bias",
    }
    assert all(tensor is not scratch.x_fp16 and tensor is not scratch.xh_fp16 and tensor is not scratch.y_fp16 for tensor in tensors)

    # Exercise both rows==1 (BC_LinearEXL3) and rows>1 (exl3_gemm) paths with a stubbed extension,
    # verifying padded 256->192 output slicing and bias addition without extra allocation.
    calls: list[str] = []

    class _StubBC:
        def __init__(self, t, su, sv, bits, b, mcg, mul1, xh):
            assert t is linear.trellis and su is linear.suh and sv is linear.svh
            assert bits == 5 and b is None and not mcg and mul1
            assert tuple(xh.shape) == (1, 128) and xh.dtype == torch.float16
            self.xh = xh

        def run(self, x_fp16, y_fp16):
            calls.append(f"bc:{tuple(x_fp16.shape)}->{tuple(y_fp16.shape)}")
            row_sum = x_fp16.float().sum(dim=-1, keepdim=True)
            cols = torch.arange(y_fp16.shape[-1], dtype=torch.float32).unsqueeze(0) * 0.01
            y_fp16.copy_((row_sum + cols).to(torch.float16))

    class _StubExt:
        BC_LinearEXL3 = _StubBC

        @staticmethod
        def exl3_gemm(x_fp16, t, y_fp16, su, xh_fp16, sv, force_shape, mcg, mul1, force_sms):
            assert t is linear.trellis and su is linear.suh and sv is linear.svh
            assert tuple(xh_fp16.shape) == tuple(x_fp16.shape)
            assert force_shape == -1 and not mcg and mul1 and force_sms == 0
            calls.append(f"gemm:{tuple(x_fp16.shape)}->{tuple(y_fp16.shape)}")
            row_sum = x_fp16.float().sum(dim=-1, keepdim=True)
            cols = torch.arange(y_fp16.shape[-1], dtype=torch.float32).unsqueeze(0) * 0.01
            y_fp16.copy_((row_sum + cols).to(torch.float16))

    monkeypatch.setattr(exl3_mod, "_CACHED_EXL3_EXT", _StubExt)

    x1 = torch.ones((1, 128), dtype=torch.bfloat16) * 0.25
    out1 = torch.empty((1, 192), dtype=torch.bfloat16)
    ret1 = linear.forward(x1, output=out1)
    assert ret1 is out1
    expected1 = (32.0 + torch.arange(192, dtype=torch.float32) * 0.01 + bias.float()).to(torch.bfloat16).unsqueeze(0)
    torch.testing.assert_close(out1, expected1, atol=2e-1, rtol=2e-2)

    x3 = torch.ones((3, 128), dtype=torch.bfloat16) * 0.5
    out3 = torch.empty((3, 192), dtype=torch.bfloat16)
    ret3 = linear.forward(x3, output=out3)
    assert ret3 is out3
    expected3 = (64.0 + torch.arange(192, dtype=torch.float32) * 0.01 + bias.float()).to(torch.bfloat16).unsqueeze(0).expand(3, -1)
    torch.testing.assert_close(out3, expected3, atol=2e-1, rtol=2e-2)

    assert calls == ["bc:(1, 128)->(1, 256)", "gemm:(3, 128)->(3, 256)"]


# ---------------------------------------------------------------------------
# Muse Glimmer EXL3 config, inspection, --host-embed, and 1M SM86 FP8 KV planning
# ---------------------------------------------------------------------------


def test_model_config_loads_exl3_inline_and_sidecar(tmp_path):
    assert WEIGHTS_FORMATS == ("int4", "nvfp4", "exl3")

    inline_dir = tmp_path / "inline"
    inline_dir.mkdir()
    (inline_dir / "config.json").write_text(json.dumps(_sample_exl3_config(include_inline_quant=True)), encoding="utf-8")
    cfg_inline = ModelConfig.load(inline_dir)
    assert cfg_inline.weights_format == "exl3"
    assert cfg_inline.quantization["quant_method"] == "exl3"
    assert cfg_inline.quantization["codebook"] == "mul1"

    sidecar_dir = tmp_path / "sidecar"
    sidecar_dir.mkdir()
    (sidecar_dir / "config.json").write_text(json.dumps(_sample_exl3_config(include_inline_quant=False)), encoding="utf-8")
    (sidecar_dir / "quantization_config.json").write_text(
        json.dumps(
            {
                "quant_method": "exl3",
                "version": "1.7.5",
                "bits": 2.47,
                "head_bits": 5,
                "codebook": "mul1",
                "tensor_storage": {
                    "model.language_model.embed_tokens": {
                        "stored_tensors": {
                            "model.language_model.embed_tokens.weight": {
                                "shape": [202048, 6656],
                                "n_bytes": _EMBEDDING_BF16_BYTES,
                                "dtype": "torch.bfloat16",
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg_sidecar = ModelConfig.load(sidecar_dir)
    assert cfg_sidecar.weights_format == "exl3"
    assert "tensor_storage" not in cfg_sidecar.quantization


def test_synthetic_exl3_inspection_and_1m_context_on_24gb_sm86_rtx3090(monkeypatch, tmp_path):
    # Synthetic EXL3 checkpoint matching Muse-Glimmer-1.5-30B-exl3-2.60bpw-ptq byte layout:
    # ~10.54 GiB text weights (~8.03 GiB without BF16 embed_tokens) + ~1.35 GiB vision weights.
    (tmp_path / "config.json").write_text(json.dumps(_sample_exl3_config(include_inline_quant=True)), encoding="utf-8")
    text_non_embed_bytes = 8_625_330_564
    vision_bytes = 1_450_427_580
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    _write_fake_safetensors_header(
        shard1,
        {
            "model.language_model.embed_tokens.weight": _EMBEDDING_BF16_BYTES,
            "model.language_model.layers.0.mlp.down_proj.trellis": text_non_embed_bytes - 840_785_920,
        },
    )
    _write_fake_safetensors_header(
        shard2,
        {
            "lm_head.trellis": 840_785_920,
            "model.vision_tower.blocks.0.attn.qkv.trellis": vision_bytes,
        },
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": _EMBEDDING_BF16_BYTES + text_non_embed_bytes + vision_bytes},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": shard1.name,
                    "model.language_model.layers.0.mlp.down_proj.trellis": shard1.name,
                    "lm_head.trellis": shard2.name,
                    "model.vision_tower.blocks.0.attn.qkv.trellis": shard2.name,
                },
            }
        ),
        encoding="utf-8",
    )

    inspected = inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.expansion_bytes == 0
    assert inspected.device_bytes == _EMBEDDING_BF16_BYTES + text_non_embed_bytes
    assert inspected.stored_bytes == _EMBEDDING_BF16_BYTES + text_non_embed_bytes + vision_bytes
    assert inspected.context == 1_048_576

    # Plan on a 24 GiB SM86 RTX 3090 with --kv-cache-dtype fp8.
    ampere_caps = (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))
    rtx3090 = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)

    fp8_params = replace(
        ampere_recipe.parameters,
        kv_cache_dtype=replace(ampere_recipe.parameters.kv_cache_dtype, dtype="fp8"),
    )
    plan_vram_embed = planning.fit(ampere_recipe, inspected, rtx3090, parameters=fp8_params)
    assert plan_vram_embed.fits
    assert plan_vram_embed.weights_bytes == inspected.device_bytes
    assert plan_vram_embed.tokens >= 1_048_576
    assert plan_vram_embed.context == 1_048_576

    # With --host-embed enabled, VRAM weights drop by _EMBEDDING_BF16_BYTES (~8.03 GiB),
    # yielding >2M KV token capacity on a single 24 GiB RTX 3090.
    fp8_host_embed = replace(fp8_params, host_embed=True)
    plan_host_embed = planning.fit(ampere_recipe, inspected, rtx3090, parameters=fp8_host_embed)
    assert plan_host_embed.fits
    assert plan_host_embed.weights_bytes == text_non_embed_bytes
    assert plan_host_embed.tokens > plan_vram_embed.tokens
    assert plan_host_embed.tokens >= 2_000_000
    assert plan_host_embed.context == 1_048_576


@pytest.mark.skipif(
    not _REAL_EXL3_CHECKPOINT.is_dir(),
    reason="local Muse-Glimmer EXL3 checkpoint directory not present",
)
def test_real_exl3_checkpoint_config_inspect_and_1m_sm86_planning(monkeypatch):
    cfg = ModelConfig.load(_REAL_EXL3_CHECKPOINT)
    assert cfg.weights_format == "exl3"
    assert cfg.quantization["quant_method"] == "exl3"
    assert cfg.quantization["codebook"] == "mul1"

    inspected = inspect_replacement(_REAL_EXL3_CHECKPOINT, RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.expansion_bytes == 0
    assert inspected.device_bytes == 11_314_993_540
    assert inspected.stored_bytes == 12_765_421_120
    assert inspected.context == 1_048_576

    ampere_caps = (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))
    rtx3090 = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)

    fp8_host_embed = replace(
        ampere_recipe.parameters,
        kv_cache_dtype=replace(ampere_recipe.parameters.kv_cache_dtype, dtype="fp8"),
        host_embed=True,
    )
    plan = planning.fit(ampere_recipe, inspected, rtx3090, parameters=fp8_host_embed)
    assert plan.fits
    assert plan.weights_bytes == 11_314_993_540 - _EMBEDDING_BF16_BYTES == 8_625_330_564
    assert plan.tokens >= 1_048_576
    assert plan.context == 1_048_576


def test_scratch_allocate_exl3_buffers_disjoint_and_preserved_across_rows():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder import Scratch

    cfg = ModelConfig.from_dict(_sample_exl3_config())
    scratch = Scratch.allocate(cfg, tokens=8, samples=2, device="cpu", fused=False, include_window=False, exl3=True)
    assert scratch.exl3_scratch is not None
    assert scratch.exl3_scratch.x_fp16.numel() >= 8 * cfg.intermediate
    assert scratch.exl3_scratch.xh_fp16.numel() >= 8 * cfg.intermediate
    assert scratch.exl3_scratch.y_fp16.numel() >= 2 * (((cfg.vocabulary + 127) // 128) * 128)

    sliced = scratch.rows(4, 1)
    assert sliced.exl3_scratch is scratch.exl3_scratch


def test_kv_cache_fp8_validation_and_host_embed_cli_flags():
    import argparse

    fp8_params = replace(
        RECIPE.parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="fp8"),
    )
    for cap in ((8, 0), (8, 6), (8, 9)):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=fp8_params,
            defaults=RECIPE.parameters,
            world_size=1,
            gpus=(_gpu(0, capability=cap),),
        )
        fp8_params.validate(ctx)

    for unsupported_cap in ((7, 5), (9, 0), (12, 0)):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=fp8_params,
            defaults=RECIPE.parameters,
            world_size=1,
            gpus=(_gpu(0, capability=unsupported_cap),),
        )
        with pytest.raises(UsageError, match="SM80, SM86, or SM89"):
            fp8_params.validate(ctx)

    # Verify --host-embed / --no-host-embed CLI registration and reproduction_args.
    parser = argparse.ArgumentParser()
    base_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
    )
    RECIPE.parameters.add_arguments(parser, base_ctx)
    parsed_on = parser.parse_args(["--host-embed", "--kv-cache-dtype", "fp8"])
    resolved_on = RECIPE.parameters.resolve(parsed_on, None, RECIPE.checkpoints[0].alias, base_ctx)
    assert resolved_on.host_embed is True
    assert resolved_on.kv_cache_dtype.dtype == "fp8"
    repro = resolved_on.reproduction_args(replace(base_ctx, root=resolved_on))
    assert "--host-embed" in repro
    assert "--kv-cache-dtype" in repro and "fp8" in repro

    parsed_off = parser.parse_args(["--no-host-embed"])
    resolved_off = RECIPE.parameters.resolve(parsed_off, None, RECIPE.checkpoints[0].alias, base_ctx)
    assert resolved_off.host_embed is False


def test_exl3_inspect_replacement_fallbacks_without_shards(tmp_path):
    # Fallback 1: quantization_config.json tensor_storage without safetensors files.
    qc_dir = tmp_path / "qc_only"
    qc_dir.mkdir()
    (qc_dir / "config.json").write_text(json.dumps(_sample_exl3_config(include_inline_quant=False)), encoding="utf-8")
    (qc_dir / "quantization_config.json").write_text(
        json.dumps(
            {
                "quant_method": "exl3",
                "codebook": "mul1",
                "bits": 2.47,
                "head_bits": 5,
                "tensor_storage": {
                    "model.language_model.embed_tokens": {
                        "stored_tensors": {
                            "model.language_model.embed_tokens.weight": {"n_bytes": _EMBEDDING_BF16_BYTES}
                        }
                    },
                    "lm_head": {
                        "stored_tensors": {
                            "lm_head.trellis": {"n_bytes": 840_785_920}
                        }
                    },
                    "model.vision_tower": {
                        "stored_tensors": {
                            "model.vision_tower.weight": {"n_bytes": 500_000_000}
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    inspected_qc = inspect_replacement(qc_dir, RECIPE.checkpoints[0])
    assert inspected_qc is not None
    assert inspected_qc.device_bytes == _EMBEDDING_BF16_BYTES + 840_785_920
    assert inspected_qc.stored_bytes == _EMBEDDING_BF16_BYTES + 840_785_920 + 500_000_000
    assert inspected_qc.expansion_bytes == 0

    # Fallback 2: config.json only (no shards, no quantization_config.json).
    cfg_dir = tmp_path / "cfg_only"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps(_sample_exl3_config(include_inline_quant=True)), encoding="utf-8")
    inspected_cfg = inspect_replacement(cfg_dir, RECIPE.checkpoints[0])
    assert inspected_cfg is not None
    assert inspected_cfg.expansion_bytes == 0
    assert inspected_cfg.device_bytes > 9_000_000_000
    assert inspected_cfg.device_bytes < 13_000_000_000
