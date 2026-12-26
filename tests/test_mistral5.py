# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests for Mistral 5 EXL3 on Ampere (SM80/SM86) and Ada (SM89).

PyTorch, Triton, and CuTe DSL are imported lazily inside test functions so
pytest collection keeps GPU runtimes out of ``sys.modules``.
"""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition import planning
from ignition.declaration import Checkpoint
from ignition.errors import UsageError
from ignition.parameters import EXPLICIT_FLAGS_ATTR, ParameterContext

from hyperflare_ampere_ada_recipes import recipes as recipe_registry
from hyperflare_ampere_ada_recipes.recipes.mistral5.config import (
    Mistral5Config,
    PAGE_TOKENS,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from hyperflare_ampere_ada_recipes.recipes.mistral5.exl3 import (
    estimate_mistral5_exl3_bytes,
    is_exl3_quantization,
)
from hyperflare_ampere_ada_recipes.recipes.mistral5.recipe import (
    RECIPE,
    _LARGE_VRAM_DEFAULT_PREFILL_CHUNK,
    _LOW_VRAM_DEFAULT_PREFILL_CHUNK,
    _LOW_VRAM_HEADROOM_BYTES,
    _NANO_EXL3_PLAIN_RANKS,
    _NANO_EXL3_RANKS,
    _NANO_PLAIN_PAGE_BYTES,
    _NANO_PLAIN_STATE_ROW_BYTES,
    _NANO_SPECULATIVE_PAGE_BYTES,
    _NANO_SPECULATIVE_STATE_ROW_BYTES,
    _inspect_exl3_replacement,
    estimate_nano_exl3_graph_bytes,
)

# 40 fused blocks (32 GDP + 8 Sparse MQA) across 72 sublayers (32 FFN sublayers + 40 mixers).
_NANO_HYBRID_PATTERN = ("ME" * 32) + ("*" * 8)
assert len(_NANO_HYBRID_PATTERN) == 72


def _sample_hf_nano_config(
    *,
    quant_method: str | None = "exl3",
    include_mtp: bool = True,
    hybrid_layer_pattern: str = _NANO_HYBRID_PATTERN,
    num_hidden_layers: int | None = 40,
    hidden_size: int = 3072,
    intermediate_size: int = 12288,
    moe_num_experts: int = 512,
    moe_num_experts_per_tok: int = 10,
    moe_expert_hidden_dim: int = 4096,
    moe_expert_latent_dim: int = 768,
) -> dict:
    text: dict = {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "rms_norm_eps": 1e-5,
        "vocab_size": 262144,
        "tie_word_embeddings": False,
        "max_position_embeddings": 1048576,
        "hybrid_layer_pattern": hybrid_layer_pattern,
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp_n_qk_heads": 24,
        "gdp_n_v_heads": 24,
        "gdp_qk_head_dim": 128,
        "gdp_v_head_dim": 64,
        "gdp_conv_kernel_size": 4,
        "gdp_num_householder": 3,
        "dsa_topk": 2048,
        "dsa_n_heads": 4,
        "dsa_head_dim": 128,
        "dsa_norm_eps": 1e-6,
        "moe_num_experts": moe_num_experts,
        "moe_num_experts_per_tok": moe_num_experts_per_tok,
        "moe_routed_scale": 3.16,
        "moe_expert_hidden_dim": moe_expert_hidden_dim,
        "moe_num_shared_experts": 1,
        "moe_expert_latent_dim": moe_expert_latent_dim,
        "moe_expert_latent_rms_norm": True,
        "moe_shortcut_pos1": True,
        "moe_router_bias_space": "score",
        "wide_residual_num_streams": 3,
        "wide_residual_max_forget": 0.1,
    }
    if num_hidden_layers is not None:
        text["num_hidden_layers"] = num_hidden_layers
    if include_mtp:
        text.update(
            {
                "mtp_num_hidden_layers": 1,
                "mtp_depth": 3,
                "mtp_norm_strategy": "megatron",
                "mtp_is_moe": True,
                "mtp_shortcut_moe": True,
                "mtp_dsa_topk": 2048,
                "mtp_dsa_n_heads": 4,
                "mtp_dsa_head_dim": 128,
                "mtp_dsa_norm_eps": 1e-6,
            }
        )
    raw: dict = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "spatial_merge_size": 2,
        "text_config": text,
        "vision_config": {
            "num_hidden_layers": 30,
            "hidden_size": 2048,
            "intermediate_size": 6144,
        },
    }
    if quant_method is not None:
        raw["quantization_config"] = {
            "quant_method": quant_method,
            "codebook": "mul1",
            "bits": 1.66,
            "mtp_bits": 2,
            "vision_bits": 6,
        }
    return raw


def _write_safetensors_header(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors shard with zeroed payloads for header-scan tests."""
    sizes = {"I16": 2, "I32": 4, "F16": 2, "BF16": 2, "F32": 4}
    header: dict[str, dict] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * sizes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * offset)


def _gpu(
    index: int,
    *,
    capability: tuple[int, int],
    total_gib: int = 24,
    free_gib: float | None = None,
) -> planning.Gpu:
    total = total_gib << 30
    free = int((total_gib - 0.25) * (1 << 30)) if free_gib is None else int(free_gib * (1 << 30))
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]} {total_gib}GiB",
        uuid=f"GPU-{index}",
        total_bytes=total,
        free_bytes=free,
        capability=capability,
    )


# ---------------------------------------------------------------------------
# 1. Offline import & CLI isolation, AST scan, and recipe registry
# ---------------------------------------------------------------------------


def test_offline_import_and_cli_help_isolation():
    worktree_root = Path(__file__).resolve().parents[1]
    script = f"""
import contextlib
import io
from pathlib import Path
import sys

from hyperflare_ampere_ada_recipes import cli, parameters, recipes
import hyperflare_ampere_ada_recipes.recipes.mistral5 as mistral5_pkg
from hyperflare_ampere_ada_recipes.recipes.mistral5 import config, exl3, recipe

expected_root = Path({str(worktree_root)!r}).resolve()
assert Path(recipes.__file__).resolve().is_relative_to(expected_root), (
    f'imported recipes from {{recipes.__file__}}, expected under {{expected_root}}'
)
assert parameters.ParameterGroup is not None
assert mistral5_pkg.RECIPE is recipe.RECIPE
assert config.PAGE_TOKENS == 64
assert exl3.is_exl3_quantization({{'quant_method': 'exl3'}})

with contextlib.redirect_stdout(io.StringIO()):
    for argv in (
        ['--help'],
        ['export', '--help'],
        ['export', 'nemochonk-nano-95b-exl3', '--help'],
        ['export', 'nemochonk-nano-95b-exl3-1.78bpw', '--help'],
    ):
        try:
            cli.main(argv)
        except SystemExit as exc:
            assert exc.code == 0, f'CLI {{argv}} exited with {{exc.code}}'

blocked = {{
    'torch',
    'triton',
    'flashinfer',
    'b12x',
    'humming_kernels',
    'hyperflare_recipes',
}}
leaked = blocked & set(sys.modules)
assert not leaked, f'unexpected runtime imports during offline CLI/declaration load: {{sorted(leaked)}}'
"""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{worktree_root}{os.pathsep}{existing}" if existing else str(worktree_root)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


def test_package_ast_has_no_hyperflare_recipes_imports_or_os_env_reads():
    pkg_root = Path(__file__).resolve().parents[1] / "hyperflare_ampere_ada_recipes"
    py_files = sorted(pkg_root.rglob("*.py"))
    assert py_files

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hyperflare_recipes"), (
                        f"{path}:{node.lineno}: forbidden import {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("hyperflare_recipes"), (
                    f"{path}:{node.lineno}: forbidden import from {module!r}"
                )
                if module == "os":
                    for alias in node.names:
                        assert alias.name not in ("environ", "getenv"), (
                            f"{path}:{node.lineno}: forbidden os.{alias.name} import"
                        )
            elif isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                if isinstance(node.value, ast.Name) and node.value.id == "os":
                    pytest.fail(f"{path}:{node.lineno}: forbidden os.{node.attr} access")


def test_recipe_registry_contains_mistral5_and_aliases():
    registered = recipe_registry.recipes()
    assert any(r.name == "mistral5" for r in registered)
    assert RECIPE in registered

    aliases = recipe_registry.aliases()
    assert "nemochonk-nano-95b-exl3" in aliases
    assert "nemochonk-nano-95b-exl3-1.78bpw" in aliases

    resolved_166 = recipe_registry.resolve("nemochonk-nano-95b-exl3")
    resolved_178 = recipe_registry.resolve("nemochonk-nano-95b-exl3-1.78bpw")
    assert resolved_166.recipe is RECIPE
    assert resolved_178.recipe is RECIPE
    assert resolved_166.checkpoint.mapped_host_bytes > 0
    assert resolved_178.checkpoint.mapped_host_bytes == 0
    assert RECIPE.sampling_defaults.temperature == 1.0
    assert RECIPE.sampling_defaults.top_p == 1.0
    assert RECIPE.sampling_defaults.min_p == 0.005


# ---------------------------------------------------------------------------
# 2. EXL3 bitrate & K=1 MUL1 contracts
# ---------------------------------------------------------------------------


def test_exl3_bitrate_normalization_trellis_decode_and_mul1_sentinel():
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3_DENSE_BITS,
        EXL3_EXPERT_BITS,
        EXL3_MUL1_SENTINEL,
        _exl3_half_bits,
        _normalize_exl3_bits,
        exl3_bits_from_trellis,
        is_exl3_quantization as component_is_exl3,
        validate_mul1_sentinel,
    )

    expected_expert_rates = [
        (1, 2, 16),
        (1.5, 3, 24),
        (2, 4, 32),
        (2.5, 5, 40),
        (3, 6, 48),
        (3.5, 7, 56),
        (4, 8, 64),
        (5, 10, 80),
        (6, 12, 96),
    ]
    for bits, half_bits, tile_i16 in expected_expert_rates:
        norm = _normalize_exl3_bits(bits, allowed=EXL3_EXPERT_BITS)
        assert type(norm) is type(bits) and norm == bits
        assert _exl3_half_bits(bits, allowed=EXL3_EXPERT_BITS) == half_bits
        decoded = exl3_bits_from_trellis((4, 8, tile_i16))
        assert type(decoded) is type(bits) and decoded == bits
        decoded_tensor = exl3_bits_from_trellis(torch.empty((2, 2, tile_i16), dtype=torch.int16))
        assert type(decoded_tensor) is type(bits) and decoded_tensor == bits

    # Integer-valued floats canonicalize to int, and unsupported 7/8 bpw rates fail closed.
    assert type(_normalize_exl3_bits(2.0)) is int and _normalize_exl3_bits(2.0) == 2
    assert EXL3_DENSE_BITS == EXL3_EXPERT_BITS
    for unsupported_dense in (7, 8):
        with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
            _exl3_half_bits(unsupported_dense, allowed=EXL3_DENSE_BITS)
    with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
        exl3_bits_from_trellis((2, 2, 128), allowed=EXL3_DENSE_BITS)

    for bad_rate in (0, -1, 0.5, 1.25, 4.5, 7, 9, True, False, float("nan"), float("inf"), "4", None):
        with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
            _normalize_exl3_bits(bad_rate, allowed=EXL3_EXPERT_BITS)

    for bad_shape in ((4, 16), (4, 8, 16, 1), (4, 8, 0), (4, 8, 12)):
        with pytest.raises(ValueError, match="expected 3D EXL3 trellis shape"):
            exl3_bits_from_trellis(bad_shape)
    with pytest.raises(ValueError, match="unsupported EXL3 MUL1 bitrate"):
        exl3_bits_from_trellis((4, 8, 128), allowed=EXL3_EXPERT_BITS)

    # MUL1 sentinel checks across Python int and scalar tensors.
    validate_mul1_sentinel(EXL3_MUL1_SENTINEL, name="unsigned")
    validate_mul1_sentinel(-2082680531, name="signed_i32")
    validate_mul1_sentinel(torch.tensor(-2082680531, dtype=torch.int32), name="tensor_i32")
    validate_mul1_sentinel(torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64), name="tensor_i64")
    validate_mul1_sentinel(torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.uint32), name="tensor_u32")

    with pytest.raises(ValueError, match="expected EXL3 MUL1 sentinel"):
        validate_mul1_sentinel(0xDEADBEEF, name="bad_value")
    with pytest.raises(ValueError, match="expected scalar .mul1 sentinel"):
        validate_mul1_sentinel(torch.zeros((2,), dtype=torch.int32), name="bad_rank")
    for bad_dtype in (torch.int16, torch.float32, torch.uint8):
        with pytest.raises(TypeError, match="expected int32/uint32 .mul1 sentinel"):
            validate_mul1_sentinel(torch.zeros((), dtype=bad_dtype), name="bad_dtype")
    for bad_val in (True, False, 1.0, "0x83dcd12d"):
        with pytest.raises(TypeError, match="invalid .mul1 sentinel type"):
            validate_mul1_sentinel(bad_val, name="bad_type")  # type: ignore[arg-type]

    assert is_exl3_quantization({"quant_method": "exl3"})
    assert component_is_exl3(MappingProxyType({"quant_method": "EXL3"}))
    assert not is_exl3_quantization({"quant_method": "fp8"})
    assert not is_exl3_quantization(None)


def test_k1_trellis256_lane_geom_and_funnel256_exhaustive_all_256_codes():
    """Verify K=1 ring indexing and 64-bit funnel shifts across all 256 codes and 32 lanes."""
    from cutlass import Int32, Uint32
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        _funnel256,
        _trellis256_lane_geom_bits,
    )

    geom_fn = _trellis256_lane_geom_bits.__wrapped__
    funnel_fn = _funnel256.__wrapped__

    def _expected_k1_windows(ring_u32: list[int]) -> list[int]:
        bits_be = []
        for word in ring_u32:
            for shift in range(31, -1, -1):
                bits_be.append((word >> shift) & 1)
        assert len(bits_be) == 256
        windows: list[int] = []
        for code in range(256):
            # Code c occupies the 16-bit window ending at bit (c + 1) mod 256 in the ring.
            end_bit = code + 1
            win = 0
            for offset in range(-16, 0):
                bit = bits_be[(end_bit + offset) % 256]
                win = (win << 1) | bit
            windows.append(win)
        return windows

    # Test deterministic pseudorandom rings (including MSB-set words >= 0x80000000) and
    # every single-bit impulse across all 256 bit positions in the 8-word ring.
    rings: list[list[int]] = [
        [
            0x81234567,
            0x9ABCDEF0,
            0xF0E1D2C3,
            0xB4A59687,
            0x76543210,
            0xCAFEBABE,
            0xDEADBEEF,
            0x80000001,
        ],
        [0xFFFFFFFF] * 8,
        [0xAAAAAAAA, 0x55555555] * 4,
    ]
    for bit_pos in range(256):
        ring = [0] * 8
        ring[bit_pos // 32] = 1 << (31 - (bit_pos % 32))
        rings.append(ring)

    # Pre-check lane geometry invariants once for all 32 lanes.
    lane_geoms: list[tuple[int, int, int, int]] = []
    for lane in range(32):
        ia, ib, s2, span = (int(v) for v in geom_fn(lane, 0, 8, 1))
        assert 0 <= ia < 8 and 0 <= ib < 8
        assert span in (0, 1)
        assert 0 <= s2 <= 28
        lane_geoms.append((ia, ib, s2, span))

    for ring in rings:
        expected = _expected_k1_windows(ring)
        for lane, (ia, ib, s2, _span) in enumerate(lane_geoms):
            wa = int(funnel_fn(Uint32(ring[ia]), Uint32(ring[ib]), Int32(s2)))
            wb = int(funnel_fn(Uint32(ring[ia]), Uint32(ring[ib]), Int32(s2 + 4)))
            # Match _packed_dequant_mul1_to_half2x4 K=1 bit extraction order.
            decoded = [
                (wb >> 3) & 0xFFFF,
                (wb >> 2) & 0xFFFF,
                (wb >> 1) & 0xFFFF,
                wb & 0xFFFF,
                (wa >> 3) & 0xFFFF,
                (wa >> 2) & 0xFFFF,
                (wa >> 1) & 0xFFFF,
                wa & 0xFFFF,
            ]
            assert decoded == expected[8 * lane : 8 * lane + 8], (
                f"K=1 window mismatch at lane {lane} (ia={ia}, ib={ib}, s2={s2})"
            )


def test_is_small_m_gemv_eligible_contract():
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        is_small_m_gemv_eligible,
    )

    def _make_query(**overrides):
        fields = dict(
            max_rows=1,
            codebook="mul1",
            weight_layout="native",
            pair_kind=None,
            compute_dtype="float16",
            input_dtype="bfloat16",
            output_dtype="bfloat16",
            transform_mode="extension",
            gemm_output_provided=False,
            input_f16_provided=False,
            rotated_f16_provided=False,
            rotated_compute_provided=False,
            gemm_output_f16_provided=False,
            output_f16_provided=False,
            in_features=256,
            out_features=256,
            bits=2,
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    for cc in ((8, 0), (8, 6), (8, 9)):
        dev = SimpleNamespace(compute_capability=cc)
        for bits in (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6):
            for m_rows in (1, 4, 8):
                for dtype in ("bfloat16", "float16"):
                    q = _make_query(
                        max_rows=m_rows, bits=bits, input_dtype=dtype, output_dtype=dtype
                    )
                    assert is_small_m_gemv_eligible(q, dev) is True

    dev86 = SimpleNamespace(compute_capability=(8, 6))
    for bad_m in (0, -1, 9, 16):
        assert is_small_m_gemv_eligible(_make_query(max_rows=bad_m), dev86) is False
    for bad_cc in ((7, 5), (8, 7), (9, 0), (12, 0), None):
        assert is_small_m_gemv_eligible(_make_query(), SimpleNamespace(compute_capability=bad_cc)) is False
    for bad_bits in (True, False, 0, 0.5, 1.25, 7, 8, "2"):
        assert is_small_m_gemv_eligible(_make_query(bits=bad_bits), dev86) is False
    assert is_small_m_gemv_eligible(_make_query(in_features=192), dev86) is False
    assert is_small_m_gemv_eligible(_make_query(out_features=64), dev86) is False
    assert is_small_m_gemv_eligible(_make_query(codebook="mcg"), dev86) is False
    assert is_small_m_gemv_eligible(_make_query(input_dtype="bfloat16", output_dtype="float16"), dev86) is False
    assert is_small_m_gemv_eligible(_make_query(gemm_output_provided=True), dev86) is False


# ---------------------------------------------------------------------------
# 3. Config parsing, EXL3 byte estimation, and replacement inspection
# ---------------------------------------------------------------------------


def test_mistral5_config_from_hf_dict_nano_and_validation():
    for declared_layers in (40, 72):
        raw = _sample_hf_nano_config(num_hidden_layers=declared_layers)
        cfg = Mistral5Config.from_hf_dict(raw)
        assert cfg.is_hf_exl3 is True
        assert cfg.num_blocks == 40
        assert cfg.num_gdp_blocks == 32
        assert cfg.num_sparse_mqa_blocks == 8
        assert cfg.n_layers == 72
        assert cfg.dsa.rope_head_dim == 0
        assert cfg.dsa.match_nope is True
        assert cfg.dsa.fp8_kv_cache is True
        assert cfg.mtp is not None and cfg.mtp.dsa is not None
        assert cfg.mtp.dsa.fp8_kv_cache is False
        assert len(cfg.sublayer_to_block()) == 72
        assert cfg.sublayer_to_block()[-1] == 39

    mixers, ffns = parse_hybrid_layer_pattern("M-M*E")
    assert mixers == ["gdp", "gdp", "sparse_mqa"]
    assert ffns == ["dense_ffn", "none", "moe"]
    assert blocks_of_sublayers("M-M*E") == [0, 0, 1, 2, 2]

    for bad_pattern in ("", "-M", "EM", "M--", "MEE", "MX"):
        with pytest.raises(ValueError):
            parse_hybrid_layer_pattern(bad_pattern)

    for field, value, match in (
        ("num_hidden_layers", 41, "disagrees with num_hidden_layers=41"),
        ("num_hidden_layers", True, "positive integer num_hidden_layers"),
        ("hidden_size", 0, "positive integer hidden_size"),
        ("tie_word_embeddings", True, "tied_embeddings=True is not supported"),
        ("ffn_type", "swiglu", "Unsupported Mistral 5 ffn_type"),
        ("num_key_value_heads", 2, "requires n_kv_heads=1"),
        ("gdp_n_v_heads", 12, "equal QK and V heads"),
        ("gdp_output_gate", "silu", "Unsupported Mistral 5 GDP output_gate"),
        ("gdp_decay_activation", "exp", "Unsupported Mistral 5 GDP decay activation"),
        ("dsa_sharing", "shared", "Unsupported Mistral 5 HF dsa_sharing"),
        ("moe_num_experts_per_tok", 513, "exceeds num_experts"),
        ("moe_renorm_strategy", "SOFTMAX", "Unsupported Mistral 5 MoE renorm_strategy"),
        ("moe_router_bias_space", "invalid", "Unsupported Mistral 5 MoE router_bias_space"),
        ("moe_shortcut_pos1", False, "requires moe_shortcut_pos1=True"),
        ("wide_residual_wide_embedding", True, "wide_embedding=True is not supported"),
        ("mtp_norm_strategy", "custom", "Unsupported Mistral 5 MTP norm_strategy"),
        ("mtp_is_moe", False, "EXL3 MTP requires mtp_is_moe=True"),
    ):
        bad = _sample_hf_nano_config()
        bad["text_config"][field] = value
        with pytest.raises(ValueError, match=match):
            Mistral5Config.from_hf_dict(bad)


def test_estimate_mistral5_exl3_bytes_local_shards_and_metadata_only(tmp_path):
    # (a) Local safetensors shard with 4-bit EXL3 embeddings (all embeddings stay on GPU).
    exl3_dir = tmp_path / "local_exl3_embed"
    exl3_dir.mkdir()
    (exl3_dir / "config.json").write_text(json.dumps(_sample_hf_nano_config()), encoding="utf-8")
    exl3_tensors = {
        "model.language_model.embed_tokens.trellis": ("I16", [16, 65]),
        "model.language_model.embed_tokens.signs": ("F16", [1, 256]),
        "lm_head.trellis": ("I16", [4, 4, 32]),
        "lm_head.mul1": ("I32", []),
        "mtp.fc.trellis": ("I16", [4, 4, 32]),
        "mtp.fc.mul1": ("I32", []),
        "model.vision_tower.patch.weight": ("BF16", [8, 8]),
    }
    _write_safetensors_header(exl3_dir / "shard-0.safetensors", exl3_tensors)
    (exl3_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 999_999},
                "weight_map": {name: "shard-0.safetensors" for name in exl3_tensors},
            }
        ),
        encoding="utf-8",
    )
    est_exl3 = estimate_mistral5_exl3_bytes(exl3_dir)
    expected_backbone = 16 * 65 * 2 + 256 * 2 + 4 * 4 * 32 * 2
    expected_draft = 4 * 4 * 32 * 2
    expected_vision = 8 * 8 * 2
    assert est_exl3.backbone_bytes == expected_backbone
    assert est_exl3.draft_bytes == expected_draft
    assert est_exl3.vision_bytes == expected_vision
    assert est_exl3.mapped_host_bytes == 0
    assert est_exl3.device_bytes == expected_backbone + expected_draft
    # Two scalar int32 .mul1 sentinels (8 bytes total) are excluded from device_bytes, included in total_stored_bytes.
    assert est_exl3.total_stored_bytes == expected_backbone + expected_draft + expected_vision + 8

    # (b) Local safetensors shard with BF16 embed_tokens.weight accounted as mapped_host_bytes.
    bf16_dir = tmp_path / "local_bf16_embed"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(json.dumps(_sample_hf_nano_config()), encoding="utf-8")
    bf16_tensors = {
        "model.language_model.embed_tokens.weight": ("BF16", [64, 128]),
        "lm_head.trellis": ("I16", [4, 4, 32]),
        "lm_head.mul1": ("I32", []),
        "mtp.fc.trellis": ("I16", [4, 4, 32]),
        "mtp.fc.mul1": ("I32", []),
    }
    _write_safetensors_header(bf16_dir / "shard-0.safetensors", bf16_tensors)
    (bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 999_999},
                "weight_map": {name: "shard-0.safetensors" for name in bf16_tensors},
            }
        ),
        encoding="utf-8",
    )
    est_bf16 = estimate_mistral5_exl3_bytes(bf16_dir)
    assert est_bf16.mapped_host_bytes == 64 * 128 * 2
    assert est_bf16.backbone_bytes == 4 * 4 * 32 * 2
    assert est_bf16.draft_bytes == 4 * 4 * 32 * 2
    assert est_bf16.device_bytes == est_bf16.backbone_bytes + est_bf16.draft_bytes
    assert est_bf16.total_stored_bytes == est_bf16.device_bytes + est_bf16.mapped_host_bytes + 8

    # (c) Metadata-only resolution (no local .safetensors shards): both EXL3 and BF16 embed variants.
    raw_nano = _sample_hf_nano_config()
    total_size = 25_475_283_924
    for name, embed_key, expect_host in (
        ("meta_exl3", "model.language_model.embed_tokens.trellis", 0),
        ("meta_bf16", "model.language_model.embed_tokens.weight", 262_144 * 3_072 * 2),
    ):
        meta_dir = tmp_path / name
        meta_dir.mkdir()
        (meta_dir / "config.json").write_text(json.dumps(raw_nano), encoding="utf-8")
        (meta_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": total_size},
                    "weight_map": {
                        embed_key: "model-00001-of-00004.safetensors",
                        "mtp.fc.trellis": "model-00004-of-00004.safetensors",
                        "model.vision_tower.patch.weight": "model-00004-of-00004.safetensors",
                    },
                }
            ),
            encoding="utf-8",
        )
        est = estimate_mistral5_exl3_bytes(meta_dir, raw_config=raw_nano)
        assert est.total_stored_bytes == total_size
        assert est.mapped_host_bytes == expect_host
        assert est.vision_bytes > 0 and est.draft_bytes > 0 and est.backbone_bytes > 0
        assert est.backbone_bytes + est.draft_bytes + est.vision_bytes + est.mapped_host_bytes == total_size
        assert est.device_bytes == est.backbone_bytes + est.draft_bytes


def test_inspect_exl3_replacement_contracts(tmp_path):
    base_ckpt = RECIPE.checkpoints[0]

    # With MTP + BF16 mapped host embeddings.
    spec_dir = tmp_path / "nano_spec_bf16"
    spec_dir.mkdir()
    (spec_dir / "config.json").write_text(json.dumps(_sample_hf_nano_config(include_mtp=True)), encoding="utf-8")
    spec_tensors = {
        "model.language_model.embed_tokens.weight": ("BF16", [128, 3072]),
        "lm_head.trellis": ("I16", [16, 16, 32]),
        "lm_head.mul1": ("I32", []),
        "mtp.fc.trellis": ("I16", [8, 8, 32]),
        "mtp.fc.mul1": ("I32", []),
    }
    _write_safetensors_header(spec_dir / "shard-0.safetensors", spec_tensors)
    (spec_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {k: "shard-0.safetensors" for k in spec_tensors},
            }
        ),
        encoding="utf-8",
    )
    replaced = _inspect_exl3_replacement(spec_dir, base_ckpt)
    assert isinstance(replaced, Checkpoint)
    assert replaced.mapped_host_bytes == 128 * 3072 * 2
    assert replaced.draft_bytes == 8 * 8 * 32 * 2
    assert replaced.device_bytes == (16 * 16 * 32 * 2) + (8 * 8 * 32 * 2)
    assert replaced.ranks == _NANO_EXL3_RANKS
    assert replaced.plain_ranks == _NANO_EXL3_PLAIN_RANKS

    # Without MTP + 4-bit EXL3 embeddings: ranks fall back to plain ranks.
    plain_dir = tmp_path / "nano_plain_exl3"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps(_sample_hf_nano_config(include_mtp=False)), encoding="utf-8")
    plain_tensors = {
        "model.language_model.embed_tokens.trellis": ("I16", [64, 65]),
        "lm_head.trellis": ("I16", [16, 16, 32]),
    }
    _write_safetensors_header(plain_dir / "shard-0.safetensors", plain_tensors)
    (plain_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {k: "shard-0.safetensors" for k in plain_tensors},
            }
        ),
        encoding="utf-8",
    )
    replaced_plain = _inspect_exl3_replacement(plain_dir, base_ckpt)
    assert isinstance(replaced_plain, Checkpoint)
    assert replaced_plain.mapped_host_bytes == 0
    assert replaced_plain.draft_bytes == 0
    assert replaced_plain.device_bytes == (64 * 65 * 2) + (16 * 16 * 32 * 2)
    assert replaced_plain.ranks == _NANO_EXL3_PLAIN_RANKS
    assert replaced_plain.plain_ranks == _NANO_EXL3_PLAIN_RANKS

    # Non-EXL3 or missing config returns None.
    non_exl3 = tmp_path / "non_exl3"
    non_exl3.mkdir()
    (non_exl3 / "config.json").write_text(json.dumps(_sample_hf_nano_config(quant_method=None)), encoding="utf-8")
    assert _inspect_exl3_replacement(non_exl3, base_ckpt) is None
    assert _inspect_exl3_replacement(tmp_path / "missing", base_ckpt) is None

    # Non-Nano geometry fails closed with UsageError.
    wrong_geom = tmp_path / "wrong_geom"
    wrong_geom.mkdir()
    (wrong_geom / "config.json").write_text(
        json.dumps(_sample_hf_nano_config(hybrid_layer_pattern="ME*E", num_hidden_layers=2)),
        encoding="utf-8",
    )
    with pytest.raises(UsageError, match="NemoChonk-Nano-95B geometry"):
        _inspect_exl3_replacement(wrong_geom, base_ckpt)


# ---------------------------------------------------------------------------
# 4. Offline planning & parameter fail-closed guards
# ---------------------------------------------------------------------------


def test_offline_planning_fit_sm80_sm86_sm89_and_low_vram_headroom_cap(monkeypatch):
    sm89_24 = (_gpu(0, capability=(8, 9), total_gib=24),)
    sm89_48 = (_gpu(0, capability=(8, 9), total_gib=48),)
    sm86_24 = (_gpu(0, capability=(8, 6), total_gib=24),)
    sm80_80 = (_gpu(0, capability=(8, 0), total_gib=80),)

    # Ada SM89 plans natively against stock ignition ENGINE_CAPABILITIES.
    for alias in ("nemochonk-nano-95b-exl3", "nemochonk-nano-95b-exl3-1.78bpw"):
        ckpt = recipe_registry.resolve(alias).checkpoint
        plan_24 = planning.fit(RECIPE, ckpt, sm89_24, parameters=RECIPE.parameters)
        assert plan_24.fits
        assert plan_24.headroom_bytes == _LOW_VRAM_HEADROOM_BYTES
        assert plan_24.tokens > 100_000

        plan_48 = planning.fit(RECIPE, ckpt, sm89_48, parameters=RECIPE.parameters)
        assert plan_48.fits
        assert plan_48.headroom_bytes == planning.HEADROOM_BYTES
        assert plan_48.tokens > plan_24.tokens

    # Exercise Ampere SM80/SM86 planning when ENGINE_CAPABILITIES includes SM80 and SM86.
    ampere_caps = tuple(dict.fromkeys((*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))

    for alias in ("nemochonk-nano-95b-exl3", "nemochonk-nano-95b-exl3-1.78bpw"):
        ckpt = recipe_registry.resolve(alias).checkpoint
        plan_3090 = planning.fit(ampere_recipe, ckpt, sm86_24, parameters=ampere_recipe.parameters)
        assert plan_3090.fits
        assert plan_3090.headroom_bytes == _LOW_VRAM_HEADROOM_BYTES
        assert plan_3090.tokens > 100_000

        plan_a100 = planning.fit(ampere_recipe, ckpt, sm80_80, parameters=ampere_recipe.parameters)
        assert plan_a100.fits
        assert plan_a100.headroom_bytes == planning.HEADROOM_BYTES
        assert plan_a100.tokens > plan_3090.tokens


def test_honest_graph_bytes_scaling_and_prefill_chunk_vram_adaptation():
    sm89_24 = (_gpu(0, capability=(8, 9), total_gib=24),)
    sm89_48 = (_gpu(0, capability=(8, 9), total_gib=48),)
    ckpt_166 = recipe_registry.resolve("nemochonk-nano-95b-exl3").checkpoint
    ckpt_178 = recipe_registry.resolve("nemochonk-nano-95b-exl3-1.78bpw").checkpoint

    # Default prefill_chunk fits 24 GiB discrete cards out of the box.
    assert RECIPE.parameters.prefill_chunk == _LOW_VRAM_DEFAULT_PREFILL_CHUNK == 1024

    # graph_bytes scales monotonically with prefill_chunk, max_concurrency, and draft_tokens.
    g_plain_1024 = estimate_nano_exl3_graph_bytes(prefill_chunk=1024, max_concurrency=4, draft_tokens=0)
    g_plain_4096 = estimate_nano_exl3_graph_bytes(prefill_chunk=4096, max_concurrency=4, draft_tokens=0)
    g_spec_c4_d3 = estimate_nano_exl3_graph_bytes(prefill_chunk=1024, max_concurrency=4, draft_tokens=3)
    g_spec_c8_d3 = estimate_nano_exl3_graph_bytes(prefill_chunk=1024, max_concurrency=8, draft_tokens=3)
    g_spec_c8_d7 = estimate_nano_exl3_graph_bytes(prefill_chunk=1024, max_concurrency=8, draft_tokens=7)
    assert g_plain_1024 < g_plain_4096
    assert g_plain_1024 < g_spec_c4_d3 < g_spec_c8_d3 < g_spec_c8_d7

    # Parameter resolution selects 1024 on <= 26 GiB cards and 4096 on larger GPUs unless overridden.
    ctx_24 = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt_166,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm89_24,
    )
    ctx_48 = replace(ctx_24, gpus=sm89_48)
    resolved_24 = RECIPE.parameters.resolve(SimpleNamespace(), None, ckpt_166.alias, ctx_24)
    resolved_48 = RECIPE.parameters.resolve(SimpleNamespace(), None, ckpt_166.alias, ctx_48)
    assert resolved_24.prefill_chunk == _LOW_VRAM_DEFAULT_PREFILL_CHUNK == 1024
    assert resolved_48.prefill_chunk == _LARGE_VRAM_DEFAULT_PREFILL_CHUNK == 4096

    explicit_4096_args = SimpleNamespace(prefill_chunk_size=4096)
    setattr(explicit_4096_args, EXPLICIT_FLAGS_ATTR, {"prefill_chunk_size": "--prefill-chunk-size"})
    resolved_override = RECIPE.parameters.resolve(explicit_4096_args, None, ckpt_166.alias, ctx_24)
    assert resolved_override.prefill_chunk == 4096

    # On 24 GiB cards, prefill_chunk=1024 fits for both checkpoints while prefill_chunk=4096 fails honestly.
    params_4096 = replace(RECIPE.parameters, prefill_chunk=4096)
    for ckpt in (ckpt_166, ckpt_178):
        fit_1024 = planning.fit(RECIPE, ckpt, sm89_24, parameters=RECIPE.parameters)
        assert fit_1024.fits
        assert fit_1024.graph_bytes == estimate_nano_exl3_graph_bytes(
            prefill_chunk=1024, max_concurrency=8, draft_tokens=3
        )
        fail_4096 = planning.fit(RECIPE, ckpt, sm89_24, parameters=params_4096)
        assert not fail_4096.fits
        assert fail_4096.graph_bytes == estimate_nano_exl3_graph_bytes(
            prefill_chunk=4096, max_concurrency=8, draft_tokens=3
        )
        fit_48_4096 = planning.fit(RECIPE, ckpt, sm89_48, parameters=params_4096)
        assert fit_48_4096.fits

    relief = params_4096.capacity_relief_options(
        lambda cand: (p if (p := planning.fit(RECIPE, ckpt_178, sm89_24, parameters=cand)).fits else None),
        replace(ctx_24, root=params_4096),
    )
    assert "--prefill-chunk-size 1024" in relief


def test_bound_dense_linear_rejects_non_contiguous_output_cpu():
    import torch
    from hyperflare_ampere_ada_recipes.recipes.mistral5.mlp import BoundDenseLinear

    x = torch.randn((4, 16), dtype=torch.bfloat16)
    w = torch.randn((8, 16), dtype=torch.bfloat16)
    contig_out = torch.empty((4, 8), dtype=torch.bfloat16)
    op = BoundDenseLinear(x, w, contig_out, name="test_dense")

    # Contiguous output succeeds and matches linear reference.
    got = op(x)
    torch.testing.assert_close(got, x @ w.t(), atol=1e-2, rtol=1e-2)

    # Non-contiguous explicit dst fails closed with ValueError instead of allocating staging.
    wide_buf = torch.empty((4, 16), dtype=torch.bfloat16)
    non_contig_dst = wide_buf[:, :8]
    assert not non_contig_dst.is_contiguous()
    with pytest.raises(ValueError, match="requires a contiguous output tensor"):
        op(x, output=non_contig_dst)

    # Non-contiguous bound output also fails closed in __call__.
    op_non_contig = BoundDenseLinear(x, w, non_contig_dst, name="test_dense_nc")
    with pytest.raises(ValueError, match="requires a contiguous output tensor"):
        op_non_contig(x)


def test_parameters_fail_closed_for_tp_and_missing_mtp():
    sm89 = (_gpu(0, capability=(8, 9), total_gib=24),)
    ckpt_with_mtp = recipe_registry.resolve("nemochonk-nano-95b-exl3").checkpoint
    ckpt_no_mtp = replace(
        ckpt_with_mtp,
        draft_bytes=0,
        ranks=_NANO_EXL3_PLAIN_RANKS,
    )

    # TP > 1 fails closed with UsageError.
    tp2_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt_with_mtp,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=2,
        gpus=(_gpu(0, capability=(8, 9), total_gib=24), _gpu(1, capability=(8, 9), total_gib=24)),
    )
    with pytest.raises(UsageError, match="TP=1 only"):
        RECIPE.parameters.validate(tp2_ctx)

    # Default resolution enables draft_tokens == 3 when MTP weights are present.
    ctx_mtp = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt_with_mtp,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm89,
    )
    resolved_mtp = RECIPE.parameters.resolve(SimpleNamespace(), None, "nemochonk-nano-95b-exl3", ctx_mtp)
    assert resolved_mtp.speculation is not None and resolved_mtp.speculation.draft_tokens == 3

    # Disabling MTP reduces device weight bytes by draft_bytes and selects plain rank costs.
    no_mtp_params = replace(
        RECIPE.parameters,
        speculation=replace(RECIPE.parameters.speculation, draft_tokens=0, mtp_only=False),
    )
    ctx_disabled = replace(ctx_mtp, root=no_mtp_params)
    assert no_mtp_params.adjust_weights_bytes(ckpt_with_mtp.device_bytes, ctx_disabled) == (
        ckpt_with_mtp.device_bytes - ckpt_with_mtp.draft_bytes
    )
    adjusted_costs = no_mtp_params.adjust_rank_costs(ckpt_with_mtp.ranks[1], ctx_disabled)
    assert adjusted_costs.page_bytes == _NANO_PLAIN_PAGE_BYTES
    assert adjusted_costs.state_row_bytes == _NANO_PLAIN_STATE_ROW_BYTES

    # Without MTP weights: default resolution drops draft_tokens to 0.
    ctx_no_mtp = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt_no_mtp,
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=sm89,
    )
    resolved_plain = RECIPE.parameters.resolve(SimpleNamespace(), None, "no-mtp", ctx_no_mtp)
    assert resolved_plain.speculation is not None and resolved_plain.speculation.draft_tokens == 0

    # Without MTP weights: explicit --mtp-draft-tokens > 0 fails closed with UsageError.
    explicit_args = SimpleNamespace(mtp_draft_tokens=3)
    setattr(explicit_args, EXPLICIT_FLAGS_ATTR, {"mtp_draft_tokens": "--mtp-draft-tokens"})
    with pytest.raises(UsageError, match="no MTP drafter weights"):
        RECIPE.parameters.resolve(explicit_args, None, "no-mtp", ctx_no_mtp)

    with pytest.raises(UsageError, match="no MTP drafter weights"):
        RECIPE.parameters.validate(ctx_no_mtp)


# ---------------------------------------------------------------------------
# 5. State pool byte parity & Helios v3 contract
# ---------------------------------------------------------------------------


def test_state_pool_byte_parity_matches_recipe_rank_costs():
    from hyperflare_ampere_ada_recipes.recipes.mistral5.pool import (
        continuation_layout,
        page_bytes,
    )

    cfg = Mistral5Config.from_hf_dict(_sample_hf_nano_config(include_mtp=True))
    assert page_bytes(cfg, include_mtp=False) == 337_920 == _NANO_PLAIN_PAGE_BYTES
    assert page_bytes(cfg, include_mtp=False) == RECIPE.plain_ranks[1].page_bytes
    assert page_bytes(cfg, include_mtp=True) == 411_904 == _NANO_SPECULATIVE_PAGE_BYTES
    assert page_bytes(cfg, include_mtp=True) == RECIPE.ranks[1].page_bytes

    plain_layout = continuation_layout(cfg, speculative_tokens=0, include_mtp=False)
    assert plain_layout.row_bytes == 28_754_176 == _NANO_PLAIN_STATE_ROW_BYTES
    assert plain_layout.row_bytes == RECIPE.plain_ranks[1].state_row_bytes

    spec_layout = continuation_layout(
        cfg,
        speculative_tokens=7,
        include_mtp=True,
        mtp_trailing_pages=True,
    )
    assert spec_layout.row_bytes == 36_471_552 == _NANO_SPECULATIVE_STATE_ROW_BYTES
    assert spec_layout.row_bytes == RECIPE.ranks[1].state_row_bytes


def test_helios_v3_model_contract_plain_and_speculative():
    import torch
    from ignition.preparation.contract import CodecEncoding
    from ignition.preparation.execution import GraphSignature
    from hyperflare_ampere_ada_recipes.recipes.mistral5 import contract
    from hyperflare_ampere_ada_recipes.recipes.mistral5.frontend import VOCABULARY
    from hyperflare_ampere_ada_recipes.recipes.mistral5.pool import Mistral5StatePool

    assert contract.checkpoint_encoding("block1.index_k", torch.uint8, (8448,)) == CodecEncoding.INDEX_132
    assert contract.checkpoint_encoding("mtp.index_k", torch.uint8, (2, 8448)) == CodecEncoding.INDEX_132
    assert contract.checkpoint_encoding("mtp.key", torch.uint8, (32768,)) == CodecEncoding.BFLOAT16
    assert contract.checkpoint_encoding("mtp.value", torch.uint8, (2, 32768)) == CodecEncoding.BFLOAT16

    small_cfg = Mistral5Config.from_hf_dict(
        _sample_hf_nano_config(
            hybrid_layer_pattern="ME*E",
            num_hidden_layers=2,
            hidden_size=256,
            intermediate_size=512,
            moe_num_experts=4,
            moe_num_experts_per_tok=2,
            moe_expert_hidden_dim=256,
            moe_expert_latent_dim=128,
        )
    )
    sigs = {
        "decode1": GraphSignature(kind="decode", batch_capacity=1, token_capacity=1, inputs=("row_slot_ids",)),
        "prefill64": GraphSignature(kind="prefill", batch_capacity=1, token_capacity=64, inputs=("row_slot_ids",)),
    }

    for include_mtp in (False, True):
        pool = Mistral5StatePool.for_model(
            small_cfg,
            slots=2,
            pages=2,
            device="cpu",
            speculative_tokens=7 if include_mtp else 0,
            include_mtp=include_mtp,
            mtp_trailing_pages=include_mtp,
        )
        buffers = {
            "state_pool": pool.backing,
            "request_pending_token": torch.zeros((4,), dtype=torch.int64),
            "page_tables": torch.zeros((4, 4), dtype=torch.int32),
            **{f"cache.{name}": tensor for name, tensor in pool.pages.items()},
        }
        if include_mtp:
            buffers["draft_page_tables"] = torch.zeros((4, 4), dtype=torch.int32)

        mc = contract.prepare(
            sigs,
            buffers,
            pool,
            draft_lag=1 if include_mtp else None,
        )
        assert mc["version"] == 3
        assert mc["vocabulary"] == VOCABULARY == 262_144
        assert mc["cache"]["page_tokens"] == PAGE_TOKENS == 64
        assert mc["vision"]["feature_slots"] == 0
        assert mc["vision"]["max_images"] == 0

        pt_names = [entry["buffer"] for entry in mc["cache"]["page_tables"]]
        if include_mtp:
            assert pt_names == ["page_tables", "draft_page_tables"]
        else:
            assert pt_names == ["page_tables"]

        fields_by_buf = {f["buffer"]: f for f in mc["cache"]["codec_layout"]["fields"] if f["buffer"] != "state_pool"}
        assert fields_by_buf["cache.block1.index_k"]["encoding"] == int(CodecEncoding.INDEX_132)
        if include_mtp:
            assert fields_by_buf["cache.mtp.index_k"]["encoding"] == int(CodecEncoding.INDEX_132)
            assert fields_by_buf["cache.mtp.key"]["encoding"] == int(CodecEncoding.BFLOAT16)
            assert fields_by_buf["cache.mtp.value"]["encoding"] == int(CodecEncoding.BFLOAT16)


# ---------------------------------------------------------------------------
# 6. SM8x component CPU contracts & Mistral5WeightLoader tests
# ---------------------------------------------------------------------------


def test_gdp_prefill_sm8x_l2_window_budget_and_sm86_v_split():
    from hyperflare_ampere_ada_recipes.components.gdp_prefill_sm8x import (
        GdpPrefillQuery,
        _default_config_sm8x,
        l2_window_bytes_budget,
    )

    sm86_6m = SimpleNamespace(compute_capability=(8, 6), sm_count=82, l2_cache_size=6 << 20)
    sm86_4m = SimpleNamespace(compute_capability=(8, 6), sm_count=46, l2_cache_size=4 << 20)
    sm80_40m = SimpleNamespace(compute_capability=(8, 0), sm_count=108, l2_cache_size=40 << 20)

    assert l2_window_bytes_budget(sm86_6m) == 4 << 20
    assert l2_window_bytes_budget(sm86_4m) == 3 << 20
    assert l2_window_bytes_budget(sm80_40m) == (40 << 20) * 2 // 3

    def _make_query(max_seqs: int) -> GdpPrefillQuery:
        return GdpPrefillQuery(
            max_tokens=4096,
            max_seqs=max_seqs,
            heads=24,
            num_householder=3,
            qk_l2norm=True,
            fused_gate=True,
            checkpoint_export=False,
            null_state_index=0,
            a_dtype="bfloat16",
            b_dtype="bfloat16",
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            state_indices_dtype="int64",
        )

    # heads=24, max_seqs=1, sm_count=82 -> 24 * 1 * 4 = 96 <= 2 * 82 -> v_split=16.
    cfg_seq1 = _default_config_sm8x(_make_query(max_seqs=1), sm86_6m)
    assert cfg_seq1.v_split == 16

    # heads=24, max_seqs=2, sm_count=82 -> 24 * 2 * 4 = 192 > 2 * 82 -> v_split=32.
    cfg_seq2 = _default_config_sm8x(_make_query(max_seqs=2), sm86_6m)
    assert cfg_seq2.v_split == 32


def test_fp8_sw_uses_software_fp8_capabilities():
    import torch
    from hyperflare_ampere_ada_recipes.components.fp8_sw import uses_software_fp8

    assert uses_software_fp8((8, 0)) is True
    assert uses_software_fp8((8, 6)) is True
    assert uses_software_fp8((8, 9)) is False
    assert uses_software_fp8(SimpleNamespace(compute_capability=(8, 6))) is True
    assert uses_software_fp8(SimpleNamespace(compute_capability=(8, 9))) is False

    for unsupported in ((7, 5), (9, 0), (12, 0)):
        with pytest.raises(ValueError, match="SM80, SM86, SM89"):
            uses_software_fp8(unsupported)
    with pytest.raises(ValueError, match="CUDA device"):
        uses_software_fp8(torch.device("cpu"))


def test_mistral5_weight_loader_bf16_host_mixed_rate_and_exl3_uniform_cpu(tmp_path):
    from safetensors.torch import save_file
    import torch
    from ignition.preparation.checkpoint import CheckpointError
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3_MUL1_SENTINEL,
        EXL3EmbeddingWeight,
        EXL3MixedRateRoutedExpertsWeight,
        EXL3RoutedExpertsWeight,
    )
    from hyperflare_ampere_ada_recipes.recipes.mistral5.weights import (
        Mistral5WeightLoader,
        inspect_mistral5_checkpoint,
        validate_checkpoint_inventory,
    )

    latent, inter, hidden, vocab = 128, 256, 256, 32
    mul1_good = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64).to(torch.int32)
    mul1_bad = torch.tensor(0x12345678, dtype=torch.int32)

    def _tile_i16(bits: int | float) -> int:
        return int(round(16 * bits))

    def _write_snapshot(
        snap_dir: Path,
        *,
        bf16_embed: bool,
        expert_rates: list[tuple[int | float, int | float]],
        bad_mul1_expert: int | None = None,
        drop_mul1_expert: int | None = None,
    ) -> Path:
        snap_dir.mkdir(parents=True, exist_ok=True)
        raw = _sample_hf_nano_config(
            include_mtp=False,
            hybrid_layer_pattern="ME",
            num_hidden_layers=1,
            hidden_size=hidden,
            intermediate_size=inter,
            moe_num_experts=len(expert_rates),
            moe_num_experts_per_tok=1,
            moe_expert_hidden_dim=inter,
            moe_expert_latent_dim=latent,
        )
        raw["text_config"]["vocab_size"] = vocab
        (snap_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")

        tensors: dict[str, torch.Tensor] = {
            "model.language_model.wide_residual_readout.read_logit": torch.zeros((3,), dtype=torch.float32),
            "model.language_model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
            "lm_head.trellis": torch.zeros((hidden // 16, vocab // 16, 32), dtype=torch.int16),
            "lm_head.suh": torch.ones((hidden,), dtype=torch.float16),
            "lm_head.svh": torch.ones((vocab,), dtype=torch.float16),
            "lm_head.mul1": mul1_good.clone(),
        }
        if bf16_embed:
            tensors["model.language_model.embed_tokens.weight"] = (
                torch.arange(vocab * hidden, dtype=torch.float32).view(vocab, hidden).to(torch.bfloat16)
            )
        else:
            tensors["model.language_model.embed_tokens.trellis"] = torch.zeros((vocab, 65), dtype=torch.int16)
            tensors["model.language_model.embed_tokens.signs"] = torch.ones((1, hidden), dtype=torch.float16)

        for e_idx, (w1_b, w2_b) in enumerate(expert_rates):
            ep = f"model.language_model.layers.0.ffn.experts.{e_idx}"
            tensors[f"{ep}.w1.trellis"] = torch.full(
                (latent // 16, inter // 16, _tile_i16(w1_b)), e_idx + 1, dtype=torch.int16
            )
            tensors[f"{ep}.w1.suh"] = torch.full((latent,), float(e_idx + 1), dtype=torch.float16)
            tensors[f"{ep}.w1.svh"] = torch.full((inter,), float(e_idx + 10), dtype=torch.float16)
            tensors[f"{ep}.w2.trellis"] = torch.full(
                (inter // 16, latent // 16, _tile_i16(w2_b)), e_idx + 101, dtype=torch.int16
            )
            tensors[f"{ep}.w2.suh"] = torch.full((inter,), float(e_idx + 20), dtype=torch.float16)
            tensors[f"{ep}.w2.svh"] = torch.full((latent,), float(e_idx + 30), dtype=torch.float16)
            if drop_mul1_expert != e_idx:
                tensors[f"{ep}.w1.mul1"] = (mul1_bad if bad_mul1_expert == e_idx else mul1_good).clone()
                tensors[f"{ep}.w2.mul1"] = mul1_good.clone()

        shard_name = "model-00001-of-00001.safetensors"
        save_file(tensors, str(snap_dir / shard_name))
        total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        (snap_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": total_bytes},
                    "weight_map": {k: shard_name for k in tensors},
                }
            ),
            encoding="utf-8",
        )
        return snap_dir

    @dataclass
    class _FakeHostRegion:
        host_view: torch.Tensor
        device_view: torch.Tensor
        nbytes: int

    # (a) BF16 embed_tokens via host_allocator + mixed-rate MCKP experts across all 4 rate pairs.
    mixed_rates = [(2, 2), (1, 1.5), (1.5, 2), (1.5, 1.5), (1, 1.5)]
    snap_mixed = _write_snapshot(tmp_path / "snap_mixed", bf16_embed=True, expert_rates=mixed_rates)
    manifest_mixed = inspect_mistral5_checkpoint(snap_mixed)
    inv = validate_checkpoint_inventory(manifest_mixed, include_mtp=False)
    assert inv["backbone"] > 0 and inv["mtp"] == 0

    host_alloc_calls: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    def _fake_host_allocator(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> _FakeHostRegion:
        host_alloc_calls.append((name, shape, dtype))
        buf = torch.empty(shape, dtype=dtype, device="cpu")
        return _FakeHostRegion(host_view=buf, device_view=buf, nbytes=buf.numel() * buf.element_size())

    with Mistral5WeightLoader(
        manifest_mixed, "cpu", include_mtp=False, host_allocator=_fake_host_allocator
    ) as loader:
        embed = loader.load_embeddings(temporary=False)
        assert isinstance(embed, torch.Tensor)
        assert tuple(embed.shape) == (vocab, hidden) and embed.dtype == torch.bfloat16
        assert len(host_alloc_calls) == 1
        assert host_alloc_calls[0][0] == "model.language_model.embed_tokens.weight"
        assert loader.mapped_host_bytes == vocab * hidden * 2

        with pytest.raises(ValueError, match="at least one expert id"):
            loader.load_exl3_routed_experts("model.language_model.layers.0.ffn", expert_ids=(), temporary=True)

        routed = loader.load_exl3_routed_experts("model.language_model.layers.0.ffn", temporary=True)
        assert isinstance(routed, EXL3MixedRateRoutedExpertsWeight)
        assert routed.num_experts == 5
        assert [(b.w1_bits, b.w2_bits) for b in routed.buckets] == [
            (1, 1.5),
            (1.5, 1.5),
            (1.5, 2),
            (2, 2),
        ]
        assert [b.num_experts for b in routed.buckets] == [2, 1, 1, 1]
        assert routed.expert_to_bucket.tolist() == [3, 0, 2, 1, 0]
        assert routed.expert_to_slot.tolist() == [0, 0, 0, 0, 1]
        assert routed.expert_to_packed is not None and routed.packed_w1_suh is not None
        for e_idx in range(5):
            b_idx = int(routed.expert_to_bucket[e_idx].item())
            slot = int(routed.expert_to_slot[e_idx].item())
            packed_idx = int(routed.expert_to_packed[e_idx].item())
            assert int(routed.buckets[b_idx].w1_trellis[slot, 0, 0, 0].item()) == e_idx + 1
            assert float(routed.buckets[b_idx].w1_suh[slot, 0].item()) == float(e_idx + 1)
            assert float(routed.packed_w1_suh[packed_idx, 0].item()) == float(e_idx + 1)

    # (b) 4-bit EXL3 embed_tokens + uniform experts.
    snap_uniform = _write_snapshot(tmp_path / "snap_uniform", bf16_embed=False, expert_rates=[(2, 2), (2, 2)])
    manifest_uniform = inspect_mistral5_checkpoint(snap_uniform)
    with Mistral5WeightLoader(manifest_uniform, "cpu", include_mtp=False) as loader:
        embed_exl3 = loader.load_embeddings(temporary=True)
        assert isinstance(embed_exl3, EXL3EmbeddingWeight)
        assert embed_exl3.vocab_size == vocab and embed_exl3.hidden_size == hidden
        assert loader.mapped_host_bytes == 0

        routed_u = loader.load_exl3_routed_experts("model.language_model.layers.0.ffn", temporary=True)
        assert isinstance(routed_u, EXL3RoutedExpertsWeight)
        assert routed_u.num_experts == 2 and routed_u.w1_bits == 2 and routed_u.w2_bits == 2

    # (c) Fail-closed checks for mismatched or missing .mul1 sentinel.
    snap_bad_mul1 = _write_snapshot(
        tmp_path / "snap_bad_mul1", bf16_embed=False, expert_rates=[(1, 1.5), (2, 2)], bad_mul1_expert=1
    )
    with Mistral5WeightLoader(inspect_mistral5_checkpoint(snap_bad_mul1), "cpu", include_mtp=False) as loader:
        with pytest.raises(ValueError, match="expected EXL3 MUL1 sentinel"):
            loader.load_exl3_routed_experts("model.language_model.layers.0.ffn", temporary=True)

    snap_missing_mul1 = _write_snapshot(
        tmp_path / "snap_missing_mul1", bf16_embed=False, expert_rates=[(2, 2), (2, 2)], drop_mul1_expert=0
    )
    with Mistral5WeightLoader(inspect_mistral5_checkpoint(snap_missing_mul1), "cpu", include_mtp=False) as loader:
        with pytest.raises(CheckpointError, match="missing tensor"):
            loader.load_exl3_routed_experts("model.language_model.layers.0.ffn", temporary=True)


def test_exl3_session_stream_lock_isolation_and_release():
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        _session_state,
        release_exl3_session_state,
    )

    class _FakeSession:
        pass

    s1 = _FakeSession()
    s2 = _FakeSession()
    ws_main = object()
    ws_moe = object()
    dev = torch.device("cpu")

    locks_main = _session_state(s1).stream_locks(dev, ws_main)
    locks_moe = _session_state(s1).stream_locks(dev, ws_moe)
    locks_none = _session_state(s1).stream_locks(dev, None)
    assert locks_main is _session_state(s1).stream_locks(dev, ws_main)
    assert locks_main is not locks_moe
    assert locks_main is not locks_none
    assert locks_moe is not locks_none
    assert locks_main.data_ptr() != locks_moe.data_ptr()

    locks_s2 = _session_state(s2).stream_locks(dev, ws_main)
    assert locks_s2 is not locks_main

    release_exl3_session_state(s1)
    assert _session_state(s1).stream_locks(dev, ws_main) is not locks_main
    release_exl3_session_state(s1)
    release_exl3_session_state(s2)
    release_exl3_session_state(None)


def test_exl3_disposable_tensors_contract_cpu():
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        _session_state,
        exl3_disposable_tensors,
        release_exl3_session_state,
    )

    class _FakeSession:
        pass

    assert exl3_disposable_tensors(None) == []
    empty_session = _FakeSession()
    assert exl3_disposable_tensors(empty_session) == []

    session = _FakeSession()
    try:
        state = _session_state(session)
        locks = state.stream_locks(torch.device("cpu"), object())

        c_tmp = torch.empty((16,), dtype=torch.float32)
        rotated_f16 = torch.empty((16,), dtype=torch.float16)
        gemm_out = torch.empty((16,), dtype=torch.float16)
        staging = torch.empty((16,), dtype=torch.bfloat16)
        trellis_pool = SimpleNamespace(
            locks=locks,
            c_tmp=c_tmp,
            input_f16=None,
            rotated_f16=rotated_f16,
            gemm_output=gemm_out,
            output_f16=None,
            small_m_partials=c_tmp,
            small_m_counters=torch.zeros((8,), dtype=torch.uint32),
            staging_by_dtype={torch.bfloat16: staging},
        )
        state._trellis_pools[(0, 1)] = trellis_pool

        pre_in = torch.empty((16,), dtype=torch.float16)
        w1_out = torch.empty((16,), dtype=torch.float16)
        w2_in = torch.empty((16,), dtype=torch.float16)
        ones_w = torch.ones((16,), dtype=torch.float32)
        bucket_accum_f32 = torch.empty((16,), dtype=torch.float32)
        moe_pool = SimpleNamespace(
            locks=locks,
            c_tmp=c_tmp,
            small_m_counters=None,
            pre_in=pre_in,
            w1_out=w1_out,
            w2_in=w2_in,
            w2_out=pre_in,
            ones_w=ones_w,
            packed_route_indices=torch.empty((8,), dtype=torch.int32),
            block_expert_ids=torch.empty((4,), dtype=torch.int32),
            packed_route_count=torch.zeros((1,), dtype=torch.int32),
            expert_offsets=torch.empty((5,), dtype=torch.int32),
            expert_counts=torch.empty((4,), dtype=torch.int32),
            bucket_ids=torch.empty((8,), dtype=torch.int32),
            bucket_weights=torch.empty((8,), dtype=torch.float32),
            packed_ids=torch.empty((8,), dtype=torch.int32),
            bucket_route_indices={0: torch.empty((8,), dtype=torch.int32)},
            bucket_expert_ids={0: torch.empty((4,), dtype=torch.int32)},
            bucket_route_count={0: torch.zeros((1,), dtype=torch.int32)},
            bucket_out_by_dtype={torch.bfloat16: torch.empty((16,), dtype=torch.bfloat16)},
            bucket_accum_f32=bucket_accum_f32,
        )
        state._moe_pools[(0, 1)] = moe_pool

        disposable = exl3_disposable_tensors(session)
        disposable_ids = {id(t) for t in disposable}
        assert len(disposable) == len(disposable_ids)
        for expected in (
            locks,
            c_tmp,
            rotated_f16,
            gemm_out,
            staging,
            pre_in,
            w1_out,
            w2_in,
            bucket_accum_f32,
            moe_pool.bucket_route_indices[0],
            moe_pool.bucket_out_by_dtype[torch.bfloat16],
        ):
            assert id(expected) in disposable_ids
        # Constant pre-initialized ones_w must never be zeroed on export.
        assert id(ones_w) not in disposable_ids
    finally:
        release_exl3_session_state(session)


# ---------------------------------------------------------------------------
# 7. Tekken v15 tokenizer & Jinja chat template
# ---------------------------------------------------------------------------


def _build_synthetic_tekken_payload(
    *,
    vocab_size: int = 262_144,
    num_special: int = 1000,
    control_overrides: dict[str, int] | None = None,
) -> dict:
    from hyperflare_ampere_ada_recipes.recipes.mistral5.frontend import CONTROL_TOKEN_IDS

    ctrl = dict(CONTROL_TOKEN_IDS)
    if control_overrides:
        ctrl.update(control_overrides)
    by_rank: dict[int, str] = {0: "<unk>", 11: "<pad>"}
    for tok_str, rank in ctrl.items():
        by_rank[rank] = tok_str

    special_tokens = []
    for rank in range(num_special):
        tok_str = by_rank.get(rank, f"<SPECIAL_{rank}>")
        is_ctrl = tok_str not in ("[THINK]", "[/THINK]")
        special_tokens.append({"rank": rank, "token_str": tok_str, "is_control": is_ctrl})

    bpe = [
        {"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")}
        for b in range(256)
    ]
    bpe.append({"rank": 256, "token_bytes": base64.b64encode(b"hi").decode("ascii")})
    for rank in range(257, vocab_size - num_special):
        raw = bytes([0, (rank >> 16) & 0xFF, (rank >> 8) & 0xFF, rank & 0xFF])
        bpe.append({"rank": rank, "token_bytes": base64.b64encode(raw).decode("ascii")})
    return {
        "config": {
            "pattern": r"[^\s]+|\s+",
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "special_tokens": special_tokens,
        "vocab": bpe,
    }


def test_tekken_v15_conversion_and_control_token_verification(tmp_path):
    from hyperflare_ampere_ada_recipes.recipes.mistral5 import frontend, tokenizer

    valid_dir = tmp_path / "tekken_valid"
    valid_dir.mkdir()
    (valid_dir / "tekken.json").write_text(
        json.dumps(_build_synthetic_tekken_payload(vocab_size=frontend.VOCABULARY)),
        encoding="utf-8",
    )

    tok, tok_cfg = tokenizer.convert_with_config(valid_dir)
    assert tok.get_vocab_size(with_added_tokens=True) == frontend.VOCABULARY == 262_144
    frontend.verify_tokenizer(tok)
    assert tok_cfg["bos_token"] == "<s>"
    assert tok_cfg["eos_token"] == "</s>"
    assert tok_cfg["added_tokens_decoder"]["34"]["special"] is False
    assert tok_cfg["added_tokens_decoder"]["35"]["special"] is False

    # Reasoning markers survive skip_special_tokens=True while control tokens are stripped.
    encoded = tok.encode("<s>[THINK]hi[/THINK]</s>", add_special_tokens=False)
    assert encoded.ids == [1, 34, 1000 + 256, 35, 2]
    assert tok.decode(encoded.ids, skip_special_tokens=True) == "[THINK]hi[/THINK]"

    settings = frontend.prepare(valid_dir, converted=(tok, tok_cfg))
    assert settings["eos_token_ids"] == [2]
    assets = frontend.runtime_assets(valid_dir, tokenizer=tok)
    assert "tokenizer" in assets and "chat_template" in assets
    assert not assets["chat_template"]["text"].lstrip().startswith("{#")

    # Mismatched control token ID fails closed in verify_tokenizer.
    bad_ctrl_dir = tmp_path / "tekken_bad_ctrl"
    bad_ctrl_dir.mkdir()
    (bad_ctrl_dir / "tekken.json").write_text(
        json.dumps(
            _build_synthetic_tekken_payload(
                vocab_size=frontend.VOCABULARY,
                control_overrides={"[THINK]": 99, "[/THINK]": 35},
            )
        ),
        encoding="utf-8",
    )
    bad_tok = tokenizer.convert(bad_ctrl_dir)
    with pytest.raises(ValueError, match="control token '\\[THINK\\]' must map to ID 34"):
        frontend.verify_tokenizer(bad_tok)

    # Wrong vocabulary size fails closed in verify_tokenizer.
    small_dir = tmp_path / "tekken_small"
    small_dir.mkdir()
    (small_dir / "tekken.json").write_text(
        json.dumps(_build_synthetic_tekken_payload(vocab_size=2048, num_special=128)),
        encoding="utf-8",
    )
    small_tok = tokenizer.convert(small_dir)
    with pytest.raises(ValueError, match="vocabulary size must be 262144"):
        frontend.verify_tokenizer(small_tok)


def test_chat_template_jinja_thinking_reasoning_effort_and_tools():
    import jinja2
    from transformers.utils.chat_template_utils import _compile_jinja_template
    from hyperflare_ampere_ada_recipes.recipes.mistral5.frontend import chat_template_text

    source = chat_template_text()
    assert "{#" not in source

    def _render(**kwargs) -> list[dict]:
        tpl = _compile_jinja_template(source.replace("{%- mark ns.segments | length -%}", ""))
        tpl.environment.filters.setdefault("fromjson", json.loads)
        return json.loads(tpl.render(**kwargs))

    def _settings(segments: list[dict]) -> dict:
        for idx, seg in enumerate(segments):
            if seg.get("allow_special") and seg.get("text") == "[MODEL_SETTINGS]":
                return json.loads(segments[idx + 1]["text"])
        raise AssertionError("[MODEL_SETTINGS] segment not found")

    user_msg = [{"role": "user", "content": "Reply with PONG."}]

    # enable_thinking=False maps effort to low and prefills an empty [THINK][/THINK] pair.
    seg_off = _render(messages=user_msg, enable_thinking=False, add_generation_prompt=True)
    assert _settings(seg_off)["reasoning_effort"] == "low"
    assert seg_off[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]

    # reasoning_effort="none" matches enable_thinking=False.
    seg_none = _render(messages=user_msg, reasoning_effort="none", add_generation_prompt=True)
    assert _settings(seg_none)["reasoning_effort"] == "low"
    assert seg_none[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]

    # reasoning_effort="high" (and default) keeps thinking open without empty think prefill.
    seg_high = _render(messages=user_msg, reasoning_effort="high", add_generation_prompt=True)
    assert _settings(seg_high)["reasoning_effort"] == "high"
    assert seg_high[-1] == {"text": "[/INST]", "allow_special": True}

    seg_default = _render(messages=user_msg, add_generation_prompt=True)
    assert _settings(seg_default)["reasoning_effort"] == "high"

    for requested, expected in (("minimal", "low"), ("medium", "high"), ("xhigh", "max")):
        seg = _render(messages=user_msg, reasoning_effort=requested, add_generation_prompt=True)
        assert _settings(seg)["reasoning_effort"] == expected

    with pytest.raises(jinja2.TemplateError, match="reasoning_effort must be one of"):
        _render(messages=user_msg, reasoning_effort="ultra", add_generation_prompt=True)

    # Tool declarations, assistant tool calls, and reordered tool results.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather by city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    tool_convo = [
        {"role": "user", "content": "Check Paris and Tokyo."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
                {"id": "call_2", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}},
            ],
        },
        # Supply tool results out of order to verify call_id reordering.
        {"role": "tool", "tool_call_id": "call_2", "content": "Tokyo 24C"},
        {"role": "tool", "tool_call_id": "call_1", "content": "Paris 18C"},
    ]
    seg_tools = _render(
        messages=tool_convo,
        tools=tools,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    special_texts = [s["text"] for s in seg_tools if s.get("allow_special")]
    assert "[AVAILABLE_TOOLS]" in special_texts and "[/AVAILABLE_TOOLS]" in special_texts
    assert special_texts.count("[TOOL_CALLS]") == 2
    assert special_texts.count("[ARGS]") == 2
    assert special_texts.count("[TOOL_RESULTS]") == 2

    # Tool results appear in assistant call order (Paris before Tokyo) followed by empty think prefill.
    plain_texts = [s["text"] for s in seg_tools if not s.get("allow_special")]
    assert plain_texts.index("Paris 18C") < plain_texts.index("Tokyo 24C")
    assert seg_tools[-2:] == [
        {"text": "[THINK]", "allow_special": True},
        {"text": "[/THINK]", "allow_special": True},
    ]
