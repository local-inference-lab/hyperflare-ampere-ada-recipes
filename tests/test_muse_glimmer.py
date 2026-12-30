# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract and numerical parity tests for Muse Glimmer 1.5 30B on Ampere/Ada."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_ampere_ada_recipes import recipes as recipe_registry
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DEFAULT_DRAFT_BYTES
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    _INT4_EMBEDDING_EXPANSION,
    _INT4_TEXT_BYTES,
    _NVFP4_EMBEDDING_EXPANSION,
    _NVFP4_TEXT_BYTES,
    _glimmer_fp8_rank_costs,
    inspect_replacement,
)


def _sample_config(*, weights_format: str = "int4") -> dict:
    text = {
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
    }
    raw: dict = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": text,
    }
    if weights_format == "int4":
        raw["quantization_config"] = {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
        }
    else:
        layers: dict[str, dict] = {
            "model.language_model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        }
        for layer in range(52):
            base = f"model.language_model.layers.{layer}"
            for name in ("q", "k", "v", "gate", "o"):
                layers[f"{base}.self_attn.{name}_proj"] = {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                }
            for name in ("gate", "up", "down"):
                layers[f"{base}.mlp.{name}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": layers,
        }
    return raw


def _gpu(index: int, *, capability: tuple[int, int], total_gib: int = 24, free_gib: float = 23.5) -> planning.Gpu:
    total = total_gib << 30
    return planning.Gpu(
        index=index,
        name=f"Synthetic SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        total_bytes=total,
        free_bytes=int(free_gib * (1 << 30)),
        capability=capability,
    )


def test_muse_glimmer_offline_import_and_cli_help_do_not_load_gpu_runtimes():
    worktree_root = Path(__file__).resolve().parents[1]
    script = f"""
import contextlib
import io
from pathlib import Path
import sys
from hyperflare_ampere_ada_recipes import cli, parameters, recipes
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import config, recipe

expected_root = Path({str(worktree_root)!r}).resolve()
assert Path(recipes.__file__).resolve().is_relative_to(expected_root), (
    f'imported recipes from {{recipes.__file__}}, expected under {{expected_root}}'
)
assert {{'muse-glimmer-1.5-30b-int4', 'muse-glimmer-1.5-30b-nvfp4', 'muse-glimmer-1.5-30b-exl3'}} <= set(recipes.aliases())
for alias in ('muse-glimmer-1.5-30b-int4', 'muse-glimmer-1.5-30b-nvfp4', 'muse-glimmer-1.5-30b-exl3'):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cli.main(['export', alias, '--help'])
        except SystemExit as exc:
            assert exc.code == 0
    help_text = buf.getvalue()
    assert '--kv-cache-dtype' in help_text and '(default: fp8)' in help_text, help_text
blocked = {{'torch', 'triton', 'flashinfer', 'humming', 'hyperflare_recipes', 'b12x'}}
assert not (blocked & set(sys.modules)), f'unexpected imports: {{blocked & set(sys.modules)}}'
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


def test_package_has_zero_blackwell_or_b12x_imports():
    pkg_root = Path(__file__).resolve().parents[1] / "hyperflare_ampere_ada_recipes"
    muse_glimmer_root = pkg_root / "recipes" / "muse_glimmer"
    for path in sorted(pkg_root.rglob("*.py")):
        forbidden = (
            ("hyperflare_recipes", "b12x")
            if path.is_relative_to(muse_glimmer_root)
            else ("hyperflare_recipes",)
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{path}: forbidden import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{path}: forbidden import {node.module}"


def test_model_config_accepts_int4_and_nvfp4_and_rejects_invalid():
    int4 = ModelConfig.from_dict(_sample_config(weights_format="int4"))
    assert int4.weights_format == "int4"
    assert int4.layers == 52
    assert int4.hidden == 6656
    assert int4.intermediate == 19968
    assert int4.vocabulary == 202048
    assert sum(int4.attention(i).window == 2048 for i in range(int4.layers)) == 39
    assert sum(int4.attention(i).rotary_dim == 0 for i in range(int4.layers)) == 13

    nvfp4 = ModelConfig.from_dict(_sample_config(weights_format="nvfp4"))
    assert nvfp4.weights_format == "nvfp4"

    bad_gs = _sample_config(weights_format="int4")
    bad_gs["quantization_config"]["group_size"] = 128
    with pytest.raises(ValueError, match="group_size=256"):
        ModelConfig.from_dict(bad_gs)

    bad_geom = _sample_config(weights_format="int4")
    bad_geom["text_config"]["sliding_window"] = 4096
    with pytest.raises(ValueError, match="sliding_window"):
        ModelConfig.from_dict(bad_geom)

    bad_quant = _sample_config(weights_format="int4")
    bad_quant["quantization_config"] = {"quant_method": "unsupported"}
    with pytest.raises(ValueError):
        ModelConfig.from_dict(bad_quant)


def test_pool_byte_accounting_matches_recipe_rank_costs():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    cfg = ModelConfig.from_dict(_sample_config(weights_format="int4"))
    assert page_bytes(cfg, kv_dtype="bf16") == RECIPE.ranks[1].page_bytes
    assert continuation_layout(cfg, kv_dtype="bf16", dflash=True).row_bytes == RECIPE.ranks[1].state_row_bytes
    assert continuation_layout(cfg, kv_dtype="bf16", dflash=False).row_bytes == RECIPE.plain_ranks[1].state_row_bytes

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
        gpus=(_gpu(0, capability=(8, 9)),),
    )
    fp8_row_bytes, fp8_page_bytes = _glimmer_fp8_rank_costs(RECIPE.ranks[1], ctx)
    assert page_bytes(cfg, kv_dtype="fp8") == fp8_page_bytes
    assert continuation_layout(cfg, kv_dtype="fp8", dflash=True).row_bytes == fp8_row_bytes

    plain_fp8_row_bytes, plain_fp8_page_bytes = _glimmer_fp8_rank_costs(RECIPE.plain_ranks[1], ctx)
    assert page_bytes(cfg, kv_dtype="fp8") == plain_fp8_page_bytes
    assert continuation_layout(cfg, kv_dtype="fp8", dflash=False).row_bytes == plain_fp8_row_bytes


def test_fractional_q4_and_nvfp4_weight_dequant_and_humming_conversion_parity():
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        dequantize_fractional_q4,
        dequantize_nvfp4,
        make_fractional_q4_humming_weight,
        make_nvfp4_humming_weight,
    )

    torch.manual_seed(7)
    n, k, gs = 16, 512, 256
    q = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    scale = (torch.rand((n, k // gs), dtype=torch.float16) * 0.25 + 0.01).contiguous()
    offset = (torch.randn((n, k // gs), dtype=torch.float16) * 2.0 - 7.5).contiguous()

    deq = dequantize_fractional_q4(packed, scale, offset, group_size=gs)
    assert deq.dtype == torch.bfloat16 and tuple(deq.shape) == (n, k)

    hw = make_fractional_q4_humming_weight(packed, scale, offset, shape_n=n, shape_k=k, group_size=gs)
    assert hw.shape_n == n and hw.shape_k == k
    assert hw.weight.dtype == torch.int32 and tuple(hw.weight.shape) == (n, k // 8)
    assert hw.weight_scale.dtype == torch.bfloat16
    assert hw.zero_point is not None and hw.zero_point.dtype == torch.bfloat16
    assert hw.weight_schema.has_zero_point is True
    assert hw.weight_schema.is_fp_zero_point is True
    assert hw.weight_schema.weight_scale_group_size == 256

    # Verify Humming's (q - zero_point) * scale convention matches Meta's (q + offset) * scale.
    unpacked_u8 = hw.weight.view(torch.uint8)
    q_humming = torch.stack((unpacked_u8 & 0x0F, (unpacked_u8 >> 4) & 0x0F), dim=-1).view(n, k // gs, gs).float()
    reconstructed = (
        (q_humming - hw.zero_point.float().unsqueeze(-1)) * hw.weight_scale.float().unsqueeze(-1)
    ).reshape(n, k).to(torch.bfloat16)
    torch.testing.assert_close(reconstructed, deq, atol=2e-2, rtol=2e-2)

    # Verify NVFP4 dequantization and ModeloptNvfp4WeightSchema packaging.
    w_nv = torch.randint(0, 256, (16, 128), dtype=torch.uint8)
    s_nv = torch.ones((16, 16), dtype=torch.float8_e4m3fn)
    s2_nv = torch.tensor(0.5, dtype=torch.float32)
    deq_nv = dequantize_nvfp4(w_nv, s_nv, s2_nv)
    assert deq_nv.dtype == torch.bfloat16 and tuple(deq_nv.shape) == (16, 256)

    hw_nv = make_nvfp4_humming_weight(w_nv, s_nv, s2_nv, shape_n=16, shape_k=256)
    assert hw_nv.weight_schema.quant_algo == "nvfp4"
    assert hw_nv.weight_scale_2 is not None and tuple(hw_nv.weight_scale_2.shape) == (1,)


def test_planning_fit_and_kv_dtype_guards_across_sm80_sm86_sm89(monkeypatch, tmp_path):
    sm89 = (_gpu(0, capability=(8, 9), total_gib=24, free_gib=23.5),)
    sm86 = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)
    sm80 = (_gpu(0, capability=(8, 0), total_gib=80, free_gib=79.5),)

    # Ada SM89 fits natively on stock ignition ENGINE_CAPABILITIES for both default FP8 and explicit BF16 KV.
    bf16_params = replace(RECIPE.parameters, kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="bf16"))
    for alias in ("muse-glimmer-1.5-30b-int4", "muse-glimmer-1.5-30b-nvfp4", "muse-glimmer-1.5-30b-exl3"):
        resolved = recipe_registry.resolve(alias)
        bf16_plan = planning.fit(RECIPE, resolved.checkpoint, sm89, parameters=bf16_params)
        assert bf16_plan.fits
        assert bf16_plan.headroom_bytes == (384 << 20)
        assert bf16_plan.tokens > 100_000

        fp8_plan = planning.fit(RECIPE, resolved.checkpoint, sm89, parameters=RECIPE.parameters)
        assert fp8_plan.fits
        assert fp8_plan.tokens > bf16_plan.tokens

    # Exercise planning against an Ignition engine capability set that includes Ampere SM80 and SM86.
    ampere_caps = (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))

    int4_ckpt = recipe_registry.resolve("muse-glimmer-1.5-30b-int4").checkpoint
    nvfp4_ckpt = recipe_registry.resolve("muse-glimmer-1.5-30b-nvfp4").checkpoint

    int4_sm86 = planning.fit(ampere_recipe, int4_ckpt, sm86, parameters=ampere_recipe.parameters)
    assert int4_sm86.fits
    assert int4_sm86.headroom_bytes == (384 << 20)
    assert int4_sm86.tokens > 150_000

    nvfp4_sm86 = planning.fit(ampere_recipe, nvfp4_ckpt, sm86, parameters=ampere_recipe.parameters)
    assert nvfp4_sm86.fits
    assert nvfp4_sm86.tokens > 100_000

    int4_sm80 = planning.fit(ampere_recipe, int4_ckpt, sm80, parameters=ampere_recipe.parameters)
    assert int4_sm80.fits
    assert int4_sm80.headroom_bytes == planning.HEADROOM_BYTES

    # FP8 KV is supported on Ampere SM80/SM86 and Ada SM89, and fails closed on non-SM8x GPUs.
    fp8_params = replace(
        ampere_recipe.parameters,
        kv_cache_dtype=replace(ampere_recipe.parameters.kv_cache_dtype, dtype="fp8"),
    )
    for gpus in (sm86, sm80):
        ctx = ParameterContext(
            recipe=ampere_recipe,
            checkpoint=int4_ckpt,
            root=fp8_params,
            defaults=ampere_recipe.parameters,
            world_size=1,
            gpus=gpus,
        )
        fp8_params.validate(ctx)
        fp8_params.kv_cache_dtype.validate(ctx)
    sm75 = (_gpu(0, capability=(7, 5), total_gib=16, free_gib=15.5),)
    sm120 = (_gpu(0, capability=(12, 0), total_gib=96, free_gib=95.5),)
    for gpus in (sm75, sm120):
        ctx = ParameterContext(
            recipe=ampere_recipe,
            checkpoint=int4_ckpt,
            root=fp8_params,
            defaults=ampere_recipe.parameters,
            world_size=1,
            gpus=gpus,
        )
        with pytest.raises(UsageError, match="SM80/SM86/SM89") as exc_root:
            fp8_params.validate(ctx)
        assert type(exc_root.value) is UsageError
        with pytest.raises(UsageError, match="SM80/SM86/SM89") as exc_kv:
            fp8_params.kv_cache_dtype.validate(ctx)
        assert type(exc_kv.value) is UsageError

    # TP2 is available only for draft-free EXL3 plans; NVFP4 remains TP1.
    plain_parameters = replace(ampere_recipe.parameters, speculation=None)
    exl3_ckpt = recipe_registry.resolve("muse-glimmer-1.5-30b-exl3").checkpoint
    tp2_ctx = ParameterContext(
        recipe=ampere_recipe,
        checkpoint=exl3_ckpt,
        root=plain_parameters,
        defaults=plain_parameters,
        world_size=2,
        gpus=sm86 * 2,
    )
    plain_parameters.validate(tp2_ctx)
    nvfp4_tp2_ctx = replace(tp2_ctx, checkpoint=nvfp4_ckpt)
    with pytest.raises(UsageError, match="TP=1 only"):
        plain_parameters.validate(nvfp4_tp2_ctx)

    # inspect_replacement handles INT4, NVFP4, minimal, and broken directories.
    for fmt, exp_dev, exp_exp in (
        ("int4", _INT4_TEXT_BYTES, _INT4_EMBEDDING_EXPANSION),
        ("nvfp4", _NVFP4_TEXT_BYTES, _NVFP4_EMBEDDING_EXPANSION),
    ):
        d = tmp_path / fmt
        d.mkdir()
        (d / "config.json").write_text(json.dumps(_sample_config(weights_format=fmt)), encoding="utf-8")
        replaced = inspect_replacement(d, RECIPE.checkpoints[0])
        assert replaced is not None
        assert replaced.draft_bytes == DEFAULT_DRAFT_BYTES
        assert replaced.device_bytes == exp_dev + DEFAULT_DRAFT_BYTES
        assert replaced.expansion_bytes == exp_exp

    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "config.json").write_text('{"architectures": ["MuseGlimmerForConditionalGeneration"]}')
    assert inspect_replacement(minimal, RECIPE.checkpoints[0]) is None

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text('{"text_config": {"hidden_size": 128}}')
    with pytest.raises(UsageError):
        inspect_replacement(broken, RECIPE.checkpoints[0])


def test_frontend_validates_special_tokens_and_rejects_eom_eos(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.frontend import FRONTEND, prepare_frontend

    assert FRONTEND["rejected_tokens"] == [200091]
    assert FRONTEND["assistant_marker"] == "<|start|>assistant"

    specials = {
        200000: "<|begin_of_text|>",
        200001: "<|end_of_text|>",
        200007: "<|eom|>",
        200008: "<|eot|>",
        200022: "<|start|>",
        200023: "<|message|>",
    }
    vocab = {specials.get(i, f"tok_{i}"): i for i in range(200025)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="tok_0"))
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"bos_token": "<|begin_of_text|>"}', encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    settings = prepare_frontend(tmp_path, eos_token_ids=200001)
    assert 200001 in settings["eos_token_ids"]
    assert 200008 in settings["eos_token_ids"]

    with pytest.raises(ValueError, match="internal message boundary"):
        prepare_frontend(tmp_path, eos_token_ids=[200001, 200007])


def _make_small_paged_storage(
    *,
    slots: int = 8,
    pages: int = 8,
    hidden: int = 8,
    page_bytes_per_plane: int = 64,
):
    import torch
    from ignition.components.state import StateLayout
    from hyperflare_ampere_ada_recipes.components.paged_runtime import PagedStateStorage

    layout = StateLayout.from_specs(
        (
            ("last_hidden", (hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    page_specs = (
        ("layer0.key", (page_bytes_per_plane,)),
        ("layer0.value", (page_bytes_per_plane,)),
    )
    return PagedStateStorage.allocate(layout, page_specs, slots=slots, pages=pages, device="cpu")


def test_prepared_batch_slot0_not_corrupted_by_inactive_rows():
    import torch
    from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BATCH_VALIDATION_ERROR,
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    pool = _make_small_paged_storage(slots=6, pages=8)
    requests = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=4)
    inputs = BatchInputs.allocate(tokens=4, blocks=4, device="cpu", capacity=4)
    metadata = Metadata.allocate(tokens=4, rows=4, blocks=4, device="cpu")
    batch = PreparedBatch(inputs, requests, metadata, mode="decode", pool=pool, page_tokens=16)

    # Active slot 0 accompanied by three sentinel -1 inactive rows.
    requests.generation[0] = 7
    requests.status[0] = RUNNING
    requests.error_code[0] = 0
    requests.consumed_tokens[0] = 5
    requests.pending_token[0] = 42

    inputs.row_slot_ids.copy_(torch.tensor([0, -1, -1, -1], dtype=torch.int32))
    inputs.row_generations.copy_(torch.tensor([7, 0, 0, 0], dtype=torch.int64))
    inputs.live_rows[0] = 4
    inputs.request_state_rows[0, 0] = 2
    inputs.page_tables[0, 0] = 3

    m = batch.begin()
    assert m.lengths.tolist() == [1, 0, 0, 0]
    assert m.live_counts.tolist() == [1]
    assert m.token_ids[:1].tolist() == [42]
    assert m.positions[:1].tolist() == [5]
    batch.finish(m)

    assert requests.consumed_tokens[0].item() == 6
    assert requests.pending_token[0].item() == -1
    assert requests.status[0].item() == RUNNING
    assert requests.error_code[0].item() == 0
    assert pool.reserved_region("consumed_tokens")[2, 0].item() == 6
    assert pool.reserved_region("consumed_tokens")[0, 0].item() == 0

    # When slot 0 fails validation alongside -1 rows, ERROR and BATCH_VALIDATION_ERROR persist.
    requests.status[0] = RUNNING
    requests.error_code[0] = 0
    requests.pending_token[0] = -1
    m_fail = batch.begin()
    assert m_fail.lengths.tolist() == [0, 0, 0, 0]
    assert requests.status[0].item() == ERROR
    assert requests.error_code[0].item() == BATCH_VALIDATION_ERROR


def test_prepared_batch_decode_compaction_with_holes_and_all_inactive():
    import torch
    from ignition.components.sampling import DeviceRequestState, FINISHED, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    pool = _make_small_paged_storage(slots=8, pages=16)
    requests = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=4)
    inputs = BatchInputs.allocate(tokens=4, blocks=4, device="cpu", capacity=4)
    metadata = Metadata.allocate(tokens=4, rows=4, blocks=4, device="cpu")
    batch = PreparedBatch(inputs, requests, metadata, mode="decode", pool=pool, page_tokens=16)

    # Four submitted rows where active rows sit at indices 1 and 3: [False, True, False, True].
    requests.generation.copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int64))
    requests.status.copy_(torch.tensor([FINISHED, RUNNING, FINISHED, RUNNING], dtype=torch.int32))
    requests.consumed_tokens.copy_(torch.tensor([9, 12, 7, 35], dtype=torch.int64))
    requests.pending_token.copy_(torch.tensor([55, 101, 66, 303], dtype=torch.int64))

    inputs.row_slot_ids.copy_(torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    inputs.row_generations.copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int64))
    inputs.live_rows[0] = 4
    inputs.request_state_rows[1, 0] = 2
    inputs.request_state_rows[3, 0] = 4
    inputs.page_tables[1].copy_(torch.tensor([3, -1, -1, -1], dtype=torch.int32))
    inputs.page_tables[3].copy_(torch.tensor([5, 6, 7, -1], dtype=torch.int32))

    m = batch.begin()
    assert m.lengths.tolist() == [0, 1, 0, 1]
    assert m.query_start_loc.tolist() == [0, 0, 1, 1, 2]
    assert m.live_counts.tolist() == [2]
    assert m.token_ids.tolist() == [101, 303, 0, 0]
    assert m.positions.tolist() == [12, 35, -1, -1]
    assert m.requests.tolist() == [1, 3, 3, 3]
    assert m.sample_indices.tolist() == [0, 0, 0, 1]
    assert m.token_page_table.tolist() == [
        [3, -1, -1, -1],
        [5, 6, 7, -1],
        [5, 6, 7, -1],
        [5, 6, 7, -1],
    ]

    batch.finish(m)
    assert requests.consumed_tokens.tolist() == [9, 13, 7, 36]
    assert requests.pending_token.tolist() == [55, -1, 66, -1]
    assert pool.reserved_region("consumed_tokens")[2, 0].item() == 13
    assert pool.reserved_region("consumed_tokens")[4, 0].item() == 36

    # All-inactive 2-row decode batch: [False, False].
    requests2 = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=2)
    inputs2 = BatchInputs.allocate(tokens=2, blocks=3, device="cpu", capacity=2)
    metadata2 = Metadata.allocate(tokens=2, rows=2, blocks=3, device="cpu")
    batch2 = PreparedBatch(inputs2, requests2, metadata2, mode="decode", pool=pool, page_tokens=16)

    inputs2.row_slot_ids.copy_(torch.tensor([-1, -1], dtype=torch.int32))
    inputs2.live_rows[0] = 2
    m2 = batch2.begin()
    assert m2.lengths.tolist() == [0, 0]
    assert m2.query_start_loc.tolist() == [0, 0, 0]
    assert m2.live_counts.tolist() == [0]
    assert m2.token_ids.tolist() == [0, 0]
    assert m2.positions.tolist() == [-1, -1]
    assert m2.requests.tolist() == [1, 1]
    assert m2.token_page_table.tolist() == [[-1, -1, -1], [-1, -1, -1]]
    assert m2.sample_indices.tolist() == [0, 0]


def test_prepared_batch_prefill_1d_positions_and_batch_inputs_schema():
    import torch
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    assert "prefill_positions" not in BatchInputs.__dataclass_fields__

    pool = _make_small_paged_storage(slots=6, pages=8)
    requests = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=2)
    inputs = BatchInputs.allocate(tokens=8, blocks=4, device="cpu", capacity=2)
    assert inputs.draft_page_tables is None
    assert "prefill_positions" not in inputs.buffers()
    assert "draft_page_tables" not in inputs.buffers()

    metadata = Metadata.allocate(tokens=8, rows=1, blocks=4, device="cpu")
    batch = PreparedBatch(inputs, requests, metadata, mode="prefill", pool=pool, page_tokens=16)

    requests.generation[0] = 3
    requests.status[0] = RUNNING
    requests.consumed_tokens[0] = 17
    requests.pending_token[0] = -1

    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 3
    inputs.live_rows[0] = 1
    inputs.request_state_rows[0, 0] = 2
    inputs.query_lengths[0] = 5
    inputs.page_tables[0].copy_(torch.tensor([1, 4, -1, -1], dtype=torch.int32))
    inputs.token_ids.copy_(torch.tensor([11, 22, 33, 44, 55, 99, 99, 99], dtype=torch.int64))

    m = batch.begin()
    assert m.lengths.tolist() == [5]
    assert m.query_start_loc.tolist() == [0, 5]
    assert m.live_counts.tolist() == [5]
    assert m.token_ids.tolist() == [11, 22, 33, 44, 55, 0, 0, 0]
    assert m.positions.tolist() == [17, 18, 19, 20, 21, -1, -1, -1]
    assert m.requests.tolist() == [0] * 8
    assert m.sample_indices.tolist() == [4]


def test_prepared_batch_begin_bounds_checks_fail_closed():
    import torch
    from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BATCH_VALIDATION_ERROR,
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    def make_case(mode: str):
        pool = _make_small_paged_storage(slots=4, pages=4)
        rows = 1 if mode == "prefill" else 2
        tokens = 4 if mode == "prefill" else 2
        requests = DeviceRequestState.allocate("cpu", vocab_size=100, capacity=2)
        inputs = BatchInputs.allocate(tokens=tokens, blocks=2, device="cpu", capacity=2)
        metadata = Metadata.allocate(tokens=tokens, rows=rows, blocks=2, device="cpu")
        batch = PreparedBatch(inputs, requests, metadata, mode=mode, pool=pool, page_tokens=8)

        requests.generation[0] = 1
        requests.status[0] = RUNNING
        requests.consumed_tokens[0] = 2
        requests.pending_token[0] = -1 if mode == "prefill" else 10
        inputs.row_slot_ids[0] = 0
        inputs.row_generations[0] = 1
        inputs.live_rows[0] = 1
        inputs.request_state_rows[0, 0] = 1
        inputs.page_tables[0].copy_(torch.tensor([0, 1], dtype=torch.int32))
        if mode == "prefill":
            inputs.query_lengths[0] = 3
            inputs.token_ids[:3].copy_(torch.tensor([1, 2, 3], dtype=torch.int64))
        return batch, inputs, requests, pool

    def assert_fails_closed(batch, requests, slot: int = 0) -> None:
        m = batch.begin()
        assert int(m.lengths.sum().item()) == 0
        assert requests.status[slot].item() == ERROR
        assert requests.error_code[slot].item() == BATCH_VALIDATION_ERROR

    # OOB state_row: null row 0 and >= memory_capacity[0].
    for bad_state_row in (0, 4, 9):
        batch, inputs, requests, _ = make_case("prefill")
        inputs.request_state_rows[0, 0] = bad_state_row
        assert_fails_closed(batch, requests)

    # OOB page_tables: negative and >= memory_capacity[1] in a required page block.
    for bad_page in (-1, 4, 7):
        batch, inputs, requests, _ = make_case("prefill")
        inputs.page_tables[0, 0] = bad_page
        assert_fails_closed(batch, requests)

    # Context overflow: consumed + length > blocks * page_tokens (2 * 8 = 16).
    batch, inputs, requests, _ = make_case("prefill")
    requests.consumed_tokens[0] = 14
    inputs.query_lengths[0] = 3
    assert_fails_closed(batch, requests)

    batch, inputs, requests, _ = make_case("decode")
    requests.consumed_tokens[0] = 16
    assert_fails_closed(batch, requests)

    # OOB token_ids in prefill and OOB pending_token in decode.
    for bad_token in (-1, 100):
        batch, inputs, requests, _ = make_case("prefill")
        inputs.token_ids[1] = bad_token
        assert_fails_closed(batch, requests)

        batch, inputs, requests, _ = make_case("decode")
        requests.pending_token[0] = bad_token
        assert_fails_closed(batch, requests)

    # Invalid live_rows (> rows).
    batch, inputs, requests, _ = make_case("decode")
    inputs.live_rows[0] = 3
    assert_fails_closed(batch, requests)

    # Duplicate active slots in decode.
    batch, inputs, requests, _ = make_case("decode")
    inputs.row_slot_ids.copy_(torch.tensor([0, 0], dtype=torch.int32))
    inputs.row_generations.copy_(torch.tensor([1, 1], dtype=torch.int64))
    inputs.live_rows[0] = 2
    assert_fails_closed(batch, requests)


def test_prepared_batch_finish_dynamic_state_rows_and_null_row_guard():
    import torch
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BatchInputs,
        Metadata,
        PagedStateStorage,
        PreparedBatch,
    )

    base = _make_small_paged_storage(slots=4, pages=4)
    reserved_backing = torch.zeros((8, base.layout.row_bytes), dtype=torch.uint8)
    memory_capacity = torch.tensor([7, 4], dtype=torch.int64)
    pool = PagedStateStorage(
        backing=base.backing,
        layout=base.layout,
        memory_capacity=memory_capacity,
        pages=base.pages,
        reserved_backing=reserved_backing,
    )
    assert pool.backing.shape[0] == 4 and pool.reserved_backing.shape[0] == 8

    # Plant sentinels on null row 0 and on the last row of backing (row 3).
    consumed_view = pool.reserved_region("consumed_tokens")
    consumed_view[0, 0] = 999
    consumed_view[3, 0] = 777

    requests = DeviceRequestState.allocate("cpu", vocab_size=100, capacity=2)
    inputs = BatchInputs.allocate(tokens=2, blocks=2, device="cpu", capacity=2)
    metadata = Metadata.allocate(tokens=2, rows=2, blocks=2, device="cpu")
    batch = PreparedBatch(inputs, requests, metadata, mode="decode", pool=pool, page_tokens=8)

    requests.generation[0] = 5
    requests.status[0] = RUNNING
    requests.consumed_tokens[0] = 10
    requests.pending_token[0] = 12

    # Active row targets state_row 5 (>= backing.shape[0] == 4, < memory_capacity[0] == 7);
    # inactive row 1 resolves to state_row 0 and must never mutate null row 0.
    inputs.row_slot_ids.copy_(torch.tensor([0, -1], dtype=torch.int32))
    inputs.row_generations.copy_(torch.tensor([5, 0], dtype=torch.int64))
    inputs.live_rows[0] = 2
    inputs.request_state_rows[0, 0] = 5
    inputs.page_tables[0, 0] = 1
    inputs.page_tables[0, 1] = 2

    m = batch.begin()
    assert m.state_rows.tolist() == [5, 0]
    assert m.lengths.tolist() == [1, 0]
    batch.finish(m)

    assert consumed_view[5, 0].item() == 11
    assert consumed_view[3, 0].item() == 777
    assert consumed_view[0, 0].item() == 999


def test_paged_state_storage_clear_for_preparation_and_single_gpu_session():
    import torch
    from hyperflare_ampere_ada_recipes.components.paged_runtime import SingleGpuSession

    pool = _make_small_paged_storage(slots=6, pages=5, page_bytes_per_plane=32)
    pool.backing.fill_(0xAB)
    for page_tensor in pool.pages.values():
        page_tensor.fill_(0xCD)

    pool.memory_capacity[0] = 3
    pool.memory_capacity[1] = 2
    pool.clear_for_preparation()

    assert torch.all(pool.backing[:3] == 0)
    assert torch.all(pool.backing[3:] == 0xAB)
    for page_tensor in pool.pages.values():
        assert torch.all(page_tensor[:2] == 0)
        assert torch.all(page_tensor[2:] == 0xCD)

    session = SingleGpuSession()
    assert session._graph_catalog_reported is False
    with session.capture():
        session._graph_catalog_reported = True
    assert session._graph_catalog_reported is True
    assert session.close() is None


@pytest.mark.parametrize("dtype_name", ["bf16", "fp8"])
@pytest.mark.parametrize(
    ("start", "length"),
    [
        (0, 0),
        (0, 6),
        (7, 0),
        (7, 6),
        (8, 0),
        (8, 6),
        (13, 0),
        (13, 6),
    ],
)
def test_stage_windows_and_commit_window_wraparound_bf16_and_fp8(dtype_name, start, length):
    import torch
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        Metadata,
        commit_window,
        stage_windows,
    )

    window = 8
    kv_heads = 2
    head_dim = 4
    chunk_tokens = 6
    target_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float8_e4m3fn

    # Build a deterministic logical sequence of tokens with distinct per-position values.
    total_positions = start + chunk_tokens + 2
    logical = torch.empty((total_positions, kv_heads, head_dim), dtype=torch.bfloat16)
    for pos in range(total_positions):
        base = float(pos + 1)
        for h in range(kv_heads):
            for d in range(head_dim):
                logical[pos, h, d] = base + 0.25 * h + 0.0625 * d
    if target_dtype == torch.float8_e4m3fn:
        # Inject out-of-range magnitudes in the current chunk to exercise [-448, 448] clamping.
        logical[start, 0, 0] = 1000.0
        logical[start + min(1, chunk_tokens - 1), 1, 2] = -900.0

    def expected_quantized(t: torch.Tensor) -> torch.Tensor:
        if target_dtype == torch.float8_e4m3fn:
            return t.clamp(-448.0, 448.0).to(target_dtype)
        return t.to(target_dtype)

    # Populate circular history for state row 1 with sentinel values on rows 0 and 2.
    history = torch.full((3, window, kv_heads, head_dim), 3.0, dtype=target_dtype)
    sentinel_row0 = history[0].clone()
    sentinel_row2 = history[2].clone()
    prefix_begin = max(0, start - window)
    for pos in range(prefix_begin, start):
        history[1, pos % window] = expected_quantized(logical[pos])
    history_before = history[1].clone()

    values = logical[start : start + chunk_tokens].contiguous()
    # Output holds (pages, page_tokens, kv_heads, head_dim) with capacity >= window + chunk_tokens.
    output_capacity = window + chunk_tokens
    output = torch.full((2, output_capacity // 2, kv_heads, head_dim), 7.0, dtype=target_dtype)

    m = Metadata.allocate(tokens=chunk_tokens, rows=1, blocks=1, device="cpu")
    m.state_rows[0] = 1
    m.starts[0] = start
    m.lengths[0] = length
    m.query_start_loc[0] = 0
    m.query_start_loc[1] = length

    stage_windows(history, values, output, m)
    flat_out = output.view(output_capacity, kv_heads, head_dim)
    assert not torch.isnan(flat_out.float()).any()

    if length == 0:
        assert torch.all(flat_out.float() == 0)
    else:
        valid_count = (start + length) - prefix_begin
        for idx in range(valid_count):
            pos = prefix_begin + idx
            exp = expected_quantized(logical[pos])
            torch.testing.assert_close(flat_out[idx].float(), exp.float(), atol=0.0, rtol=0.0)
        assert torch.all(flat_out[valid_count:].float() == 0)
        if target_dtype == torch.float8_e4m3fn:
            cur_offset = start - prefix_begin
            assert flat_out[cur_offset, 0, 0].float().item() == 448.0
            assert flat_out[cur_offset + 1, 1, 2].float().item() == -448.0

    commit_window(
        history,
        values,
        torch.tensor(1, dtype=torch.int64),
        torch.tensor(start, dtype=torch.int64),
        torch.tensor(length, dtype=torch.int64),
    )
    assert not torch.isnan(history.float()).any()
    torch.testing.assert_close(history[0].float(), sentinel_row0.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(history[2].float(), sentinel_row2.float(), atol=0.0, rtol=0.0)

    if length == 0:
        torch.testing.assert_close(history[1].float(), history_before.float(), atol=0.0, rtol=0.0)
    else:
        end = start + length
        expected_row1 = history_before.clone()
        for pos in range(max(start, end - window), end):
            expected_row1[pos % window] = expected_quantized(logical[pos])
        torch.testing.assert_close(history[1].float(), expected_row1.float(), atol=0.0, rtol=0.0)
        if target_dtype == torch.float8_e4m3fn:
            assert history[1, start % window, 0, 0].float().item() == 448.0
            assert history[1, (start + 1) % window, 1, 2].float().item() == -448.0


def test_maintenance_stage_agree_and_completion_records():
    import torch
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState, ERROR, FINISHED, RUNNING
    from ignition.components.state_transfer import StateCommands
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        MAINTENANCE_ADMISSION_ERROR_SHIFT,
        MAINTENANCE_ERROR_BASE,
        MAINTENANCE_TRANSFER_ERROR,
        _stage_and_agree_maintenance,
        _write_maintenance_completions,
    )

    capacity = 4
    expected_shifted = MAINTENANCE_TRANSFER_ERROR << MAINTENANCE_ADMISSION_ERROR_SHIFT
    assert expected_shifted == (8 << 8)

    def make_maintenance_state(mode: str):
        requests = DeviceRequestState.allocate("cpu", vocab_size=100, capacity=capacity)
        commands = StateCommands.allocate("cpu", capacity=capacity)
        request_state_rows = torch.zeros((capacity, 8), dtype=torch.int64)
        slots = torch.full((capacity,), -1, dtype=torch.int32)
        epochs = torch.zeros((capacity,), dtype=torch.int64)
        count = torch.tensor([1], dtype=torch.int32)
        admission_errors = None if mode == "snapshot" else torch.zeros((capacity,), dtype=torch.int32)

        slots[0] = 1
        epochs[0] = 9
        request_state_rows[1, 0] = 2
        commands.num_ops[0] = 1
        commands.request_slots[0] = 1
        commands.errors.zero_()

        if mode == "init":
            commands.operation[0] = 1
            commands.source_slots[0] = -1
            commands.destination_slots[0] = 2
        elif mode == "restore":
            commands.operation[0] = 0
            commands.source_slots[0] = 3
            commands.destination_slots[0] = 2
        else:
            requests.generation[1] = 9
            requests.status[1] = RUNNING
            requests.consumed_tokens[1] = 24
            requests.generated_tokens[1] = 5
            commands.operation[0] = 0
            commands.source_slots[0] = 2
            commands.destination_slots[0] = 5
        return requests, commands, request_state_rows, slots, epochs, count, admission_errors

    # Valid init, restore, and snapshot (both RUNNING and FINISHED).
    for mode in ("init", "restore", "snapshot"):
        requests, commands, state_rows, slots, epochs, count, adm_err = make_maintenance_state(mode)
        _stage_and_agree_maintenance(
            mode=mode,
            slots=slots,
            epochs=epochs,
            count=count,
            commands=commands,
            requests=requests,
            request_state_rows=state_rows,
            admission_errors=adm_err,
            capacity=capacity,
        )
        assert commands.errors.tolist() == [0, 0, 0, 0]
        if adm_err is not None:
            assert adm_err.tolist() == [0, 0, 0, 0]

    requests, commands, state_rows, slots, epochs, count, adm_err = make_maintenance_state("snapshot")
    requests.status[1] = FINISHED
    _stage_and_agree_maintenance(
        mode="snapshot",
        slots=slots,
        epochs=epochs,
        count=count,
        commands=commands,
        requests=requests,
        request_state_rows=state_rows,
        admission_errors=adm_err,
        capacity=capacity,
    )
    assert commands.errors.tolist() == [0, 0, 0, 0]

    # Init failure paths: bad op, bad source, bad dest, mismatched counts, upstream transfer error.
    for mutation in ("bad_op", "bad_source", "bad_dest", "mismatch_count", "upstream_transfer"):
        requests, commands, state_rows, slots, epochs, count, adm_err = make_maintenance_state("init")
        if mutation == "bad_op":
            commands.operation[0] = 0
        elif mutation == "bad_source":
            commands.source_slots[0] = 1
        elif mutation == "bad_dest":
            commands.destination_slots[0] = 4
        elif mutation == "mismatch_count":
            commands.num_ops[0] = 2
        elif mutation == "upstream_transfer":
            commands.errors[0] = 1
        _stage_and_agree_maintenance(
            mode="init",
            slots=slots,
            epochs=epochs,
            count=count,
            commands=commands,
            requests=requests,
            request_state_rows=state_rows,
            admission_errors=adm_err,
            capacity=capacity,
        )
        assert commands.errors[0].item() == MAINTENANCE_TRANSFER_ERROR
        assert adm_err[0].item() == expected_shifted

    # Restore failure paths: bad op, bad source (-1 and == dest), bad dest, upstream transfer error.
    for mutation in ("bad_op", "neg_source", "same_source_dest", "bad_dest", "upstream_transfer"):
        requests, commands, state_rows, slots, epochs, count, adm_err = make_maintenance_state("restore")
        if mutation == "bad_op":
            commands.operation[0] = 1
        elif mutation == "neg_source":
            commands.source_slots[0] = -1
        elif mutation == "same_source_dest":
            commands.source_slots[0] = 2
        elif mutation == "bad_dest":
            commands.destination_slots[0] = 4
        elif mutation == "upstream_transfer":
            commands.errors[0] = 3
        _stage_and_agree_maintenance(
            mode="restore",
            slots=slots,
            epochs=epochs,
            count=count,
            commands=commands,
            requests=requests,
            request_state_rows=state_rows,
            admission_errors=adm_err,
            capacity=capacity,
        )
        assert commands.errors[0].item() == MAINTENANCE_TRANSFER_ERROR
        assert adm_err[0].item() == expected_shifted

    # Snapshot failure paths: bad op, bad source, bad dest, mismatched counts, duplicate slot.
    for mutation in ("bad_op", "bad_source", "zero_dest", "same_dest", "mismatch_count", "duplicate_slot"):
        requests, commands, state_rows, slots, epochs, count, adm_err = make_maintenance_state("snapshot")
        if mutation == "bad_op":
            commands.operation[0] = 1
        elif mutation == "bad_source":
            commands.source_slots[0] = 3
        elif mutation == "zero_dest":
            commands.destination_slots[0] = 0
        elif mutation == "same_dest":
            commands.destination_slots[0] = 2
        elif mutation == "mismatch_count":
            commands.num_ops[0] = 2
        elif mutation == "duplicate_slot":
            count[0] = 2
            commands.num_ops[0] = 2
            slots[1] = 1
            epochs[1] = 9
            commands.request_slots[1] = 1
            commands.operation[1] = 0
            commands.source_slots[1] = 2
            commands.destination_slots[1] = 6
        _stage_and_agree_maintenance(
            mode="snapshot",
            slots=slots,
            epochs=epochs,
            count=count,
            commands=commands,
            requests=requests,
            request_state_rows=state_rows,
            admission_errors=adm_err,
            capacity=capacity,
        )
        assert commands.errors[0].item() == MAINTENANCE_TRANSFER_ERROR
        if mutation == "duplicate_slot":
            assert commands.errors[1].item() == MAINTENANCE_TRANSFER_ERROR

    # Verify Helios completion record layout for valid snapshot and failed maintenance.
    requests, commands, _, slots, epochs, count, _ = make_maintenance_state("snapshot")
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device="cpu")
    completion.records.fill_(123)
    frame = torch.tensor([1], dtype=torch.int32)
    sequence = torch.tensor([77], dtype=torch.int64)

    _write_maintenance_completions(
        completion.records,
        frame,
        sequence,
        slots,
        epochs,
        count,
        commands.errors,
        requests,
        capacity=capacity,
    )
    # Untouched frame 0 keeps sentinel; frame 1 slot 1 carries valid snapshot fields.
    assert torch.all(completion.records[0] == 123)
    rec = completion.records[1, 1]
    assert rec[0].item() == 9  # epoch
    assert rec[1].item() == 77  # sequence
    assert rec[2].item() == 24  # consumed
    assert rec[3].item() == 5  # generated
    assert rec[4].item() == -1  # token
    assert rec[5].item() == RUNNING  # status
    assert rec[6].item() == 0  # code
    assert rec[12].item() == -1
    assert rec[13].item() == 23  # consumed - 1
    assert rec[15].item() == 1
    assert rec[16].item() == -1

    inactive_rec = completion.records[1, 0]
    assert inactive_rec[0].item() == 0
    assert inactive_rec[1].item() == 0
    assert inactive_rec[2].item() == 0
    assert inactive_rec[3].item() == 0
    assert inactive_rec[4].item() == -1
    assert inactive_rec[5].item() == 0
    assert inactive_rec[6].item() == 0
    assert inactive_rec[12].item() == -1
    assert inactive_rec[15].item() == 1

    # Failed completion record writes status=ERROR, code=72 (64 + 8), and zeroed counters.
    commands.errors[0] = MAINTENANCE_TRANSFER_ERROR
    _write_maintenance_completions(
        completion.records,
        torch.tensor([0], dtype=torch.int32),
        sequence,
        slots,
        epochs,
        count,
        commands.errors,
        requests,
        capacity=capacity,
    )
    failed_rec = completion.records[0, 1]
    assert failed_rec[0].item() == 9
    assert failed_rec[1].item() == 77
    assert failed_rec[2].item() == 0
    assert failed_rec[3].item() == 0
    assert failed_rec[4].item() == -1
    assert failed_rec[5].item() == ERROR
    assert failed_rec[6].item() == MAINTENANCE_ERROR_BASE + MAINTENANCE_TRANSFER_ERROR == 72
    assert failed_rec[12].item() == -1
    assert failed_rec[13].item() == 0
    assert failed_rec[15].item() == 1


def test_contract_prepare_frontend_and_checkpoint_encoding():
    import torch
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation import contract as ignition_contract
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.preparation.execution import GraphSignature
    from hyperflare_ampere_ada_recipes.components.paged_runtime import BatchInputs
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import (
        checkpoint_encoding,
        prepare as prepare_contract,
    )
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.pool import ContinuationPool

    cfg = ModelConfig.from_dict(_sample_config(weights_format="int4"))
    slots = 4
    blocks = 2

    # Direct checkpoint_encoding unit checks.
    assert (
        checkpoint_encoding("cache.layer3.key", torch.uint8, (65536,), kv_dtype="bf16")
        == ignition_contract.CodecEncoding.BFLOAT16
    )
    assert (
        checkpoint_encoding("cache.layer3.value", torch.uint8, (32768,), kv_dtype="fp8")
        == ignition_contract.CodecEncoding.BYTES
    )

    for kv_dtype, expected_page_encoding in (
        ("bf16", ignition_contract.CodecEncoding.BFLOAT16),
        ("fp8", ignition_contract.CodecEncoding.BYTES),
    ):
        pool = ContinuationPool.allocate(cfg, slots=2, pages=1, device="cpu", kv_dtype=kv_dtype)
        requests = DeviceRequestState.allocate("cpu", vocab_size=cfg.vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens=64, blocks=blocks, device="cpu", capacity=slots)
        admission = AdmissionBuffers.allocate("cpu", vocab_size=cfg.vocabulary, capacity=slots)
        commands = StateCommands.allocate("cpu", capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32)
        sequence = torch.zeros(1, dtype=torch.int64)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device="cpu")

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

        prefill_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        decode_inputs = tuple(name for name in prefill_inputs if name != "token_ids")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        signatures = {
            "prefill64": GraphSignature("prefill", 1, 64, prefill_inputs, speculation_enabled=False),
            "decode4": GraphSignature("decode", slots, 1, decode_inputs, speculation_enabled=False),
            "resume4": GraphSignature(
                "resume", slots, 1, (*row_inputs, "sampling_grammar_mask"), speculation_enabled=False
            ),
            "init4": GraphSignature(
                "init",
                slots,
                1,
                ("request_state_rows", *admission.__dataclass_fields__, "page_tables", *commands.buffers()),
                speculation_enabled=False,
            ),
            "restore4": GraphSignature(
                "restore",
                slots,
                1,
                ("request_state_rows", *admission.__dataclass_fields__, "page_tables", *commands.buffers()),
                speculation_enabled=False,
            ),
            "snapshot4": GraphSignature(
                "snapshot",
                slots,
                1,
                (*row_inputs, "page_tables", *commands.buffers()),
                speculation_enabled=False,
            ),
        }

        result = prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=cfg.vocabulary,
            kv_dtype=kv_dtype,
        )

        assert result["version"] == 3
        assert result["vocabulary"] == cfg.vocabulary
        assert len(result["graphs"]) == len(signatures)

        graphs_by_name = {g["graph"]: g for g in result["graphs"]}
        for g in result["graphs"]:
            for binding in g["inputs"]:
                assert binding["source"] != p.PROMPT_POSITION
                assert binding["buffer"] != "draft_page_tables"

        decode_buffers = {b["buffer"] for b in graphs_by_name["decode4"]["inputs"]}
        assert "token_ids" not in decode_buffers
        prefill_buffers = {b["buffer"] for b in graphs_by_name["prefill64"]["inputs"]}
        assert "token_ids" in prefill_buffers

        effort = result["frontend"]["reasoning_effort"]
        assert tuple(effort["values"]) == ("low", "medium", "high", "xhigh")
        assert effort["default_value"] == "xhigh"

        codec_fields = result["cache"]["codec_layout"]["fields"]
        paged_fields = [f for f in codec_fields if f["buffer"].startswith("cache.layer")]
        assert len(paged_fields) == 26  # 13 global attention layers x (key, value)
        for field in paged_fields:
            assert field["encoding"] == expected_page_encoding


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("include_window", [True, False])
def test_scratch_allocate_and_rows_across_fused_and_window_modes(fused, include_window):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder import Scratch

    cfg = ModelConfig.from_dict(_sample_config(weights_format="int4"))
    scratch = Scratch.allocate(
        cfg,
        tokens=4,
        samples=2,
        device="cpu",
        fused=fused,
        include_window=include_window,
    )

    if fused:
        assert scratch.mlp_gate_up is not None and tuple(scratch.mlp_gate_up.shape) == (4, 2 * cfg.intermediate)
        assert scratch.mlp_gate is None and scratch.mlp_up is None
        assert scratch.attention.projected is not None
        assert scratch.attention.q_slice is None
        assert scratch.attention.k_slice is None
        assert scratch.attention.v_slice is None
        assert scratch.attention.gate_slice is None
    else:
        assert scratch.mlp_gate_up is None
        assert scratch.mlp_gate is not None and tuple(scratch.mlp_gate.shape) == (4, cfg.intermediate)
        assert scratch.mlp_up is not None and tuple(scratch.mlp_up.shape) == (4, cfg.intermediate)
        assert scratch.attention.projected is None
        assert scratch.attention.q_slice is not None
        assert scratch.attention.k_slice is not None
        assert scratch.attention.v_slice is not None
        assert scratch.attention.gate_slice is not None

    if include_window:
        assert scratch.attention.window_key is not None
        assert scratch.attention.window_value is not None
    else:
        assert scratch.attention.window_key is None
        assert scratch.attention.window_value is None

    sliced = scratch.rows(2, 1)
    assert tuple(sliced.embedding.shape) == (2, cfg.hidden)
    assert tuple(sliced.hidden.shape) == (1, cfg.hidden)
    assert tuple(sliced.logits.shape) == (1, cfg.vocabulary)
    assert tuple(sliced.mlp_act.shape) == (2, cfg.intermediate)
    assert tuple(sliced.mlp_output.shape) == (2, cfg.hidden)
    assert tuple(sliced.attention.output.shape) == (2, cfg.hidden)
    assert (sliced.mlp_gate_up is None) is (scratch.mlp_gate_up is None)
    assert (sliced.mlp_gate is None) is (scratch.mlp_gate is None)
    assert (sliced.mlp_up is None) is (scratch.mlp_up is None)
    assert (sliced.attention.projected is None) is (scratch.attention.projected is None)
    assert (sliced.attention.q_slice is None) is (scratch.attention.q_slice is None)
    assert (sliced.attention.window_key is None) is (scratch.attention.window_key is None)
    assert (sliced.attention.window_value is None) is (scratch.attention.window_value is None)
    if fused:
        assert tuple(sliced.mlp_gate_up.shape) == (2, 2 * cfg.intermediate)
        assert sliced.attention.projected.shape[0] == 2
    else:
        assert tuple(sliced.mlp_gate.shape) == (2, cfg.intermediate)
        assert tuple(sliced.mlp_up.shape) == (2, cfg.intermediate)
        assert sliced.attention.q_slice.shape[0] == 2
        assert sliced.attention.k_slice.shape[0] == 2
        assert sliced.attention.v_slice.shape[0] == 2
        assert sliced.attention.gate_slice.shape[0] == 2


def test_weight_containers_expose_weights_and_exclude_locks():
    from dataclasses import dataclass
    import torch
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_ampere_ada_recipes.components.linear import (
        PreparedDenseLinear,
        PreparedHummingLinear,
    )

    @dataclass
    class _WeightRoot:
        dense: PreparedDenseLinear
        humming: PreparedHummingLinear

    dense = PreparedDenseLinear(
        torch.randn((8, 16), dtype=torch.bfloat16),
        bias=torch.randn((8,), dtype=torch.bfloat16),
        persist=False,
    )

    # Construct a CPU PreparedHummingLinear instance to exercise its @weight_container declaration.
    humming = object.__new__(PreparedHummingLinear)
    humming.weight = torch.randint(0, 100, (8, 4), dtype=torch.int32)
    humming.weight_scale = torch.randn((8, 1), dtype=torch.bfloat16)
    humming.weight_scale_2 = torch.tensor([0.5], dtype=torch.float32)
    humming.zero_point = torch.zeros((8, 1), dtype=torch.bfloat16)
    humming.bias = torch.randn((8,), dtype=torch.bfloat16)
    humming.input_scale = torch.tensor([1.0], dtype=torch.float32)
    humming.input_scale_2 = torch.tensor([1.0], dtype=torch.float32)
    humming.locks = torch.zeros((64,), dtype=torch.int32)

    root = _WeightRoot(dense=dense, humming=humming)
    declaration = declare_weights(root, components=("dense", "humming"), layers=())
    views = list(declared_views(declaration))
    names = {name for name, _, _, _, _ in views}
    tensors = [tensor for _, _, tensor, _, _ in views]

    assert "weights.dense.weight_t" in names
    assert "weights.dense.bias" in names
    for field in (
        "weight",
        "weight_scale",
        "weight_scale_2",
        "zero_point",
        "bias",
        "input_scale",
        "input_scale_2",
    ):
        assert f"weights.humming.{field}" in names
    assert "weights.humming.locks" not in names
    assert all(tensor is not humming.locks for tensor in tensors)


def test_paged_kv_write_rejects_invalid_slot_mapping_and_mismatched_kv_dtypes():
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import paged_kv_write

    key = torch.zeros((2, 2, 64), dtype=torch.bfloat16)
    value = torch.zeros((2, 2, 64), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 16, 2, 64), dtype=torch.bfloat16)
    v_cache = torch.zeros((2, 16, 2, 64), dtype=torch.bfloat16)

    for bad_dtype in (torch.float32, torch.int16, torch.bool):
        bad_slots = torch.zeros((2,), dtype=bad_dtype)
        with pytest.raises(ValueError, match="int32 or int64"):
            paged_kv_write(key, value, k_cache, v_cache, bad_slots)

    valid_slots = torch.tensor([0, 1], dtype=torch.int64)
    for mismatched_v_dtype in (torch.float8_e4m3fn, torch.float16):
        v_bad = torch.zeros((2, 16, 2, 64), dtype=mismatched_v_dtype)
        with pytest.raises(ValueError, match="must match"):
            paged_kv_write(key, value, k_cache, v_bad, valid_slots)
