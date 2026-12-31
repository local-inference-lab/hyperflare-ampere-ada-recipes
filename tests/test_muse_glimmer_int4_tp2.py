# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for shard-aware Muse Glimmer INT4 draft loading."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig


def _projection_tensors(prefix: str, *, n: int, k: int, group_size: int) -> dict:
    import torch

    generator = torch.Generator().manual_seed(sum(prefix.encode("utf-8")))
    return {
        f"{prefix}.weight_packed": torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, generator=generator
        ),
        f"{prefix}.weight_scale": torch.randn(
            n, k // group_size, dtype=torch.float32, generator=generator
        ).to(torch.float16),
        f"{prefix}.weight_offset": torch.randn(
            n, k // group_size, dtype=torch.float32, generator=generator
        ).to(torch.float16),
    }


def _write_projection(directory, prefix: str, *, n: int, k: int, group_size: int) -> dict:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    tensors = _projection_tensors(prefix, n=n, k=k, group_size=group_size)
    save_file(tensors, str(directory / "model.safetensors"))
    return tensors


def _assert_projection_aligned(weight, group_size: int) -> None:
    assert weight.shape_k % group_size == 0
    assert weight.weight_schema.weight_scale_group_size == group_size
    assert weight.weight.shape[-1] * 4 == weight.shape_k // 2
    assert tuple(weight.weight_scale.shape) == (
        weight.shape_n,
        weight.shape_k // group_size,
    )
    assert tuple(weight.zero_point.shape) == tuple(weight.weight_scale.shape)


def _assert_fused_rows(full, first, second, extents: tuple[int, ...]) -> None:
    import torch

    full_raw = full.raw_tensors()
    first_raw = first.raw_tensors()
    second_raw = second.raw_tensors()
    full_start = 0
    rank_start = 0
    for extent in extents:
        width = extent // 2
        for name in ("weight", "weight_scale", "zero_point"):
            expected = full_raw[name][full_start : full_start + extent]
            actual = torch.cat(
                (
                    first_raw[name][rank_start : rank_start + width],
                    second_raw[name][rank_start : rank_start + width],
                ),
                dim=0,
            )
            assert torch.equal(actual, expected)
        full_start += extent
        rank_start += width
    assert full_start == full.shape_n
    assert rank_start == first.shape_n == second.shape_n


def _assert_columns(full, first, second) -> None:
    import torch

    full_raw = full.raw_tensors()
    first_raw = first.raw_tensors()
    second_raw = second.raw_tensors()
    for name in ("weight", "weight_scale", "zero_point"):
        assert torch.equal(
            torch.cat((first_raw[name], second_raw[name]), dim=1), full_raw[name]
        )


@pytest.mark.parametrize("group_size", (256, 128))
def test_int4_linear_shards_reassemble_for_group_sizes(tmp_path, group_size: int):
    import torch
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        _CheckpointReader,
        _load_int4_linear,
    )

    tensors = _write_projection(tmp_path, "proj", n=512, k=512, group_size=group_size)
    with _CheckpointReader(inspect_indexed_checkpoint(tmp_path)) as reader:
        whole = _load_int4_linear(
            reader,
            ("proj",),
            shape_k=512,
            expected_ns=(512,),
            device=torch.device("cpu"),
            group_size=group_size,
        )
        assert torch.equal(whole.weight, tensors["proj.weight_packed"].view(torch.int32))
        assert torch.equal(
            whole.weight_scale, tensors["proj.weight_scale"].to(torch.bfloat16)
        )
        assert torch.equal(
            whole.zero_point,
            (-tensors["proj.weight_offset"].float()).to(torch.bfloat16),
        )
        for axis in ("rows", "columns"):
            first = _load_int4_linear(
                reader,
                ("proj",),
                shape_k=512,
                expected_ns=(512,),
                device=torch.device("cpu"),
                group_size=group_size,
                **{axis: TensorParallelShard(0, 2).partition(512, alignment=128)},
            )
            second = _load_int4_linear(
                reader,
                ("proj",),
                shape_k=512,
                expected_ns=(512,),
                device=torch.device("cpu"),
                group_size=group_size,
                **{axis: TensorParallelShard(1, 2).partition(512, alignment=128)},
            )
            _assert_projection_aligned(first, group_size)
            _assert_projection_aligned(second, group_size)
            if axis == "rows":
                assert (first.shape_n, first.shape_k) == (256, 512)
                assert (second.shape_n, second.shape_k) == (256, 512)
                _assert_fused_rows(whole, first, second, (512,))
            else:
                assert (first.shape_n, first.shape_k) == (512, 256)
                assert (second.shape_n, second.shape_k) == (512, 256)
                _assert_columns(whole, first, second)


def _int4_tp2_config() -> DraftConfig:
    raw = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 512,
        "num_target_layers": 1,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "is_causal": False,
        "layer_types": ["sliding_attention"],
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "quantization_config": {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
            "format": "packed",
        },
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [0],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
        },
    }
    return DraftConfig(raw=raw, weights_format="int4", group_size=256)


def _write_full_int4_draft(directory, cfg: DraftConfig) -> dict:
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(cfg.raw), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {}

    def linear(prefix: str, n: int, k: int) -> None:
        tensors.update(_projection_tensors(prefix, n=n, k=k, group_size=cfg.int4_group_size))

    def bf16(name: str, shape: tuple[int, ...], seed: int = 0) -> None:
        count = math.prod(shape)
        tensors[name] = (
            torch.arange(count, dtype=torch.float32).reshape(shape) + seed
        ).to(torch.bfloat16)

    h = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    inter = cfg.intermediate
    aux_dim = len(cfg.target_layer_ids) * h
    linear("fc", h, aux_dim)
    bf16("hidden_norm.weight", (h,))
    bf16("norm.weight", (h,))
    bf16("candidate_selector.hidden_projection.weight", (cfg.selector_rank, h))
    bf16("candidate_selector.predecessor_codebook", (cfg.raw["vocab_size"], cfg.selector_rank))
    bf16("candidate_selector.successor_codebook", (cfg.raw["vocab_size"], cfg.selector_rank))
    conv_rows = 2 * cfg.conv_taps * (h // cfg.conv_group)
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        bf16(f"{base}.input_layernorm.weight", (h,))
        bf16(f"{base}.post_attention_layernorm.weight", (h,))
        bf16(f"{base}.self_attn.q_norm.weight", (cfg.head_dim,))
        bf16(f"{base}.self_attn.k_norm.weight", (cfg.head_dim,))
        for conv in ("attention_conv", "mlp_conv"):
            bf16(f"{base}.{conv}.base_kernel", (2, cfg.conv_taps, h))
            bf16(f"{base}.{conv}.kernel_projection.weight", (conv_rows, h))
        linear(f"{base}.self_attn.q_proj", q_dim, h)
        linear(f"{base}.self_attn.k_proj", kv_dim, h)
        linear(f"{base}.self_attn.v_proj", kv_dim, h)
        linear(f"{base}.self_attn.o_proj", h, q_dim)
        linear(f"{base}.mlp.gate_proj", inter, h)
        linear(f"{base}.mlp.up_proj", inter, h)
        linear(f"{base}.mlp.down_proj", h, inter)
    save_file(tensors, str(directory / "model.safetensors"))
    return tensors


def _load_full(directory, cfg: DraftConfig, monkeypatch, shard=None):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_weights import DraftWeights

    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )
    return DraftWeights.load(
        directory,
        SimpleNamespace(vocabulary=cfg.raw["vocab_size"]),
        torch.device("cpu"),
        shard=shard,
    )


def _expected_projection(prefix: str, n: int, k: int, group_size: int, tensors: dict):
    import torch

    return {
        "weight": tensors[f"{prefix}.weight_packed"].view(torch.int32),
        "weight_scale": tensors[f"{prefix}.weight_scale"].to(torch.bfloat16),
        "zero_point": (-tensors[f"{prefix}.weight_offset"].float()).to(torch.bfloat16),
    }


def _assert_checkpoint_projection(actual, prefixes, extents, k: int, group_size: int, tensors: dict):
    import torch

    parts = [
        _expected_projection(prefix, n, k, group_size, tensors)
        for prefix, n in zip(prefixes, extents, strict=True)
    ]
    actual_raw = actual.raw_tensors()
    for name in ("weight", "weight_scale", "zero_point"):
        expected = parts[0][name] if len(parts) == 1 else torch.cat(
            [part[name] for part in parts], dim=0
        )
        assert torch.equal(actual_raw[name], expected)


def _assert_whole_reads_equal(full, first, second, tensors: dict) -> None:
    import torch

    def check(name: str, full_value, first_value, second_value) -> None:
        assert torch.equal(first_value, full_value)
        assert torch.equal(second_value, full_value)
        assert torch.equal(full_value, tensors[name])

    check("hidden_norm.weight", full.hidden_norm, first.hidden_norm, second.hidden_norm)
    check("norm.weight", full.norm, first.norm, second.norm)
    for name in ("predecessor_codebook", "successor_codebook"):
        source_name = f"candidate_selector.{name}"
        check(
            source_name,
            getattr(full.selector, name),
            getattr(first.selector, name),
            getattr(second.selector, name),
        )
    check(
        "candidate_selector.hidden_projection.weight",
        full.selector.hidden_projection.weight,
        first.selector.hidden_projection.weight,
        second.selector.hidden_projection.weight,
    )
    for layer_index, (full_layer, first_layer, second_layer) in enumerate(
        zip(full.layers, first.layers, second.layers, strict=True)
    ):
        base = f"layers.{layer_index}"
        for name, suffix in (
            ("input_layernorm", "input_layernorm.weight"),
            ("post_attention_layernorm", "post_attention_layernorm.weight"),
            ("q_norm", "self_attn.q_norm.weight"),
            ("k_norm", "self_attn.k_norm.weight"),
        ):
            check(
                f"{base}.{suffix}",
                getattr(full_layer, name),
                getattr(first_layer, name),
                getattr(second_layer, name),
            )
        for conv in ("attention_conv", "mlp_conv"):
            full_conv = getattr(full_layer, conv)
            first_conv = getattr(first_layer, conv)
            second_conv = getattr(second_layer, conv)
            check(
                f"{base}.{conv}.base_kernel",
                full_conv.base_kernel,
                first_conv.base_kernel,
                second_conv.base_kernel,
            )
            check(
                f"{base}.{conv}.kernel_projection.weight",
                full_conv.kernel_projection.weight,
                first_conv.kernel_projection.weight,
                second_conv.kernel_projection.weight,
            )


def _int4_rank_bytes(loaded) -> int:
    def projection_bytes(weight) -> int:
        return sum(tensor.nbytes for tensor in weight.raw_tensors().values())

    total = projection_bytes(loaded.fc)
    total += loaded.hidden_norm.nbytes + loaded.norm.nbytes
    total += loaded.selector.hidden_projection.weight.nbytes
    total += loaded.selector.predecessor_codebook.nbytes
    total += loaded.selector.successor_codebook.nbytes
    for layer in loaded.layers:
        total += sum(
            tensor.nbytes
            for tensor in (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.q_norm,
                layer.k_norm,
            )
        )
        for conv in (layer.attention_conv, layer.mlp_conv):
            total += conv.base_kernel.nbytes + conv.kernel_projection.weight.nbytes
        for weight in (layer.qkv, layer.o_proj, layer.mlp_gate_up, layer.mlp_down):
            if isinstance(weight, tuple):
                total += sum(projection_bytes(part) for part in weight)
            else:
                total += projection_bytes(weight)
    context = loaded.context_kv
    if isinstance(context, tuple):
        total += sum(projection_bytes(part) for part in context)
    elif context is not None:
        total += projection_bytes(context)
    return total


def test_int4_draft_tp2_reassembles_fused_projections_and_replicates_raw_tensors(
    tmp_path, monkeypatch
):
    cfg = _int4_tp2_config()
    tensors = _write_full_int4_draft(tmp_path, cfg)
    full = _load_full(tmp_path, cfg, monkeypatch)
    first = _load_full(tmp_path, cfg, monkeypatch, TensorParallelShard(0, 2))
    second = _load_full(tmp_path, cfg, monkeypatch, TensorParallelShard(1, 2))
    h = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    inter = cfg.intermediate
    aux_dim = len(cfg.target_layer_ids) * h

    assert not isinstance(full.context_kv, tuple)
    assert not isinstance(first.context_kv, tuple)
    assert not isinstance(second.context_kv, tuple)
    assert (full.fc.shape_n, full.fc.shape_k) == (h, aux_dim)
    assert (first.fc.shape_n, first.fc.shape_k) == (h // 2, aux_dim)
    assert (second.fc.shape_n, second.fc.shape_k) == (h // 2, aux_dim)
    assert (full.context_kv.shape_n, full.context_kv.shape_k) == (2 * cfg.layers * kv_dim, h)
    assert (first.context_kv.shape_n, first.context_kv.shape_k) == (cfg.layers * kv_dim, h)
    assert (second.context_kv.shape_n, second.context_kv.shape_k) == (cfg.layers * kv_dim, h)
    _assert_fused_rows(full.fc, first.fc, second.fc, (h,))
    _assert_fused_rows(
        full.context_kv,
        first.context_kv,
        second.context_kv,
        (kv_dim,) * (2 * cfg.layers),
    )
    for full_layer, first_layer, second_layer in zip(
        full.layers, first.layers, second.layers, strict=True
    ):
        assert first_layer.qkv.shape_n == (q_dim + 2 * kv_dim) // 2
        assert second_layer.qkv.shape_n == (q_dim + 2 * kv_dim) // 2
        assert first_layer.mlp_gate_up.shape_n == inter
        assert second_layer.mlp_gate_up.shape_n == inter
        assert (first_layer.o_proj.shape_n, first_layer.o_proj.shape_k) == (h, q_dim // 2)
        assert (second_layer.o_proj.shape_n, second_layer.o_proj.shape_k) == (h, q_dim // 2)
        assert (first_layer.mlp_down.shape_n, first_layer.mlp_down.shape_k) == (h, inter // 2)
        assert (second_layer.mlp_down.shape_n, second_layer.mlp_down.shape_k) == (h, inter // 2)
        _assert_fused_rows(
            full_layer.qkv,
            first_layer.qkv,
            second_layer.qkv,
            (q_dim, kv_dim, kv_dim),
        )
        _assert_fused_rows(
            full_layer.mlp_gate_up,
            first_layer.mlp_gate_up,
            second_layer.mlp_gate_up,
            (inter, inter),
        )
        _assert_columns(full_layer.o_proj, first_layer.o_proj, second_layer.o_proj)
        _assert_columns(full_layer.mlp_down, first_layer.mlp_down, second_layer.mlp_down)
        for weight in (
            full_layer.qkv,
            first_layer.qkv,
            second_layer.qkv,
            full_layer.mlp_gate_up,
            first_layer.mlp_gate_up,
            second_layer.mlp_gate_up,
            full_layer.o_proj,
            first_layer.o_proj,
            second_layer.o_proj,
            full_layer.mlp_down,
            first_layer.mlp_down,
            second_layer.mlp_down,
        ):
            _assert_projection_aligned(weight, cfg.int4_group_size)
    _assert_whole_reads_equal(full, first, second, tensors)

    # A no-shard load retains the original fused checkpoint layout exactly.
    _assert_checkpoint_projection(full.fc, ("fc",), (h,), aux_dim, 256, tensors)
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        _assert_checkpoint_projection(
            full.layers[layer].qkv,
            (
                f"{base}.self_attn.q_proj",
                f"{base}.self_attn.k_proj",
                f"{base}.self_attn.v_proj",
            ),
            (q_dim, kv_dim, kv_dim),
            h,
            256,
            tensors,
        )
        _assert_checkpoint_projection(
            full.layers[layer].mlp_gate_up,
            (f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"),
            (inter, inter),
            h,
            256,
            tensors,
        )
        _assert_checkpoint_projection(
            full.layers[layer].o_proj,
            (f"{base}.self_attn.o_proj",),
            (h,),
            q_dim,
            256,
            tensors,
        )
        _assert_checkpoint_projection(
            full.layers[layer].mlp_down,
            (f"{base}.mlp.down_proj",),
            (h,),
            inter,
            256,
            tensors,
        )
    context_prefixes = tuple(
        f"layers.{layer}.self_attn.{kind}_proj"
        for layer in range(cfg.layers)
        for kind in ("k", "v")
    )
    _assert_checkpoint_projection(
        full.context_kv,
        context_prefixes,
        (kv_dim,) * (2 * cfg.layers),
        h,
        256,
        tensors,
    )


def test_int4_draft_tp2_rank_bytes_match_planner(tmp_path, monkeypatch):
    cfg = _int4_tp2_config()
    _write_full_int4_draft(tmp_path, cfg)
    vocabulary = cfg.raw["vocab_size"]
    for rank in (0, 1):
        shard = TensorParallelShard(rank, 2)
        loaded = _load_full(tmp_path, cfg, monkeypatch, shard)
        planned = cfg.int4_payload_bytes(vocabulary, shard) + cfg.context_kv_bytes(shard)
        assert planned == _int4_rank_bytes(loaded)
    whole = _load_full(tmp_path, cfg, monkeypatch)
    assert cfg.int4_payload_bytes(vocabulary) + cfg.context_kv_bytes() == _int4_rank_bytes(whole)


@pytest.mark.parametrize(
    ("axis", "group_size", "bounds", "message"),
    (
        ("columns", 256, (128, 384), "group_size=256"),
        ("columns", 128, (64, 192), "128-aligned"),
        ("rows", 256, (128, 384), "group_size=256"),
        ("rows", 128, (64, 192), "128-aligned"),
    ),
)
def test_int4_linear_rejects_unaligned_shard_boundaries(
    tmp_path, axis: str, group_size: int, bounds: tuple[int, int], message: str
):
    import torch
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        _CheckpointReader,
        _load_int4_linear,
    )

    _write_projection(tmp_path, "proj", n=512, k=512, group_size=group_size)
    with _CheckpointReader(inspect_indexed_checkpoint(tmp_path)) as reader:
        with pytest.raises(ValueError, match=message):
            _load_int4_linear(
                reader,
                ("proj",),
                shape_k=512,
                expected_ns=(512,),
                device=torch.device("cpu"),
                group_size=group_size,
                **{axis: bounds},
            )
