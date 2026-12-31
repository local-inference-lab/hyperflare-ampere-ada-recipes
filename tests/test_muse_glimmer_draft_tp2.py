# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for shard-aware Muse Glimmer EXL3 draft loading."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_config import DraftConfig


def _draft_config() -> DraftConfig:
    return DraftConfig(
        raw={
            "hidden_size": 384,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 512,
            "num_target_layers": 1,
            "quantization_config": {
                "quant_method": "exl3",
                "codebook": "mul1",
                "bits": 3,
            },
            "dflash_config": {
                "target_layer_ids": [0],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 16,
                "selector_top_k": 4,
            },
        },
        weights_format="exl3",
    )


def _exl3_prefixes(cfg: DraftConfig) -> tuple[str, ...]:
    prefixes = ["fc"]
    for layer in range(cfg.layers):
        base = f"layers.{layer}"
        prefixes.extend(
            (
                f"{base}.self_attn.q_proj",
                f"{base}.self_attn.k_proj",
                f"{base}.self_attn.v_proj",
                f"{base}.self_attn.o_proj",
                f"{base}.mlp.gate_proj",
                f"{base}.mlp.up_proj",
                f"{base}.mlp.down_proj",
            )
        )
    return tuple(prefixes)


def _exl3_config_from_sidecar(*, bits=4, tensor_bits=None, group_size=None) -> DraftConfig:
    raw = dict(_draft_config().raw)
    quantization = {"quant_method": "exl3", "codebook": "mul1", "bits": bits}
    if group_size is not None:
        quantization["group_size"] = group_size
    if tensor_bits is not None:
        quantization["tensor_storage"] = {
            prefix: {"bits_per_weight": bitrate}
            for prefix, bitrate in tensor_bits.items()
        }
    raw["quantization_config"] = quantization
    return DraftConfig(raw=raw, weights_format="exl3")


def _projection_tensors(prefix: str, *, k: int, n: int, bits: int = 3) -> dict:
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3_MUL1_SENTINEL

    generator = torch.Generator().manual_seed(17)
    padded_n = ((n + 127) // 128) * 128
    return {
        f"{prefix}.trellis": torch.randint(
            -100,
            100,
            (k // 16, padded_n // 16, int(bits * 16)),
            dtype=torch.int16,
            generator=generator,
        ),
        f"{prefix}.suh": torch.arange(k, dtype=torch.float16) / 100,
        f"{prefix}.svh": torch.arange(padded_n, dtype=torch.float16) / 100,
        f"{prefix}.mul1": torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64),
    }


def _write_draft(directory, cfg: DraftConfig, *, bits=None) -> dict:
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(cfg.raw), encoding="utf-8"
    )
    bitrates = bits or {}

    def projection_bits(prefix: str):
        return bitrates.get(prefix, 3)

    h = cfg.hidden
    q_dim = cfg.heads * cfg.head_dim
    kv_dim = cfg.kv_heads * cfg.head_dim
    inter = cfg.intermediate
    aux_dim = len(cfg.target_layer_ids) * h
    tensors = _projection_tensors(
        "fc", k=aux_dim, n=h, bits=projection_bits("fc")
    )
    projections = (
        ("self_attn.q_proj", h, q_dim),
        ("self_attn.k_proj", h, kv_dim),
        ("self_attn.v_proj", h, kv_dim),
        ("self_attn.o_proj", q_dim, h),
        ("mlp.gate_proj", h, inter),
        ("mlp.up_proj", h, inter),
        ("mlp.down_proj", inter, h),
    )
    for name, k, n in projections:
        prefix = f"layers.0.{name}"
        tensors.update(
            _projection_tensors(prefix, k=k, n=n, bits=projection_bits(prefix))
        )
    for name, shape in (
        ("hidden_norm.weight", (h,)),
        ("norm.weight", (h,)),
        ("layers.0.input_layernorm.weight", (h,)),
        ("layers.0.post_attention_layernorm.weight", (h,)),
        ("layers.0.self_attn.q_norm.weight", (cfg.head_dim,)),
        ("layers.0.self_attn.k_norm.weight", (cfg.head_dim,)),
        ("candidate_selector.predecessor_codebook", (cfg.raw["vocab_size"], cfg.selector_rank)),
        ("candidate_selector.successor_codebook", (cfg.raw["vocab_size"], cfg.selector_rank)),
    ):
        tensors[name] = torch.arange(
            torch.tensor(shape).prod().item(), dtype=torch.float32
        ).reshape(shape).to(torch.bfloat16)
    tensors["candidate_selector.hidden_projection.weight"] = torch.ones(
        (cfg.selector_rank, h), dtype=torch.bfloat16
    )
    conv_rows = 2 * cfg.conv_taps * (h // cfg.conv_group)
    for name in ("attention_conv", "mlp_conv"):
        tensors[f"layers.0.{name}.base_kernel"] = torch.ones(
            (2, cfg.conv_taps, h), dtype=torch.bfloat16
        )
        tensors[f"layers.0.{name}.kernel_projection.weight"] = torch.ones(
            (conv_rows, h), dtype=torch.bfloat16
        )
    save_file(tensors, str(directory / "model.safetensors"))
    return tensors


def _load(directory, cfg: DraftConfig, monkeypatch, shard=None):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.draft_weights import DraftWeights

    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )
    return DraftWeights.load(
        directory,
        SimpleNamespace(vocabulary=cfg.raw["vocab_size"]),
        "cpu",
        shard=shard,
    )


def _dense_weight(weight):
    return weight.weight if hasattr(weight, "weight") else weight


def _assert_raw_equal(full, first, second) -> None:
    import torch

    for name in ("hidden_norm", "norm"):
        assert torch.equal(getattr(first, name), getattr(full, name))
        assert torch.equal(getattr(second, name), getattr(full, name))
    for name in ("predecessor_codebook", "successor_codebook"):
        assert torch.equal(
            getattr(first.selector, name), getattr(full.selector, name)
        )
        assert torch.equal(
            getattr(second.selector, name), getattr(full.selector, name)
        )
    assert torch.equal(
        _dense_weight(first.selector.hidden_projection),
        _dense_weight(full.selector.hidden_projection),
    )
    assert torch.equal(
        _dense_weight(second.selector.hidden_projection),
        _dense_weight(full.selector.hidden_projection),
    )
    for full_layer, first_layer, second_layer in zip(
        full.layers, first.layers, second.layers, strict=True
    ):
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "q_norm",
            "k_norm",
        ):
            assert torch.equal(getattr(first_layer, name), getattr(full_layer, name))
            assert torch.equal(getattr(second_layer, name), getattr(full_layer, name))
        for name in ("attention_conv", "mlp_conv"):
            full_conv = getattr(full_layer, name)
            first_conv = getattr(first_layer, name)
            second_conv = getattr(second_layer, name)
            assert torch.equal(first_conv.base_kernel, full_conv.base_kernel)
            assert torch.equal(second_conv.base_kernel, full_conv.base_kernel)
            assert torch.equal(
                _dense_weight(first_conv.kernel_projection),
                _dense_weight(full_conv.kernel_projection),
            )
            assert torch.equal(
                _dense_weight(second_conv.kernel_projection),
                _dense_weight(full_conv.kernel_projection),
            )


def _assert_aligned(weight) -> None:
    assert weight.in_features % 128 == 0
    assert weight.out_features % 128 == 0
    assert weight.trellis.shape[0] * 16 == weight.in_features
    assert weight.trellis.shape[1] * 16 == weight.out_features
    assert weight.suh.numel() == weight.in_features
    assert weight.svh.numel() == weight.out_features


def _assert_row_shards(full, first, second) -> None:
    import torch

    _assert_aligned(first)
    _assert_aligned(second)
    assert torch.equal(
        torch.cat((first.trellis, second.trellis), dim=1)[
            :, : full.trellis.shape[1]
        ],
        full.trellis,
    )
    assert torch.equal(first.suh, full.suh)
    assert torch.equal(second.suh, full.suh)
    assert torch.equal(
        torch.cat((first.svh, second.svh))[: full.svh.numel()], full.svh
    )


def _assert_column_shards(full, first, second) -> None:
    import torch

    _assert_aligned(first)
    _assert_aligned(second)
    assert torch.equal(torch.cat((first.trellis, second.trellis), dim=0), full.trellis)
    assert torch.equal(torch.cat((first.suh, second.suh), dim=0), full.suh)
    assert torch.equal(first.svh, full.svh)
    assert torch.equal(second.svh, full.svh)


def test_exl3_draft_tp2_reassembles_projections_and_replicates_raw_tensors(
    tmp_path, monkeypatch
):
    cfg = _draft_config()
    _write_draft(tmp_path, cfg)
    full = _load(tmp_path, cfg, monkeypatch)
    first = _load(tmp_path, cfg, monkeypatch, TensorParallelShard(0, 2))
    second = _load(tmp_path, cfg, monkeypatch, TensorParallelShard(1, 2))

    assert full.context_kv is None
    assert (full.fc.in_features, full.fc.out_features) == (384, 384)
    assert full.layers[0].qkv[0].out_features == 256
    assert full.layers[0].mlp_gate_up[0].out_features == 512
    assert full.layers[0].o_proj.in_features == 256
    assert full.layers[0].mlp_down.in_features == 512
    assert full.allocated_bytes == 0
    assert (first.fc.in_features, first.fc.out_features) == (384, 256)
    assert (second.fc.in_features, second.fc.out_features) == (384, 256)
    assert first.fc.trellis.shape[1] * 16 == 256
    assert second.fc.trellis.shape[1] * 16 == 256
    import torch

    assert torch.count_nonzero(second.fc.trellis[:, 8:]) == 0
    assert torch.count_nonzero(second.fc.svh[128:]) == 0
    _assert_row_shards(full.fc, first.fc, second.fc)

    for full_layer, first_layer, second_layer in zip(
        full.layers, first.layers, second.layers, strict=True
    ):
        for index in range(3):
            assert first_layer.qkv[index].out_features == 128
            assert second_layer.qkv[index].out_features == 128
            _assert_row_shards(
                full_layer.qkv[index], first_layer.qkv[index], second_layer.qkv[index]
            )
        for index in range(2):
            assert first_layer.mlp_gate_up[index].out_features == 256
            assert second_layer.mlp_gate_up[index].out_features == 256
            _assert_row_shards(
                full_layer.mlp_gate_up[index],
                first_layer.mlp_gate_up[index],
                second_layer.mlp_gate_up[index],
            )
        assert first_layer.o_proj.in_features == 128
        assert second_layer.o_proj.in_features == 128
        _assert_column_shards(full_layer.o_proj, first_layer.o_proj, second_layer.o_proj)
        assert first_layer.mlp_down.in_features == 256
        assert second_layer.mlp_down.in_features == 256
        _assert_column_shards(
            full_layer.mlp_down, first_layer.mlp_down, second_layer.mlp_down
        )

    assert isinstance(first.context_kv, tuple) and len(first.context_kv) == 2
    assert isinstance(second.context_kv, tuple) and len(second.context_kv) == 2
    _assert_row_shards(full.layers[0].k_proj, first.context_kv[0], second.context_kv[0])
    _assert_row_shards(full.layers[0].v_proj, first.context_kv[1], second.context_kv[1])
    _assert_raw_equal(full, first, second)


def _rank_read_bytes(loaded) -> int:
    """Count resident tensors and the validation sentinels read by one rank."""

    def projection_bytes(weight) -> int:
        return weight.trellis.nbytes + weight.suh.nbytes + weight.svh.nbytes

    def dense_bytes(weight) -> int:
        return _dense_weight(weight).nbytes

    total = projection_bytes(loaded.fc)
    total += loaded.hidden_norm.nbytes + loaded.norm.nbytes
    total += dense_bytes(loaded.selector.hidden_projection)
    total += loaded.selector.predecessor_codebook.nbytes
    total += loaded.selector.successor_codebook.nbytes
    projection_count = 1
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
            total += conv.base_kernel.nbytes + dense_bytes(conv.kernel_projection)
        for weight in (*layer.qkv, *layer.mlp_gate_up, layer.o_proj, layer.mlp_down):
            total += projection_bytes(weight)
        projection_count += 7
    context = loaded.context_kv if isinstance(loaded.context_kv, tuple) else ()
    for weight in context:
        total += projection_bytes(weight)
    projection_count += len(context)
    # The fixture stores one int64 MUL1 sentinel for every projection read.
    return total + projection_count * 8


def test_exl3_draft_tp2_rank_bytes_match_planner(tmp_path, monkeypatch):
    cfg = _draft_config()
    _write_draft(tmp_path, cfg)
    for rank in (0, 1):
        shard = TensorParallelShard(rank, 2)
        loaded = _load(tmp_path, cfg, monkeypatch, shard)
        planned = cfg.exl3_payload_bytes(
            cfg.raw["vocab_size"], shard, bits=3, sentinel_bytes=8
        ) + cfg.context_kv_bytes(shard, bits=3, sentinel_bytes=8)
        assert planned == _rank_read_bytes(loaded)

    whole = _load(tmp_path, cfg, monkeypatch)
    assert cfg.exl3_payload_bytes(
        cfg.raw["vocab_size"], bits=3, sentinel_bytes=8
    ) == _rank_read_bytes(whole)
    assert cfg.context_kv_bytes() == 0


def test_exl3_average_bitrate_uses_header_bytes_for_planning_and_loading(tmp_path, monkeypatch):
    raw = dict(_draft_config().raw)
    raw["quantization_config"] = {
        "quant_method": "exl3",
        "codebook": "mul1",
        "bits": 3.99,
    }
    cfg = DraftConfig(raw=raw, weights_format="exl3")
    draft_dir = tmp_path / "assistant"
    tensors = _write_draft(
        draft_dir,
        cfg,
        bits={prefix: 4 for prefix in _exl3_prefixes(cfg)},
    )
    target = SimpleNamespace(vocabulary=cfg.raw["vocab_size"], layers=cfg.layers)
    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_details,
        _shard_aware_draft_bytes,
    )

    draft_bytes, context_bytes, planned_cfg, sentinel_bytes, context_sentinel_bytes = (
        _inspect_embedded_draft_details(tmp_path, target)
    )
    assert draft_bytes == sum(tensor.nbytes for tensor in tensors.values())
    assert context_bytes == 0
    assert planned_cfg.exl3_default_bits == 3.99
    assert planned_cfg.exl3_expected_bits("fc") == 4

    whole = _load(draft_dir, cfg, monkeypatch)
    assert _rank_read_bytes(whole) == draft_bytes

    checkpoint = SimpleNamespace(
        draft_config=planned_cfg,
        draft_sentinel_bytes=sentinel_bytes,
        draft_context_sentinel_bytes=context_sentinel_bytes,
    )
    for rank in (0, 1):
        shard = TensorParallelShard(rank, 2)
        loaded = _load(draft_dir, cfg, monkeypatch, shard)
        expected = _rank_read_bytes(loaded)
        planned = (
            planned_cfg.exl3_payload_bytes(cfg.raw["vocab_size"], shard)
            + sentinel_bytes
            + planned_cfg.context_kv_bytes(shard)
            + context_sentinel_bytes
        )
        assert planned == expected
        if rank == 0:
            assert _shard_aware_draft_bytes(checkpoint) == expected


@pytest.mark.parametrize(
    "shard",
    (None, TensorParallelShard(0, 2)),
    ids=("whole", "tp2-rank0"),
)
def test_exl3_draft_rejects_config_bitrate_mismatch(tmp_path, monkeypatch, shard):
    cfg = _exl3_config_from_sidecar(bits=4)
    _write_draft(tmp_path, cfg)

    with pytest.raises(ValueError, match="bitrate"):
        _load(tmp_path, cfg, monkeypatch, shard)


def test_exl3_draft_tp2_heterogeneous_bitrates_match_planner(tmp_path, monkeypatch):
    rates = (3, 2, 2.5, 3.5, 4, 2, 3, 4)
    bitrates = dict(zip(_exl3_prefixes(_draft_config()), rates, strict=True))
    cfg = _exl3_config_from_sidecar(bits=4, tensor_bits=bitrates)
    _write_draft(tmp_path, cfg, bits=bitrates)

    for shard in (None, TensorParallelShard(0, 2), TensorParallelShard(1, 2)):
        loaded = _load(tmp_path, cfg, monkeypatch, shard)
        planned = cfg.exl3_payload_bytes(
            cfg.raw["vocab_size"], shard, sentinel_bytes=8
        ) + cfg.context_kv_bytes(shard, sentinel_bytes=8)
        assert planned == _rank_read_bytes(loaded)


def test_exl3_draft_tp2_validates_padded_checkpoint_width(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    raw = dict(_draft_config().raw)
    raw["hidden_size"] = 400
    cfg = DraftConfig(raw=raw, weights_format="exl3")
    tensors = _write_draft(tmp_path, cfg)

    valid = _load(tmp_path, cfg, monkeypatch, TensorParallelShard(1, 2))
    assert valid.fc.out_features == 256

    tensors["fc.trellis"] = torch.zeros((25, 24, 48), dtype=torch.int16)
    tensors["fc.svh"] = torch.zeros((384,), dtype=torch.float16)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="out_features"):
        _load(tmp_path, cfg, monkeypatch, TensorParallelShard(1, 2))


def test_exl3_planner_validates_legacy_bitrate_override(tmp_path, monkeypatch):
    cfg = _draft_config()
    _write_draft(tmp_path, cfg)
    loaded = _load(tmp_path, cfg, monkeypatch)
    expected = _rank_read_bytes(loaded)
    planned = cfg.exl3_payload_bytes(cfg.raw["vocab_size"], sentinel_bytes=8)
    assert planned == expected
    assert cfg.exl3_payload_bytes(
        cfg.raw["vocab_size"], bits=3.0, sentinel_bytes=8
    ) == planned
    with pytest.raises(ValueError, match="bitrate override"):
        cfg.exl3_payload_bytes(cfg.raw["vocab_size"], bits=4, sentinel_bytes=8)


def test_exl3_planner_rejects_override_disagreeing_with_tensor_metadata():
    cfg = _exl3_config_from_sidecar(bits=3, tensor_bits={"fc": 4})
    expected = cfg.exl3_projection_bytes(cfg.hidden, cfg.hidden, prefix="fc")
    assert cfg.exl3_projection_bytes(
        cfg.hidden, cfg.hidden, bits=4, prefix="fc"
    ) == expected
    with pytest.raises(ValueError, match="bitrate override"):
        cfg.exl3_projection_bytes(
            cfg.hidden, cfg.hidden, bits=3, prefix="fc"
        )


def test_exl3_planner_validates_prefixless_bitrate_override():
    cfg = _exl3_config_from_sidecar(bits=3)
    expected = cfg.exl3_projection_bytes(cfg.hidden, cfg.hidden)
    assert cfg.exl3_projection_bytes(
        cfg.hidden, cfg.hidden, bits=3
    ) == expected
    with pytest.raises(ValueError, match="global bitrate"):
        cfg.exl3_projection_bytes(cfg.hidden, cfg.hidden, bits=4)


def test_exl3_draft_tp2_accepts_one_element_mul1(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3_MUL1_SENTINEL
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _inspect_embedded_draft_accounting,
    )

    cfg = _draft_config()
    draft_dir = tmp_path / "assistant"
    tensors = _write_draft(draft_dir, cfg)
    tensors["fc.mul1"] = torch.tensor([EXL3_MUL1_SENTINEL], dtype=torch.int64)
    save_file(tensors, str(draft_dir / "model.safetensors"))
    monkeypatch.setattr(
        DraftConfig,
        "load",
        staticmethod(lambda _snapshot, _target_config: cfg),
    )
    target = SimpleNamespace(vocabulary=cfg.raw["vocab_size"])
    assert _inspect_embedded_draft_accounting(tmp_path, target)[0] > 0
    for shard in (None, TensorParallelShard(0, 2), TensorParallelShard(1, 2)):
        loaded = _load(draft_dir, cfg, monkeypatch, shard)
        assert loaded.fc.trellis.shape[0] * 16 == cfg.hidden


@pytest.mark.parametrize(
    "shard",
    (None, TensorParallelShard(0, 1)),
    ids=("whole", "tp1"),
)
def test_exl3_draft_ignores_unrelated_int4_group_size(tmp_path, monkeypatch, shard):
    raw = dict(_draft_config().raw)
    raw["quantization_config"] = {
        **raw["quantization_config"],
        "group_size": 0,
    }
    cfg = DraftConfig(raw=raw, weights_format="exl3")
    _write_draft(tmp_path, cfg)

    loaded = _load(tmp_path, cfg, monkeypatch, shard)
    assert loaded.fc.bits == 3
