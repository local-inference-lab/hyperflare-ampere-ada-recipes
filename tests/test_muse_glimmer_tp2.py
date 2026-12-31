# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for local two-rank Muse Glimmer EXL3 preparation."""

from __future__ import annotations

import os

import pytest

from ignition.errors import UsageError

from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import (
    AttentionGeometry,
    ModelConfig,
)


def test_tensor_parallel_partitions_and_replicated_kv_heads():
    """Cover the carried parallel.py substrate, not the later recipe partition code."""
    first = TensorParallelShard(0, 2)
    second = TensorParallelShard(1, 2)
    assert first.partition(4096, alignment=128) == (0, 2048)
    assert second.partition(4096, alignment=128) == (2048, 4096)
    assert first.fused_partitions((256, 512), alignment=128) == ((0, 128), (256, 512))
    assert second.fused_partitions((256, 512), alignment=128) == ((128, 256), (512, 768))
    assert first.replicated_partition(2) == (0, 1)
    assert second.replicated_partition(2) == (1, 2)
    assert first.replicated_partition(1) == (0, 1)
    assert second.replicated_partition(1) == (0, 1)


def test_attention_local_heads_and_padded_vocabulary_partition():
    geometry = AttentionGeometry(
        heads=32,
        kv_heads=2,
        key_dim=128,
        value_dim=128,
        rotary_dim=128,
        theta=500000.0,
        window=2048,
    )
    assert geometry.local(None) == (32, 2)
    assert geometry.local(TensorParallelShard(0, 1)) == (32, 2)
    assert geometry.local(TensorParallelShard(0, 2)) == (16, 1)
    assert geometry.local(TensorParallelShard(1, 2)) == (16, 1)

    config = ModelConfig(
        text={"vocab_size": 202048},
        quantization={"quant_method": "exl3"},
        weights_format="exl3",
    )
    first = config.vocabulary_partition(TensorParallelShard(0, 2))
    second = config.vocabulary_partition(TensorParallelShard(1, 2))
    assert first == (0, 101120, 101120)
    assert second == (101120, 202048, 101120)
    assert first[2] + second[2] == 202240

    dense = ModelConfig(
        text={"vocab_size": 202048},
        quantization={"quant_method": "modelopt"},
        weights_format="nvfp4",
    )
    assert dense.vocabulary_partition(TensorParallelShard(0, 2)) == (0, 101056, 101056)
    assert dense.vocabulary_partition(TensorParallelShard(1, 2)) == (101056, 202048, 101056)


def _tiny_config():
    return ModelConfig(
        text={
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 1,
            "vocab_size": 260,
            "sliding_window": 2048,
            "layer_types": ["full_attention"],
            "layer_rope_theta": [0],
        },
        quantization={"quant_method": "exl3", "codebook": "mul1"},
        weights_format="exl3",
    )


def _projection_tensors(prefix, *, k, n, bits=3):
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3_MUL1_SENTINEL

    generator = torch.Generator().manual_seed(17)
    return {
        f"{prefix}.trellis": torch.randint(
            -100, 100, (k // 16, n // 16, bits * 16), dtype=torch.int16, generator=generator
        ),
        f"{prefix}.suh": torch.arange(k, dtype=torch.float16) / 100,
        f"{prefix}.svh": torch.arange(n, dtype=torch.float16) / 100,
        f"{prefix}.mul1": torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64),
    }


def _write_cpu_fixture(tmp_path, *, row_embedding=False):
    import torch
    from safetensors.torch import save_file
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    tmp_path.mkdir(parents=True, exist_ok=True)
    tensors = _projection_tensors("proj", k=512, n=256)
    tensors.update(_projection_tensors("lm_head", k=256, n=384, bits=5))
    base = "model.language_model.layers.0"
    for name, k, n in (
        ("self_attn.q_proj", 256, 512),
        ("self_attn.k_proj", 256, 256),
        ("self_attn.v_proj", 256, 256),
        ("self_attn.gate_proj", 256, 512),
        ("self_attn.o_proj", 512, 256),
        ("mlp.gate_proj", 256, 512),
        ("mlp.up_proj", 256, 512),
        ("mlp.down_proj", 512, 256),
    ):
        tensors.update(_projection_tensors(f"{base}.{name}", k=k, n=n))
    for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
        tensors[f"{base}.{name}_layernorm.weight"] = torch.ones((256,), dtype=torch.bfloat16)
    tensors["model.language_model.norm.weight"] = torch.ones((256,), dtype=torch.bfloat16)
    if row_embedding:
        tensors["model.language_model.embed_tokens.trellis"] = torch.zeros((260, 65), dtype=torch.int16)
        tensors["model.language_model.embed_tokens.signs"] = torch.ones((1, 256), dtype=torch.float16)
        tensors["model.language_model.embed_tokens.mul1"] = torch.tensor(
            0x83DCD12D, dtype=torch.int64
        )
    else:
        tensors["model.language_model.embed_tokens.weight"] = torch.arange(
            260 * 256, dtype=torch.float32
        ).reshape(260, 256).to(torch.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return inspect_indexed_checkpoint(tmp_path)


def test_exl3_loader_reassembles_output_and_input_shards_bitwise(tmp_path):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )

    manifest = _write_cpu_fixture(tmp_path)
    with _CheckpointReader(manifest) as reader:
        loader = GlimmerLoader(reader, torch.device("cpu"))
        full = loader.load_exl3_linear("lm_head", expected_in=256, expected_out=384)
        first = loader.load_exl3_linear(
            "lm_head", expected_in=256, expected_out=None, rows=(0, 256), padded_rows=True
        )
        second = loader.load_exl3_linear(
            "lm_head", expected_in=256, expected_out=None, rows=(256, 512), padded_rows=True
        )
        assert torch.equal(first.suh, full.suh) and torch.equal(second.suh, full.suh)
        assert torch.equal(
            torch.cat((first.trellis, second.trellis), dim=1)[:, : full.trellis.shape[1]],
            full.trellis,
        )
        assert torch.equal(
            torch.cat((first.svh, second.svh))[: full.svh.numel()], full.svh
        )
        assert torch.count_nonzero(second.trellis[:, 8:]) == 0
        assert torch.count_nonzero(second.svh[128:]) == 0

        full_columns = loader.load_exl3_linear("proj", expected_in=512, expected_out=256)
        first_columns = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=256, columns=(0, 256)
        )
        second_columns = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=256, columns=(256, 512)
        )
        assert torch.equal(torch.cat((first_columns.trellis, second_columns.trellis)), full_columns.trellis)
        assert torch.equal(torch.cat((first_columns.suh, second_columns.suh)), full_columns.suh)
        assert torch.equal(first_columns.svh, full_columns.svh)
        assert torch.equal(second_columns.svh, full_columns.svh)


def test_exl3_loader_rejects_misalignment_and_row_embedding_tp2(tmp_path):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )

    manifest = _write_cpu_fixture(tmp_path)
    with _CheckpointReader(manifest) as reader:
        loader = GlimmerLoader(reader, torch.device("cpu"))
        with pytest.raises(ValueError, match="128-aligned"):
            loader.load_exl3_linear("proj", expected_in=512, expected_out=256, rows=(0, 127))
        with pytest.raises(ValueError, match="128-aligned"):
            loader.load_exl3_linear("proj", expected_in=512, expected_out=256, columns=(0, 127))

    row_manifest = _write_cpu_fixture(tmp_path / "row", row_embedding=True)
    with _CheckpointReader(row_manifest) as reader:
        loader = GlimmerLoader(reader, torch.device("cpu"))
        with pytest.raises(ValueError, match="TP=1 only"):
            loader.load_exl3_embedding(_tiny_config(), TensorParallelShard(0, 2))


def test_exl3_embedding_column_shards_match_checkpoint(tmp_path):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )

    manifest = _write_cpu_fixture(tmp_path)
    with _CheckpointReader(manifest) as reader:
        loader = GlimmerLoader(reader, torch.device("cpu"))
        source = reader.get("model.language_model.embed_tokens.weight")
        first = loader.load_exl3_embedding(_tiny_config(), TensorParallelShard(0, 2))
        second = loader.load_exl3_embedding(_tiny_config(), TensorParallelShard(1, 2))
        assert torch.equal(first, source[:, :128])
        assert torch.equal(second, source[:, 128:])
        with_metadata = loader.load_exl3_embedding(
            _tiny_config(), TensorParallelShard(0, 2), return_metadata=True
        )
        assert with_metadata[1] is None and with_metadata[2] == 0
        assert torch.equal(with_metadata[0], source[:, :128])


def test_exl3_layer_shards_reassemble_every_projection(tmp_path):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )

    manifest = _write_cpu_fixture(tmp_path)
    config = _tiny_config()
    with _CheckpointReader(manifest) as reader:
        loader = GlimmerLoader(reader, torch.device("cpu"))
        full = loader.load_exl3_layer(0, config)
        first = loader.load_exl3_layer(0, config, TensorParallelShard(0, 2))
        second = loader.load_exl3_layer(0, config, TensorParallelShard(1, 2))
        for index in range(4):
            assert torch.equal(
                torch.cat((first.qkv[index].trellis, second.qkv[index].trellis), dim=1),
                full.qkv[index].trellis,
            )
            assert torch.equal(first.qkv[index].suh, full.qkv[index].suh)
            assert torch.equal(second.qkv[index].suh, full.qkv[index].suh)
            assert torch.equal(
                torch.cat((first.qkv[index].svh, second.qkv[index].svh)),
                full.qkv[index].svh,
            )
        for index in range(2):
            assert torch.equal(
                torch.cat((first.mlp_gate_up[index].trellis, second.mlp_gate_up[index].trellis), dim=1),
                full.mlp_gate_up[index].trellis,
            )
            assert torch.equal(
                torch.cat((first.mlp_gate_up[index].svh, second.mlp_gate_up[index].svh)),
                full.mlp_gate_up[index].svh,
            )
        for full_part, first_part, second_part in (
            (full.output, first.output, second.output),
            (full.mlp_down, first.mlp_down, second.mlp_down),
        ):
            assert torch.equal(
                torch.cat((first_part.trellis, second_part.trellis), dim=0), full_part.trellis
            )
            assert torch.equal(torch.cat((first_part.suh, second_part.suh)), full_part.suh)
            assert torch.equal(first_part.svh, full_part.svh)
            assert torch.equal(second_part.svh, full_part.svh)
        for name in ("input_norm", "post_attention_norm", "pre_feedforward_norm", "post_feedforward_norm"):
            assert torch.equal(getattr(first, name), getattr(full, name))
            assert torch.equal(getattr(second, name), getattr(full, name))


def test_forward_scratch_uses_local_heads_intermediate_and_vocabulary():
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.attention import AttentionScratch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder import Scratch

    config = _tiny_config()
    shard = TensorParallelShard(0, 2)
    attention = AttentionScratch.allocate(
        config,
        2,
        torch.device("cpu"),
        shard=shard,
        fused=False,
        include_window=False,
    )
    assert tuple(attention.q_slice.shape) == (2, 256)
    assert tuple(attention.k_slice.shape) == (2, 128)
    assert tuple(attention.v_slice.shape) == (2, 128)
    assert tuple(attention.gate_slice.shape) == (2, 256)
    assert tuple(attention.q_normed.shape) == (2, 2, 128)
    assert tuple(attention.attended.shape) == (2, 2, 128)
    assert tuple(attention.gated.shape) == (2, 256)
    assert tuple(attention.partial.shape) == (2, 256)

    scratch = Scratch.allocate(
        config,
        2,
        2,
        torch.device("cpu"),
        shard=shard,
        fused=False,
        include_window=False,
        exl3=True,
    )
    assert tuple(scratch.embedding_local.shape) == (2, 128)
    assert tuple(scratch.mlp_gate.shape) == (2, 256)
    assert tuple(scratch.mlp_up.shape) == (2, 256)
    assert tuple(scratch.mlp_act.shape) == (2, 256)
    assert tuple(scratch.mlp_partial.shape) == (2, 256)
    assert tuple(scratch.logits_local.shape) == (2, 256)
    assert tuple(scratch.logits_padded.shape) == (2, 512)


def test_softcapped_head_gathers_local_vocabulary_shards(monkeypatch):
    import torch
    import hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder as decoder_module

    class FakeGather:
        def __init__(self, source, output, **kwargs):
            self.source = source
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, source, output=None):
            target = self.output if output is None else output
            target.copy_(torch.cat((source, source + 1), dim=1))
            return target

    class FakeHead:
        out_features = 256

        def __call__(self, hidden, output=None):
            output.copy_(torch.arange(256, dtype=torch.bfloat16).unsqueeze(0).expand(hidden.shape[0], 256))
            return output

    monkeypatch.setattr(decoder_module, "PreparedAllGather", FakeGather)
    rows, vocab = 2, 260
    output = torch.zeros((rows, vocab), dtype=torch.bfloat16)
    padded = torch.zeros((rows, 512), dtype=torch.bfloat16)
    local = torch.zeros((rows, 256), dtype=torch.bfloat16)
    projection = decoder_module.SoftcappedHeadProjection(
        FakeHead(),
        output,
        output_multiplier=0.5,
        softcap=30.0,
        hidden_buffer=torch.zeros((rows, 16), dtype=torch.bfloat16),
        padded_buffer=padded,
        local_buffer=local,
        shard=TensorParallelShard(0, 2),
        runtime=object(),
        coordinator=object(),
        session=object(),
    )
    result = projection(torch.zeros((rows, 16), dtype=torch.bfloat16))
    assert tuple(result.shape) == (rows, vocab)
    gathered = torch.cat(
        (
            torch.arange(256, dtype=torch.bfloat16),
            torch.arange(256, dtype=torch.bfloat16) + 1,
        )
    )[:vocab]
    expected = torch.tanh(gathered.float() * (0.5 / 30.0)) * 30.0
    torch.testing.assert_close(result[0].float(), expected.to(torch.bfloat16).float())


def test_feedforward_reduces_down_projection_partial(monkeypatch):
    import torch
    from types import SimpleNamespace
    import hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder as decoder_module

    class FakeProjection:
        def __init__(self, output, value):
            self.output = output
            self.value = value

        def __call__(self, source, output=None):
            target = self.output if output is None else output
            if self.value == 3:
                target.copy_(source * self.value)
            else:
                target.copy_(torch.full_like(target, self.value))
            return target

    class FakeReduce:
        def __init__(self, source, output, **kwargs):
            self.source = source
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, source, output=None):
            target = self.output if output is None else output
            target.copy_(source * 2)
            return target

    def fake_resolve(weight, *, output, **kwargs):
        return FakeProjection(output, weight.value)

    monkeypatch.setattr(decoder_module, "resolve_linear", fake_resolve)
    monkeypatch.setattr(decoder_module, "PreparedAllReduce", FakeReduce)
    config = _tiny_config()
    scratch = decoder_module.Scratch.allocate(
        config,
        2,
        2,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 2),
        fused=False,
        include_window=False,
        exl3=True,
    )
    weights = SimpleNamespace(
        mlp_gate_up=(SimpleNamespace(value=1), SimpleNamespace(value=2)),
        mlp_down=SimpleNamespace(value=3),
    )
    feedforward = decoder_module.PreparedFeedForward(
        weights,
        scratch,
        shard=TensorParallelShard(0, 2),
        runtime=object(),
        coordinator=object(),
        session=None,
    )
    result = feedforward(torch.zeros((2, 256), dtype=torch.bfloat16))
    expected = torch.nn.functional.silu(torch.ones((2, 256), dtype=torch.bfloat16).float()) * 2 * 3 * 2
    torch.testing.assert_close(result.float(), expected.to(torch.bfloat16).float())


def test_kv_page_geometry_uses_local_heads():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.pool import page_bytes, page_specs

    config = _tiny_config()
    shard = TensorParallelShard(0, 2)
    assert page_bytes(config, kv_dtype="fp8") == 65536
    assert page_bytes(config, kv_dtype="fp8", shard=shard) == 32768
    assert [shape for _, shape in page_specs(config, kv_dtype="fp8", shard=shard)] == [(16384,), (16384,)]


def test_embedding_gather_capacity_covers_full_prefill(monkeypatch):
    import hyperflare_ampere_ada_recipes.recipes.muse_glimmer.bootstrap as bootstrap_module

    tokens = 1024
    calls = {"all_reduce": [], "dma_all_reduce": [], "all_gather": []}

    def fake_creator(name):
        def create(group, device, **kwargs):
            calls[name].append(kwargs)
            return name

        return create

    creator_names = {
        "create_all_reduce_runtime": "all_reduce",
        "create_dma_all_reduce_runtime": "dma_all_reduce",
        "create_all_gather_runtime": "all_gather",
    }
    for creator_name, name in creator_names.items():
        monkeypatch.setattr(bootstrap_module, creator_name, fake_creator(name))

    runtimes = bootstrap_module._create_tp2_collectives(
        object(),
        object(),
        tokens=tokens,
        slots=512,
        hidden_size=6656,
        local_vocab=101120,
        world_size=2,
        ipc=None,
    )

    assert runtimes == (
        "all_reduce",
        "dma_all_reduce",
        "all_gather",
        "all_gather",
    )
    embedding_rows = calls["all_gather"][1]["max_rows"]
    assert embedding_rows == tokens
    assert embedding_rows > 128


def test_preparation_config_preserves_positional_draft_snapshot():
    from dataclasses import replace
    from pathlib import Path
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE

    parameters = replace(RECIPE.parameters, speculation=None)
    config = PreparationConfig(
        parameters, 262144, 1 << 32, 1 << 32, False, None, None, (0,), Path("draft")
    )
    assert config.draft_snapshot == Path("draft")
    assert config.hosts is None


def test_preparation_config_accepts_only_distinct_local_tp2_devices():
    from dataclasses import replace
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE

    parameters = replace(RECIPE.parameters, speculation=None)
    config = PreparationConfig(devices=(0, 1), parameters=parameters)
    assert config.devices == (0, 1)
    PreparationConfig(devices=(0,), parameters=parameters)
    with pytest.raises(ValueError, match="distinct"):
        PreparationConfig(devices=(0, 0), parameters=parameters)
    with pytest.raises(ValueError, match="one GPU or two"):
        PreparationConfig(devices=(0, 1, 2), parameters=parameters)
    with pytest.raises(UsageError, match="two-host TP2 is not supported by this recipe"):
        PreparationConfig(devices=(0, 1), hosts=("host-a", "host-b"), parameters=parameters)


def test_recipe_tp2_validation_hooks_and_costs():
    from dataclasses import replace
    from ignition.declaration import RankCosts
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE

    exl3, nvfp4 = RECIPE.checkpoints[2], RECIPE.checkpoints[1]
    plain_parameters = replace(RECIPE.parameters, speculation=None)

    def context(checkpoint, world_size, parameters):
        return ParameterContext(
            recipe=RECIPE,
            checkpoint=checkpoint,
            root=parameters,
            defaults=RECIPE.parameters,
            world_size=world_size,
        )

    plain_parameters.validate(context(exl3, 2, plain_parameters))
    with pytest.raises(UsageError, match="TP=1 or TP=2"):
        plain_parameters.validate(context(exl3, 3, plain_parameters))
    with pytest.raises(UsageError, match="TP=1 only"):
        plain_parameters.validate(context(nvfp4, 2, plain_parameters))
    RECIPE.parameters.validate(context(exl3, 2, RECIPE.parameters))

    assert RECIPE.checkpoint_tensor_parallel(exl3) == (1, 2)
    assert RECIPE.checkpoint_tensor_parallel(nvfp4) == (1,)
    plain = RECIPE.costs(2, None, exl3)
    assert plain == RankCosts(40 << 20, 851_968, 5 << 30)
    fp8 = RECIPE.parameters.kv_cache_dtype.adjust_rank_costs(
        plain, context(exl3, 2, plain_parameters)
    )
    assert (fp8.state_row_bytes, fp8.page_bytes, fp8.graph_bytes) == (
        20 << 20,
        425_984,
        5 << 30,
    )
    speculative = RECIPE.costs(2, RECIPE.parameters.speculation, exl3)
    assert speculative == RankCosts(50 << 20, 851_968, 5 << 30)


def test_adjust_weights_bytes_docstring_matches_tp2_planning():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        MuseGlimmerParameters,
    )

    doc = MuseGlimmerParameters.adjust_weights_bytes.__doc__
    assert "Bootstrap forwards a TP2 draft shard" in doc
    assert "TP2 planning accepts speculation" in doc
    assert "two-host TP2 remains rejected" in doc
    assert "requires INT4 or EXL3 draft weights" in doc
    assert "BF16 and NVFP4" in doc


def _write_minimal_exl3_config(directory):
    import json

    directory.mkdir(parents=True, exist_ok=True)
    text = {
        "model_type": "muse_glimmer_text",
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 52,
        "vocab_size": 202048,
        "sliding_window": 2048,
        "hidden_activation": "silu",
        "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
        "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
        "rms_norm_eps": 1e-6,
        "post_norm_eps": 1e-6,
        "qk_scale_factor": 1.0,
        "output_multiplier": 1.0,
        "final_logit_softcapping": 30.0,
    }
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": text,
                "quantization_config": {
                    "quant_method": "exl3",
                    "codebook": "mul1",
                    "bits": 3,
                    "head_bits": 6,
                },
            }
        ),
        encoding="utf-8",
    )


def _write_head_bitrate_sidecar(directory, bits):
    import json

    (directory / "quantization_config.json").write_text(
        json.dumps(
            {"tensor_storage": {"lm_head": {"bits_per_weight": bits}}}
        ),
        encoding="utf-8",
    )


def _tp2_parameter_context(checkpoint, parameters):
    from ignition.parameters import ParameterContext
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE

    return ParameterContext(
        recipe=RECIPE,
        checkpoint=checkpoint,
        root=parameters,
        defaults=RECIPE.parameters,
        world_size=2,
    )


def test_inspected_exl3_checkpoint_without_exl3_names_is_tp2(tmp_path):
    """Inspect the declared INT4 checkpoint as EXL3 without relying on names."""
    from dataclasses import replace
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        RECIPE,
        EXL3Checkpoint,
        _is_exl3_checkpoint,
    )

    _write_minimal_exl3_config(tmp_path)
    inspected = RECIPE.inspect_replacement(tmp_path, RECIPE.checkpoints[0])
    assert isinstance(inspected, EXL3Checkpoint)
    assert "exl3" not in inspected.alias.lower()
    assert "exl3" not in inspected.repository.lower()
    assert _is_exl3_checkpoint(inspected) is True

    plain_parameters = replace(RECIPE.parameters, speculation=None)
    plain_parameters.validate(_tp2_parameter_context(inspected, plain_parameters))
    assert RECIPE.checkpoint_tensor_parallel(inspected) == (1, 2)

    nvfp4 = replace(RECIPE.checkpoints[1], repository="unregistered-checkpoint")
    assert _is_exl3_checkpoint(nvfp4) is False
    with pytest.raises(UsageError, match="TP=1 only"):
        plain_parameters.validate(_tp2_parameter_context(nvfp4, plain_parameters))


def test_exl3_tp2_allowance_uses_sidecar_head_bitrate(tmp_path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import recipe as recipe_module
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    assert _exl3_tp2_replicated_weight_bytes(5) == 4_433_858
    assert _exl3_tp2_replicated_weight_bytes(6) == 4_487_106

    registered = recipe_module.RECIPE.checkpoints[2]
    assert recipe_module.RECIPE.parameters.adjust_weights_bytes(
        1000, _tp2_parameter_context(
            registered,
            recipe_module.replace(recipe_module.RECIPE.parameters, speculation=None),
        )
    ) == (1000 + 4_433_858)

    _write_minimal_exl3_config(tmp_path)
    _write_head_bitrate_sidecar(tmp_path, 5)
    inspected = recipe_module.RECIPE.inspect_replacement(
        tmp_path, recipe_module.RECIPE.checkpoints[0]
    )
    assert inspected.head_bits == 5
    assert recipe_module.RECIPE.parameters.adjust_weights_bytes(
        1000, _tp2_parameter_context(
            inspected,
            recipe_module.replace(recipe_module.RECIPE.parameters, speculation=None),
        )
    ) == (1000 + 4_433_858)


def test_exl3_tp2_allowance_defaults_to_worst_case_without_metadata(tmp_path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import recipe as recipe_module
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _exl3_tp2_replicated_weight_bytes,
    )

    assert _exl3_tp2_replicated_weight_bytes(None) == 4_487_106
    _write_minimal_exl3_config(tmp_path)
    inspected = recipe_module.RECIPE.inspect_replacement(
        tmp_path, recipe_module.RECIPE.checkpoints[0]
    )
    assert inspected.head_bits == 6
    assert recipe_module.RECIPE.parameters.adjust_weights_bytes(
        1000, _tp2_parameter_context(
            inspected,
            recipe_module.replace(recipe_module.RECIPE.parameters, speculation=None),
        )
    ) == (1000 + 4_487_106)


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(-1.0, id="negative"),
        pytest.param(0.0, id="zero"),
        pytest.param(7.0, id="above-dense-range"),
        pytest.param(4.25, id="unsupported-fraction"),
    ],
)
def test_exl3_invalid_sidecar_head_bitrate_uses_worst_case(tmp_path, bits):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import recipe as recipe_module

    _write_minimal_exl3_config(tmp_path)
    _write_head_bitrate_sidecar(tmp_path, bits)
    inspected = recipe_module.RECIPE.inspect_replacement(
        tmp_path, recipe_module.RECIPE.checkpoints[0]
    )
    assert inspected.head_bits == 6
    assert recipe_module.RECIPE.parameters.adjust_weights_bytes(
        1000, _tp2_parameter_context(
            inspected,
            recipe_module.replace(recipe_module.RECIPE.parameters, speculation=None),
        )
    ) == (1000 + 4_487_106)


def test_tp2_planning_prepare_group_and_usage():
    from dataclasses import replace
    from types import SimpleNamespace
    from ignition import planning
    from ignition.declaration import RankUsage
    import hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe as recipe_module
    import ignition.preparation.rank_group as rank_group

    def gpu(index):
        return planning.Gpu(
            index=index,
            name=f"Synthetic {index}",
            uuid=f"GPU-{index}",
            total_bytes=24 << 30,
            free_bytes=int(23.5 * (1 << 30)),
            capability=(8, 6),
        )

    parameters = replace(recipe_module.RECIPE.parameters, speculation=None)
    plan = planning.fit(
        recipe_module.RECIPE,
        recipe_module.RECIPE.checkpoints[2],
        (gpu(2), gpu(3)),
        parameters=parameters,
    )
    assert plan.fits and plan.world_size == 2
    assert plan.costs.state_row_bytes == 20 << 20
    assert plan.costs.page_bytes == 425_984

    captured = {}

    def fake_prepare_group(snapshot, config, prepare, **kwargs):
        captured.update(snapshot=snapshot, config=config, prepare=prepare, **kwargs)
        return "prepared-group"

    original = rank_group.prepare_group
    rank_group.prepare_group = fake_prepare_group
    try:
        result = recipe_module.prepare(
            "snapshot",
            plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
        )
    finally:
        rank_group.prepare_group = original
    assert result == "prepared-group"
    assert captured["config"].devices == (2, 3)
    assert captured["checkpoint"] is plan.checkpoint
    assert captured["ranks"] is None
    assert captured["prepare"].__name__ == "prepare_rank"

    prepared = SimpleNamespace(
        memory_report={
            "ranks": [
                {"pages": 3, "free_device_bytes": 11},
                {"pages": 5, "free_device_bytes": 13},
            ]
        }
    )
    assert recipe_module.usage(prepared) == (
        RankUsage(3, 11),
        RankUsage(5, 13),
    )


def test_tp2_parameter_resolution_accepts_speculation():
    from argparse import Namespace
    from ignition.cli.serve import resolve_parameters
    from ignition.registry import ResolvedModel
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE

    model = ResolvedModel(RECIPE, RECIPE.checkpoints[2])
    resolved = resolve_parameters(
        model,
        Namespace(tensor_parallel=2, no_mtp=False),
        world_size=2,
        command="export",
    )
    assert resolved.speculation is not None
    resolved_without = resolve_parameters(
        model,
        Namespace(tensor_parallel=2, no_mtp=True),
        world_size=2,
        command="export",
    )
    assert resolved_without.speculation is None
    assert RECIPE.parameters.speculation is not None


def _require_tp2_cuda(required_devices):
    reason = (
        f"set FLARE_RUN_TP_CUDA_TESTS=1 and provide at least {required_devices} "
        "available CUDA device(s)"
    )
    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip(reason)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < required_devices:
        pytest.skip(reason)
    capabilities = ((8, 0), (8, 6), (8, 9))
    if any(
        torch.cuda.get_device_capability(device) not in capabilities
        for device in range(required_devices)
    ):
        pytest.skip("TP2 EXL3 tests require SM80/SM86/SM89")
    return torch


def test_tp2_cuda_requirement_skips_unsupported_devices(monkeypatch):
    import torch

    monkeypatch.setenv("FLARE_RUN_TP_CUDA_TESTS", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    capabilities = {0: (8, 6), 1: (9, 0)}
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: capabilities[device]
    )

    with pytest.raises(pytest.skip.Exception, match="SM80/SM86/SM89"):
        _require_tp2_cuda(2)


def test_exl3_dequant_whole_and_two_shards_match_on_cuda(tmp_path):
    """Compare dequantized whole-versus-shard projections with FP32 GEMMs.

    The test concatenates output-row shards and adds input-column shard results;
    it does not execute prepared projections or collectives. The separate
    two-rank export and `flare run` serving run provide the only collective-parity
    evidence. The tolerance allows dequantization rounding and is not bitwise parity.
    """
    torch = _require_tp2_cuda(1)

    from hyperflare_ampere_ada_recipes.components.exl3 import dequantize_exl3_trellis_to_bf16
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )

    device = torch.device("cuda", 0)
    manifest = _write_cpu_fixture(tmp_path)
    with _CheckpointReader(manifest) as reader:
        loader = GlimmerLoader(reader, device)
        full = loader.load_exl3_linear("proj", expected_in=512, expected_out=256)
        row_first = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=None, rows=(0, 128), padded_rows=True
        )
        row_second = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=None, rows=(128, 256), padded_rows=True
        )
        column_first = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=256, columns=(0, 256)
        )
        column_second = loader.load_exl3_linear(
            "proj", expected_in=512, expected_out=256, columns=(256, 512)
        )
        weights = {
            "full": dequantize_exl3_trellis_to_bf16(full),
            "row_first": dequantize_exl3_trellis_to_bf16(row_first),
            "row_second": dequantize_exl3_trellis_to_bf16(row_second),
            "column_first": dequantize_exl3_trellis_to_bf16(column_first),
            "column_second": dequantize_exl3_trellis_to_bf16(column_second),
        }

    generator = torch.Generator().manual_seed(91)
    source = torch.randn((4, 512), generator=generator, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    ) * 0.01
    whole = source.float() @ weights["full"].float().t()
    output_shards = torch.cat(
        (
            source.float() @ weights["row_first"].float().t(),
            source.float() @ weights["row_second"].float().t(),
        ),
        dim=1,
    )
    input_shards = (
        source[:, :256].float() @ weights["column_first"].float().t()
        + source[:, 256:].float() @ weights["column_second"].float().t()
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(output_shards, whole, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(input_shards, whole, atol=5e-2, rtol=5e-2)


def test_tp2_cuda_reassembles_synthetic_head(tmp_path):
    torch = _require_tp2_cuda(2)
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import (
        GlimmerLoader,
        _CheckpointReader,
    )
    manifest = _write_cpu_fixture(tmp_path)
    with _CheckpointReader(manifest) as reader:
        first_loader = GlimmerLoader(reader, torch.device("cuda", 0))
        second_loader = GlimmerLoader(reader, torch.device("cuda", 1))
        full = first_loader.load_exl3_linear("lm_head", expected_in=256, expected_out=384)
        first = first_loader.load_exl3_linear(
            "lm_head", expected_in=256, expected_out=None, rows=(0, 256), padded_rows=True
        )
        second = second_loader.load_exl3_linear(
            "lm_head", expected_in=256, expected_out=None, rows=(256, 512), padded_rows=True
        )
        assert torch.equal(
            torch.cat((first.trellis.cpu(), second.trellis.cpu()), dim=1)[:, : full.trellis.shape[1]],
            full.trellis.cpu(),
        )
        assert torch.equal(
            torch.cat((first.svh.cpu(), second.svh.cpu()))[: full.svh.numel()],
            full.svh.cpu(),
        )
        assert torch.equal(first.suh.cpu(), full.suh.cpu())
        assert torch.equal(second.suh.cpu(), full.suh.cpu())
        assert torch.count_nonzero(second.trellis[:, 8:].cpu()) == 0
        assert torch.count_nonzero(second.svh[128:].cpu()) == 0


def test_model_weights_tp1_and_tp2_reassemble(monkeypatch, tmp_path):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import ModelWeights

    manifest = _write_cpu_fixture(tmp_path)
    monkeypatch.setattr(ModelConfig, "load", classmethod(lambda cls, path: _tiny_config()))
    full = ModelWeights.load(manifest, torch.device("cpu"))
    first = ModelWeights.load(manifest, torch.device("cpu"), shard=TensorParallelShard(0, 2))
    second = ModelWeights.load(manifest, torch.device("cpu"), shard=TensorParallelShard(1, 2))
    assert torch.equal(torch.cat((first.embedding, second.embedding), dim=1), full.embedding)
    assert torch.equal(
        torch.cat((first.head.trellis, second.head.trellis), dim=1)[:, : full.head.trellis.shape[1]],
        full.head.trellis,
    )
    assert torch.equal(
        torch.cat((first.head.svh, second.head.svh))[: full.head.svh.numel()], full.head.svh
    )
    assert torch.equal(first.head.suh, full.head.suh)
    assert torch.equal(second.head.suh, full.head.suh)
    for full_layer, first_layer, second_layer in zip(full.layers, first.layers, second.layers, strict=True):
        for index in range(4):
            assert torch.equal(
                torch.cat((first_layer.qkv[index].trellis, second_layer.qkv[index].trellis), dim=1),
                full_layer.qkv[index].trellis,
            )
            assert torch.equal(
                torch.cat((first_layer.qkv[index].svh, second_layer.qkv[index].svh)),
                full_layer.qkv[index].svh,
            )
        for index in range(2):
            assert torch.equal(
                torch.cat((first_layer.mlp_gate_up[index].trellis, second_layer.mlp_gate_up[index].trellis), dim=1),
                full_layer.mlp_gate_up[index].trellis,
            )
        for full_part, first_part, second_part in (
            (full_layer.output, first_layer.output, second_layer.output),
            (full_layer.mlp_down, first_layer.mlp_down, second_layer.mlp_down),
        ):
            assert torch.equal(
                torch.cat((first_part.trellis, second_part.trellis), dim=0), full_part.trellis
            )
            assert torch.equal(torch.cat((first_part.suh, second_part.suh)), full_part.suh)
