# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for Muse Glimmer two-rank speculative preparation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_retired_tp2_geometry_helpers_are_absent():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    assert not hasattr(bootstrap, "DraftTP2Geometry")
    assert not hasattr(bootstrap, "_draft_tp2_geometry")
    assert not hasattr(bootstrap, "_embedding_gather_max_rows")


def test_speculative_collective_capacities_cover_rows_and_width_one():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    capacities = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=32,
        round_shapes=((2, 1, 2), (4, 4, 12), (8, 16, 40)),
        block_size=16,
        world_size=2,
    )
    assert (
        capacities.all_reduce_tokens,
        capacities.hidden_gather_rows,
        capacities.vocabulary_gather_rows,
    ) == (128, 128, 120)

    width_one = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=32,
        round_shapes=((128, 1, 128),),
        block_size=16,
        world_size=2,
    )
    assert width_one.draft_rows_max == 0
    assert width_one.vocabulary_gather_rows == 128
    assert width_one.all_reduce_tokens == 2048
    assert width_one.hidden_gather_rows == 2048


def test_speculative_collective_capacities_reject_inconsistent_tokens_override():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    with pytest.raises(ValueError, match="tokens override"):
        bootstrap._speculative_collective_capacities(
            prefill_chunk_size=64,
            slots=32,
            round_shapes=(),
            block_size=None,
            world_size=2,
            tokens=32,
        )
    consistent = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=32,
        round_shapes=(),
        block_size=None,
        world_size=2,
        tokens=64,
    )
    assert consistent.all_reduce_tokens == 64


def test_speculative_collective_capacities_allow_empty_draft_free_tp2():
    from ignition.components.capacity import prefill_capacities
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    capacities = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=32,
        round_shapes=(),
        block_size=None,
        world_size=2,
    )
    assert capacities.all_reduce_tokens == 64
    assert capacities.hidden_gather_rows == max(prefill_capacities(64))
    assert capacities.vocabulary_gather_rows == 64
    assert capacities.draft_rows_max == 0


def test_speculative_collective_capacities_tp1_slots_exceed_prefill():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    capacities = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=128,
        round_shapes=(),
        block_size=None,
        world_size=1,
    )
    assert (
        capacities.all_reduce_tokens,
        capacities.hidden_gather_rows,
        capacities.vocabulary_gather_rows,
        capacities.draft_rows_max,
    ) == (128, 128, 128, 0)


def test_tp2_collectives_record_speculative_capacities_and_tp1_baseline(monkeypatch):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    calls = {"all_reduce": [], "dma_all_reduce": [], "all_gather": []}

    def fake_creator(name):
        def create(group, device, **kwargs):
            calls[name].append(kwargs)
            return name

        return create

    for creator_name, name in {
        "create_all_reduce_runtime": "all_reduce",
        "create_dma_all_reduce_runtime": "dma_all_reduce",
        "create_all_gather_runtime": "all_gather",
    }.items():
        monkeypatch.setattr(bootstrap, creator_name, fake_creator(name))

    shapes = ((2, 1, 2), (4, 4, 12), (8, 16, 40))
    bootstrap._create_tp2_collectives(
        object(),
        object(),
        tokens=64,
        slots=32,
        hidden_size=6656,
        local_vocab=101120,
        world_size=2,
        round_shapes=shapes,
        block_size=16,
        prefill_chunk_size=64,
    )
    reduce_call = calls["all_reduce"][0]
    assert reduce_call["max_tokens"] == 128
    assert reduce_call["hidden_size"] == 6656
    assert calls["dma_all_reduce"][0]["max_tokens"] == 64
    gathers = {call["columns"]: call for call in calls["all_gather"]}
    assert gathers[202240]["max_rows"] == 120
    assert gathers[6656]["max_rows"] == 128

    calls = {"all_reduce": [], "dma_all_reduce": [], "all_gather": []}
    bootstrap._create_tp2_collectives(
        object(),
        object(),
        tokens=64,
        slots=32,
        hidden_size=6656,
        local_vocab=202048,
        world_size=1,
        round_shapes=shapes,
        block_size=16,
        prefill_chunk_size=64,
    )
    assert calls["all_reduce"][0]["max_tokens"] == 64
    assert calls["dma_all_reduce"][0]["max_tokens"] == 64
    assert {call["columns"]: call["max_rows"] for call in calls["all_gather"]} == {
        202048: 64,
        6656: 64,
    }


def test_draft_round_runtime_kwargs_gate_tp1_and_forward_tp2():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    markers = {
        "coordinator": object(),
        "runtime": object(),
        "vocabulary_runtime": object(),
        "embedding_runtime": object(),
    }
    tp1 = bootstrap._draft_round_runtime_kwargs(shard=None, **markers)
    assert all(value is None for value in tp1.values())
    shard = object()
    tp2 = bootstrap._draft_round_runtime_kwargs(shard=shard, **markers)
    assert tp2["shard"] is shard
    assert all(tp2[name] is value for name, value in markers.items())


def test_speculative_capacities_cover_verify_draft_and_context_rows():
    from ignition.components.capacity import prefill_capacities
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap

    shapes = ((2, 3, 7), (4, 5, 20), (1, 2, 3))
    capacities = bootstrap._speculative_collective_capacities(
        prefill_chunk_size=64,
        slots=32,
        round_shapes=shapes,
        block_size=16,
        world_size=2,
    )
    context_rows = max(max(prefill_capacities(64)), max(packed for _, _, packed in shapes))
    assert capacities.hidden_gather_rows >= context_rows
    for batch, width, packed in shapes:
        assert packed <= capacities.all_reduce_tokens
        assert packed <= capacities.hidden_gather_rows
        assert packed <= capacities.vocabulary_gather_rows
        assert batch * 16 <= capacities.all_reduce_tokens
        assert batch * 16 <= capacities.hidden_gather_rows
        assert batch * (width - 1) <= capacities.vocabulary_gather_rows


def test_prepare_rank_forwards_only_tp2_draft_shard(monkeypatch, tmp_path):
    """Exercise loader shard forwarding through normal TP2 configuration."""
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import RECIPE
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    class ReachedDraftLoad(Exception):
        pass

    manifest = SimpleNamespace(metadata_path="target-config", shards=())
    target_config = SimpleNamespace(weights_format="exl3")
    draft_config = SimpleNamespace(weights_format="bf16")
    weights = SimpleNamespace(config=target_config, host_resources=())
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda path: manifest)
    monkeypatch.setattr(
        bootstrap.ModelConfig, "load", classmethod(lambda cls, path: target_config)
    )
    monkeypatch.setattr(
        bootstrap.DraftConfig,
        "load",
        classmethod(lambda cls, path, target: draft_config),
    )
    monkeypatch.setattr(bootstrap.ModelWeights, "load", lambda *args, **kwargs: weights)
    monkeypatch.setattr(bootstrap.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(bootstrap.torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(bootstrap, "require_ampere_or_ada", lambda *args, **kwargs: None)
    load_calls = []

    def fake_draft_load(snapshot, target, device, **kwargs):
        load_calls.append(kwargs)
        raise ReachedDraftLoad

    monkeypatch.setattr(bootstrap.DraftWeights, "load", fake_draft_load)

    for world_size in (1, 2):
        load_calls.clear()
        config = bootstrap.PreparationConfig(
            parameters=RECIPE.parameters,
            devices=tuple(range(world_size)),
            draft_snapshot=tmp_path,
        )
        with pytest.raises(ReachedDraftLoad):
            bootstrap.prepare_rank(tmp_path / "target", config, rank=0)
        assert len(load_calls) == 1
        if world_size == 1:
            assert "shard" not in load_calls[0]
        else:
            assert load_calls[0]["shard"] == TensorParallelShard(0, 2)


def _synthetic_draft_weights():
    config = SimpleNamespace(
        hidden=256,
        intermediate=512,
        heads=2,
        kv_heads=1,
        head_dim=128,
        layers=1,
        window=2048,
        block_size=16,
        conv_taps=2,
        conv_group=16,
        selector_top_k=4,
        selector_rank=16,
        eps=1e-5,
        rope_theta=500000.0,
        target_layer_ids=(0,),
        mask_token_id=201818,
    )
    layer = SimpleNamespace(
        qkv=object(),
        o_proj=object(),
        mlp_gate_up=object(),
        mlp_down=object(),
        attention_conv=SimpleNamespace(kernel_projection=object(), base_kernel=object()),
        mlp_conv=SimpleNamespace(kernel_projection=object(), base_kernel=object()),
        k_proj=object(),
        v_proj=object(),
        k_norm=object(),
        input_layernorm=object(),
        post_attention_layernorm=object(),
    )
    return SimpleNamespace(
        config=config,
        fc=object(),
        hidden_norm=object(),
        norm=object(),
        selector=SimpleNamespace(
            hidden_projection=object(),
            predecessor_codebook=object(),
            successor_codebook=object(),
        ),
        layers=(layer,),
        context_kv=object(),
    )


def test_dflash_objects_have_optional_tp2_runtime_fields(monkeypatch):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import dflash

    weights = _synthetic_draft_weights()
    pool = SimpleNamespace(
        draft_kv_dtype=torch.bfloat16,
        draft_cache=lambda layer, kind: torch.zeros((1,), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(dflash, "_resolve_draft_linear", lambda weight, **kwargs: object())
    monkeypatch.setattr(dflash, "_resolve_draft_dense", lambda weight: object())
    monkeypatch.setattr(
        dflash, "FlashInferFA2PagedAttention", lambda **kwargs: SimpleNamespace(kwargs=kwargs)
    )
    device = torch.device("cpu")
    context_args = dict(max_tokens=2, device=device)
    draft_args = dict(
        batch=1,
        width=2,
        valid_vocabulary=512,
        device=device,
    )
    context = dflash.PreparedContext(weights, pool, **context_args)
    draft = dflash.PreparedDraft(
        weights,
        torch.zeros((512, 256), dtype=torch.bfloat16),
        SimpleNamespace(out_features=512),
        pool,
        object(),
        **draft_args,
    )
    round_context = dflash.DFlashRoundContext(
        weights=object(),
        draft_weights=weights,
        pool=pool,
        requests=object(),
        inputs=object(),
        completion=object(),
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        rng=object(),
        draft_offset=torch.zeros((1,), dtype=torch.int64),
        draft_generation=torch.zeros((1,), dtype=torch.int64),
        fa2_workspace=object(),
        locks=None,
        session=None,
    )
    fields = ("shard", "coordinator", "runtime", "vocabulary_runtime", "embedding_runtime")
    for obj in (context, draft, round_context):
        assert all(getattr(obj, field) is None for field in fields)

    markers = {field: object() for field in fields}
    marked_context = dflash.PreparedContext(weights, pool, **context_args, **markers)
    marked_draft = dflash.PreparedDraft(
        weights,
        torch.zeros((512, 256), dtype=torch.bfloat16),
        SimpleNamespace(out_features=512),
        pool,
        object(),
        **draft_args,
        **markers,
    )
    marked_round_context = dflash.DFlashRoundContext(
        weights=object(),
        draft_weights=weights,
        pool=pool,
        requests=object(),
        inputs=object(),
        completion=object(),
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        rng=object(),
        draft_offset=torch.zeros((1,), dtype=torch.int64),
        draft_generation=torch.zeros((1,), dtype=torch.int64),
        fa2_workspace=object(),
        locks=None,
        session=None,
        **markers,
    )
    for obj in (marked_context, marked_draft, marked_round_context):
        assert all(getattr(obj, field) is markers[field] for field in fields)


def test_round_forwards_optional_runtime_fields_to_draft(monkeypatch):
    import torch
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import dflash

    weights = _synthetic_draft_weights()
    pool = SimpleNamespace(
        draft_kv_dtype=torch.bfloat16,
        draft_cache=lambda layer, kind: torch.zeros((1,), dtype=torch.bfloat16),
    )
    fields = ("shard", "coordinator", "runtime", "vocabulary_runtime", "embedding_runtime")
    markers = {field: object() for field in fields}
    requests = SimpleNamespace(vocab_size=512, capacity=4)
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros((1,), dtype=torch.int64),
        row_generations=torch.zeros((1,), dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int64),
        query_lengths=torch.tensor([2], dtype=torch.int32),
        page_tables=torch.zeros((1, 2), dtype=torch.int64),
    )
    ctx = dflash.DFlashRoundContext(
        weights=SimpleNamespace(embedding=torch.zeros((512, 256), dtype=torch.bfloat16)),
        draft_weights=weights,
        pool=pool,
        requests=requests,
        inputs=inputs,
        completion=object(),
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        rng=object(),
        draft_offset=torch.zeros((1,), dtype=torch.int64),
        draft_generation=torch.zeros((1,), dtype=torch.int64),
        fa2_workspace=object(),
        locks=None,
        session=None,
        **markers,
    )
    captured = {}

    class FakeDraft:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    class FakeDistributions:
        @staticmethod
        def scratch_layout(*args):
            return {}

        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

    class FakeVerify:
        def __init__(self, *args, **kwargs):
            self.output = object()

        def prepare(self):
            pass

    class FakeCommit:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            pass

    monkeypatch.setattr(dflash, "PreparedDraft", FakeDraft)
    monkeypatch.setattr(dflash, "PreparedSpeculativeDistributions", FakeDistributions)
    monkeypatch.setattr(dflash, "PreparedSparseDraftVerification", FakeVerify)
    monkeypatch.setattr(dflash, "PreparedSpeculativeCommit", FakeCommit)
    target_decoder = SimpleNamespace(
        scratch=SimpleNamespace(logits=torch.zeros((2, 512), dtype=torch.bfloat16))
    )
    dflash.PreparedDFlashRound(
        ctx,
        target_decoder,
        object(),
        object(),
        batch=1,
        width=2,
        packed_tokens=2,
        head_linear=object(),
    )
    assert all(captured[field] is markers[field] for field in fields)
