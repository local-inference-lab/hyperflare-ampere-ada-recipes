# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU layout contracts for two-rank DFlash context absorption."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _linear(weight):
    import torch
    from hyperflare_ampere_ada_recipes.components.linear import DenseLinearWeight

    return DenseLinearWeight(weight=weight.to(torch.bfloat16).contiguous())


def _config(layers: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        hidden=8,
        kv_heads=2,
        head_dim=4,
        layers=layers,
        target_layer_ids=(0,),
        window=8,
        eps=1e-5,
        rope_theta=500000.0,
    )


def _weights(config, fc_weight, context_kv, k_weights, v_weights):
    import torch

    layers = tuple(
        SimpleNamespace(
            k_norm=torch.ones((config.head_dim,), dtype=torch.bfloat16),
            k_proj=_linear(k_weights[index]),
            v_proj=_linear(v_weights[index]),
        )
        for index in range(config.layers)
    )
    return SimpleNamespace(
        config=config,
        fc=_linear(fc_weight),
        hidden_norm=torch.ones((config.hidden,), dtype=torch.bfloat16),
        norm=torch.ones((config.hidden,), dtype=torch.bfloat16),
        selector=None,
        layers=layers,
        context_kv=context_kv,
    )


def _pool(config, kv_heads: int):
    import torch

    rings = {
        (layer, kind): torch.zeros(
            (4, config.window, kv_heads, config.head_dim), dtype=torch.bfloat16
        )
        for layer in range(config.layers)
        for kind in ("key", "value")
    }
    pool = SimpleNamespace(draft_cache=lambda layer, kind: rings[(layer, kind)])
    return pool, rings


class _FakeGather:
    def __init__(self, source, output, *, runtime, session, coordinator, name, **kwargs):
        self.output = output
        self.runtime = runtime

    def functional(self, *, session):
        return self

    def __call__(self, source, output=None):
        import torch

        if output is None:
            output = self.output
        rows = source.shape[0]
        gathered = torch.cat(
            [buffer[:rows] for buffer in self.runtime.buffers], dim=1
        )
        output.copy_(gathered)
        return output


def _row_shard(weight, rank: int):
    width = weight.shape[0] // 2
    return weight[rank * width : (rank + 1) * width].contiguous()


@pytest.mark.parametrize("fmt", ("exl3", "int4"))
def test_context_tp2_matches_tp1_and_writes_local_accepted_rings(fmt, monkeypatch):
    import torch
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import dflash

    monkeypatch.setattr(dflash, "PreparedAllGather", _FakeGather, raising=False)
    config = _config()
    hidden = config.hidden
    kv_dim = config.kv_heads * config.head_dim
    full_fc = torch.linspace(-0.4, 0.4, hidden * hidden).reshape(hidden, hidden)
    full_k = [
        torch.linspace(-0.3, 0.3, kv_dim * hidden).reshape(kv_dim, hidden)
        for _ in range(config.layers)
    ]
    full_v = [
        torch.linspace(0.2, -0.2, kv_dim * hidden).reshape(kv_dim, hidden)
        for _ in range(config.layers)
    ]
    tokens = 2
    auxiliary = torch.linspace(-0.5, 0.5, tokens * hidden).reshape(tokens, hidden).to(torch.bfloat16)
    positions = torch.tensor([0, 1], dtype=torch.int64)
    state_rows = torch.tensor([1, 1], dtype=torch.int64)
    valid_mask = torch.tensor([True, False])

    if fmt == "exl3":
        full_context = None
    else:
        full_context = _linear(
            torch.cat(
                [
                    tensor
                    for layer in range(config.layers)
                    for tensor in (full_k[layer], full_v[layer])
                ],
                dim=0,
            )
        )
    full_weights = _weights(
        config, full_fc, full_context, full_k, full_v
    )
    full_pool, full_rings = _pool(config, config.kv_heads)
    full_context_obj = dflash.PreparedContext(
        full_weights, full_pool, max_tokens=hidden, device=torch.device("cpu")
    )

    runtime = SimpleNamespace(buffers=[])
    rank_contexts = []
    rank_rings = []
    for rank in (0, 1):
        if fmt == "exl3":
            context_kv = tuple(
                _linear(_row_shard(tensor, rank))
                for layer in range(config.layers)
                for tensor in (full_k[layer], full_v[layer])
            )
        else:
            context_kv = _linear(
                torch.cat(
                    [
                        _row_shard(tensor, rank)
                        for layer in range(config.layers)
                        for tensor in (full_k[layer], full_v[layer])
                    ],
                    dim=0,
                )
            )
        rank_weights = _weights(
            config,
            _row_shard(full_fc, rank),
            context_kv,
            [_row_shard(tensor, rank) for tensor in full_k],
            [_row_shard(tensor, rank) for tensor in full_v],
        )
        pool, rings = _pool(config, config.kv_heads // 2)
        context = dflash.PreparedContext(
            rank_weights,
            pool,
            max_tokens=hidden,
            device=torch.device("cpu"),
            shard=TensorParallelShard(rank, 2),
            coordinator=object(),
            runtime=object(),
            vocabulary_runtime=object(),
            embedding_runtime=runtime,
        )
        shared = context.shared_buffers_for(1)
        sliced = dflash.PreparedContext(
            rank_weights,
            pool,
            max_tokens=1,
            device=torch.device("cpu"),
            shared_buffers=shared,
            shard=context.shard,
            coordinator=context.coordinator,
            runtime=context.runtime,
            vocabulary_runtime=context.vocabulary_runtime,
            embedding_runtime=runtime,
        )
        for field in ("shard", "coordinator", "runtime", "vocabulary_runtime", "embedding_runtime"):
            assert getattr(sliced, field) is getattr(context, field)
        for name, value in shared.items():
            if value is not None:
                assert getattr(sliced, name) is value
        assert sliced.disposable_tensors() == []
        expected_owned = [
            context.aux_buf, context.projected, context.local_projected, context.normed,
            context.kv_all_buf, context.layer_k_buf, context.layer_v_buf,
        ]
        expected_owned = [tensor for tensor in expected_owned if tensor is not None]
        assert {id(tensor) for tensor in context.disposable_tensors()} == {
            id(tensor) for tensor in expected_owned
        }
        rank_contexts.append(context)
        rank_rings.append(rings)
        local = getattr(context, "local_projected", context.projected)
        context.fc(auxiliary, output=local[:tokens])
        runtime.buffers.append(local)

    # Populate both rank-local fc outputs before either fake gather executes.
    full_context_obj.absorb(auxiliary, positions, state_rows, valid_mask)
    for context in rank_contexts:
        context.absorb(auxiliary, positions, state_rows, valid_mask)

    local_heads = config.kv_heads // 2
    local_kv_dim = local_heads * config.head_dim
    for rank, (context, rings) in enumerate(zip(rank_contexts, rank_rings, strict=True)):
        assert context.local_projected.shape == (hidden, hidden // 2)
        assert context.projected.shape == (hidden, hidden)
        assert torch.equal(context.projected[:tokens], full_context_obj.projected[:tokens])
        assert context.hidden_gather is not None
        assert context.local_kv_heads == local_heads
        if fmt == "exl3":
            assert context.kv_all_buf is None
            assert context.layer_k_buf.shape == (hidden, local_kv_dim)
            assert context.layer_v_buf.shape == (hidden, local_kv_dim)
        else:
            assert context.kv_all_buf.shape == (
                hidden,
                config.layers * 2 * local_kv_dim,
            )
        sliced = context.shared_buffers_for(1)
        assert sliced["local_projected"].shape == (1, hidden // 2)
        assert any(t is context.local_projected for t in context.disposable_tensors())
        for layer in range(config.layers):
            for kind in ("key", "value"):
                expected = full_rings[(layer, kind)][
                    :, :, rank * local_heads : (rank + 1) * local_heads, :
                ]
                assert torch.equal(rings[(layer, kind)], expected)
            assert torch.count_nonzero(rings[(layer, "key")][1, 0]) > 0
            assert torch.count_nonzero(rings[(layer, "key")][1, 1]) == 0

    # A world-size-one shard retains the original full-width path and results.
    assert full_context_obj.hidden_gather is None
    assert full_context_obj.local_projected is None
    assert full_context_obj.local_kv_heads == config.kv_heads
    assert "local_projected" not in full_context_obj.shared_buffers_for(1)
    tp1_pool, tp1_rings = _pool(config, config.kv_heads)
    tp1_context = dflash.PreparedContext(
        full_weights,
        tp1_pool,
        max_tokens=hidden,
        device=torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
    )
    tp1_context.absorb(auxiliary, positions, state_rows, valid_mask)
    assert torch.equal(tp1_context.projected[:tokens], full_context_obj.projected[:tokens])
    for layer in range(config.layers):
        for kind in ("key", "value"):
            assert torch.equal(tp1_rings[(layer, kind)], full_rings[(layer, kind)])
