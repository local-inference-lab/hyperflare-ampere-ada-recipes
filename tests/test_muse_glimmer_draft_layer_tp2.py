# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU composition contracts for two-rank DFlash draft execution."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest


torch = None


def _load_torch():
    """Import torch only during test execution, not during offline collection."""
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module


def _config(layers: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        hidden=32,
        intermediate=16,
        heads=4,
        kv_heads=2,
        head_dim=8,
        layers=layers,
        window=8,
        block_size=4,
        conv_taps=2,
        conv_group=16,
        selector_top_k=2,
        selector_rank=4,
        eps=1e-5,
        rope_theta=500000.0,
        target_layer_ids=(0,),
        mask_token_id=31,
    )


def _linear(weight, bias=None):
    from hyperflare_ampere_ada_recipes.components.linear import DenseLinearWeight

    return DenseLinearWeight(
        weight=weight.to(torch.bfloat16).contiguous(),
        bias=None if bias is None else bias.to(torch.bfloat16).contiguous(),
    )


def _random(shape, scale=0.08):
    return (torch.randn(shape) * scale).to(torch.bfloat16)


def _weights(config):
    hidden = config.hidden
    query = config.heads * config.head_dim
    key_value = config.kv_heads * config.head_dim
    intermediate = config.intermediate
    conv_rows = 2 * config.conv_taps * (hidden // config.conv_group)
    vocabulary = 32

    def conv():
        return SimpleNamespace(
            kernel_projection=_linear(_random((conv_rows, hidden))),
            base_kernel=_random((2, config.conv_taps, hidden), 0.04),
        )

    layers = tuple(
        SimpleNamespace(
            input_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
            post_attention_layernorm=torch.ones(hidden, dtype=torch.bfloat16),
            attention_conv=conv(),
            mlp_conv=conv(),
            q_norm=torch.ones(config.head_dim, dtype=torch.bfloat16),
            k_norm=torch.ones(config.head_dim, dtype=torch.bfloat16),
            qkv=(
                _linear(_random((query, hidden))),
                _linear(_random((key_value, hidden))),
                _linear(_random((key_value, hidden))),
            ),
            o_proj=_linear(_random((hidden, query))),
            mlp_gate_up=(
                _linear(_random((intermediate, hidden))),
                _linear(_random((intermediate, hidden))),
            ),
            mlp_down=_linear(_random((hidden, intermediate))),
        )
        for _ in range(config.layers)
    )
    return SimpleNamespace(
        config=config,
        fc=_linear(_random((hidden, hidden))),
        hidden_norm=torch.ones(hidden, dtype=torch.bfloat16),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
        selector=SimpleNamespace(
            hidden_projection=_linear(_random((config.selector_rank, hidden))),
            predecessor_codebook=_random((vocabulary, config.selector_rank), 0.04),
            successor_codebook=_random((vocabulary, config.selector_rank), 0.04),
        ),
        layers=layers,
        context_kv=None,
    )


def _row_shard(weight, rank: int, world_size: int = 2):
    width = weight.weight.shape[0] // world_size
    start, end = rank * width, (rank + 1) * width
    bias = None if weight.bias is None else weight.bias[start:end].contiguous()
    return _linear(weight.weight[start:end].contiguous(), bias=bias)


def _column_shard(weight, rank: int, world_size: int = 2):
    width = weight.weight.shape[1] // world_size
    return _linear(weight.weight[:, rank * width : (rank + 1) * width].contiguous())


def _rank_weights(full, rank: int):
    config = full.config
    layers = []
    for layer in full.layers:
        layers.append(
            SimpleNamespace(
                input_layernorm=layer.input_layernorm,
                post_attention_layernorm=layer.post_attention_layernorm,
                attention_conv=layer.attention_conv,
                mlp_conv=layer.mlp_conv,
                q_norm=layer.q_norm,
                k_norm=layer.k_norm,
                qkv=tuple(_row_shard(weight, rank) for weight in layer.qkv),
                o_proj=_column_shard(layer.o_proj, rank),
                mlp_gate_up=tuple(_row_shard(weight, rank) for weight in layer.mlp_gate_up),
                mlp_down=_column_shard(layer.mlp_down, rank),
            )
        )
    return SimpleNamespace(
        config=config,
        fc=full.fc,
        hidden_norm=full.hidden_norm,
        norm=full.norm,
        selector=full.selector,
        layers=tuple(layers),
        context_kv=None,
    )


def _pool(config, kv_heads: int, rings=None):
    if rings is None:
        rings = {
            (layer, kind): _random(
                (2, config.window, kv_heads, config.head_dim), 0.04
            )
            for layer in range(config.layers)
            for kind in ("key", "value")
        }
    pool = SimpleNamespace(
        draft_kv_dtype=torch.bfloat16,
        draft_cache=lambda layer, kind: rings[(layer, kind)],
    )
    return pool, rings


class _FakeGather:
    """Column-concatenating gather with optional two-rank synchronization."""

    def __init__(self, source, output, *, runtime, session, coordinator, name, **kwargs):
        self.source = source
        self.output = output
        self.runtime = runtime
        self.name = name

    def functional(self, *, session):
        return self

    def __call__(self, source, output=None):
        if output is None:
            output = self.output
        barrier = getattr(self.runtime, "barrier", None)
        if barrier is not None:
            barrier.wait(timeout=10)
        rows = source.shape[0]
        gathered = torch.cat(
            [buffer[:rows] for buffer in self.runtime.buffers], dim=1
        )
        output.copy_(gathered)
        if hasattr(self.runtime, "gathered"):
            self.runtime.gathered[self.name] = output.detach().clone()
        if hasattr(self.runtime, "calls"):
            self.runtime.calls.append((self.runtime.rank, self.name))
        return output


class _FakeReduce:
    """Sum the two rank partials after a per-proposal synchronization barrier."""

    def __init__(self, source, output, *, runtime, session, coordinator, name, **kwargs):
        self.source = source
        self.output = output
        self.runtime = runtime
        self.name = name
        runtime.declarations.append(name)

    def functional(self, *, session):
        return self

    def __call__(self, source, output=None):
        if output is None:
            output = self.output
        shared = self.runtime.shared
        shared[(self.runtime.rank, self.name)] = source.detach().clone()
        self.runtime.barrier.wait(timeout=10)
        summed = shared[(0, self.name)] + shared[(1, self.name)]
        output.copy_(summed.to(output.dtype))
        self.runtime.calls.append((self.runtime.rank, self.name))
        return output


class _FakeFA2:
    """Small CPU non-causal attention over the staged local head slices."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, q, k, v, pages, lengths, indptr, out, already_planned=False):
        del already_planned
        query_heads = self.kwargs["num_qo_heads"]
        kv_heads = self.kwargs["num_kv_heads"]
        head_dim = q.shape[-1]
        for row in range(lengths.numel()):
            start, end = int(indptr[row]), int(indptr[row + 1])
            length = int(lengths[row])
            page_ids = pages[row]
            k_flat = k[page_ids].reshape(-1, kv_heads, head_dim)[:length].float()
            v_flat = v[page_ids].reshape(-1, kv_heads, head_dim)[:length].float()
            if query_heads != kv_heads:
                repeat = query_heads // kv_heads
                k_flat = k_flat.repeat_interleave(repeat, dim=1)
                v_flat = v_flat.repeat_interleave(repeat, dim=1)
            q_flat = q[start:end].float()
            scores = torch.einsum("thd,khd->htk", q_flat, k_flat) / (head_dim**0.5)
            probabilities = torch.softmax(scores, dim=-1)
            attended = torch.einsum("htk,khd->thd", probabilities, v_flat)
            out[start:end].copy_(attended.to(out.dtype))
        return out


def _propose_kwargs():
    return dict(
        pending_tokens=torch.tensor([3], dtype=torch.int64),
        history_starts=torch.tensor([2], dtype=torch.int64),
        state_rows=torch.tensor([1], dtype=torch.int64),
        active=torch.tensor([True], dtype=torch.bool),
        limits=torch.tensor([3], dtype=torch.int32),
        requests=object(),
        slots=torch.tensor([0], dtype=torch.int32),
        generations=torch.tensor([1], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        seed=torch.tensor([123], dtype=torch.int64),
        base_offset=torch.tensor([0], dtype=torch.int64),
    )


def _fake_selector_walk(
    weights,
    features,
    unary,
    shortlist_ids,
    initial_pred,
    requests,
    slots,
    generations,
    live_rows,
    seed,
    base_offset,
    block_state,
    *,
    active=None,
    limits=None,
    compact=False,
    valid_vocabulary=None,
):
    """Populate compact state from selector inputs for CPU parity checks."""
    del weights, initial_pred, requests, slots, generations, live_rows, seed, base_offset
    del limits, compact, valid_vocabulary
    block_state["support_ids"].copy_(shortlist_ids)
    block_state["support_probabilities"].copy_(unary)
    block_state["sampled"].copy_(shortlist_ids[..., 0])
    finite_features = torch.isfinite(features).all(dim=-1)
    block_state["valid"].copy_(
        active[:, None].expand_as(block_state["valid"]) & finite_features
    )


def _prepare(monkeypatch):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import dflash

    monkeypatch.setattr(dflash, "PreparedAllReduce", _FakeReduce, raising=False)
    monkeypatch.setattr(dflash, "PreparedAllGather", _FakeGather, raising=False)
    monkeypatch.setattr(dflash, "FlashInferFA2PagedAttention", _FakeFA2)
    monkeypatch.setattr(dflash, "fused_selector_draft_walk", lambda *args, **kwargs: None)
    return dflash


def _full_embedding():
    full = _random((32, 32), 0.2)
    local = [
        full[:, rank * 16 : (rank + 1) * 16].contiguous()
        for rank in (0, 1)
    ]
    gather = _FakeGather(
        local[0],
        torch.empty((32, 32), dtype=torch.bfloat16),
        runtime=SimpleNamespace(buffers=local),
        session=None,
        coordinator=None,
        name="test.embedding_gather",
    )
    gathered = gather.functional(session=None)(local[0])
    assert torch.equal(gathered, full)
    return gathered


def test_draft_layer_tp2_matches_tp1_and_declares_two_reductions_per_layer(monkeypatch):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    _load_torch()
    dflash = _prepare(monkeypatch)
    monkeypatch.setattr(dflash, "fused_selector_draft_walk", _fake_selector_walk)
    torch.manual_seed(1234)
    config = _config()
    full_weights = _weights(config)
    full_pool, full_rings = _pool(config, config.kv_heads)
    padded_vocabulary = 40
    valid_vocabulary = 32
    embedding = _random((padded_vocabulary, config.hidden), 0.2)
    head_bias = torch.zeros(padded_vocabulary, dtype=torch.bfloat16)
    head_bias[valid_vocabulary:] = 1000
    head = _linear(_random((padded_vocabulary, config.hidden), 0.04), bias=head_bias)
    reference = dflash.PreparedDraft(
        full_weights,
        embedding,
        head,
        full_pool,
        object(),
        batch=1,
        width=3,
        valid_vocabulary=valid_vocabulary,
        device=torch.device("cpu"),
    )
    reference.propose(**_propose_kwargs())

    shared = {}
    barrier = threading.Barrier(2)
    rank_drafts = []
    runtimes = []
    embedding_runtimes = []
    vocabulary_runtimes = []
    for rank in (0, 1):
        local_heads = config.kv_heads // 2
        rings = {
            key: full_rings[key][
                :, :, rank * local_heads : (rank + 1) * local_heads, :
            ].clone()
            for key in full_rings
        }
        pool, _ = _pool(config, local_heads, rings)
        runtime = SimpleNamespace(
            rank=rank,
            shared=shared,
            barrier=barrier,
            declarations=[],
            calls=[],
        )
        embedding_runtime = SimpleNamespace(
            rank=rank,
            barrier=barrier,
            buffers=[],
            gathered={},
            calls=[],
        )
        vocabulary_runtime = SimpleNamespace(
            rank=rank,
            barrier=barrier,
            buffers=[],
            gathered={},
            calls=[],
            max_batch_size=reference.head_hidden.shape[0],
        )
        runtimes.append(runtime)
        embedding_runtimes.append(embedding_runtime)
        vocabulary_runtimes.append(vocabulary_runtime)
        local_embedding = embedding[:, rank * 16 : (rank + 1) * 16].contiguous()
        rank_drafts.append(
            dflash.PreparedDraft(
                _rank_weights(full_weights, rank),
                local_embedding,
                _row_shard(head, rank),
                pool,
                object(),
                batch=1,
                width=3,
                valid_vocabulary=valid_vocabulary,
                device=torch.device("cpu"),
                shard=TensorParallelShard(rank, 2),
                runtime=runtime,
                coordinator=object(),
                embedding_runtime=embedding_runtime,
                vocabulary_runtime=vocabulary_runtime,
            )
        )

    for runtime in embedding_runtimes:
        runtime.buffers = [draft.embedding_local for draft in rank_drafts]
    for runtime in vocabulary_runtimes:
        runtime.buffers = [
            getattr(draft, "draft_logits_local", draft.draft_logits)
            for draft in rank_drafts
        ]

    errors = []

    def run_rank(rank, draft):
        try:
            draft.propose(**_propose_kwargs())
        except BaseException as error:  # propagate thread failures to the test
            errors.append((rank, error))

    threads = [
        threading.Thread(target=run_rank, args=(rank, draft))
        for rank, draft in enumerate(rank_drafts)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert all(not thread.is_alive() for thread in threads)

    expected_names = [
        f"dflash.draft.layer{layer}.{stage}"
        for layer in range(config.layers)
        for stage in ("self_attn.output_reduce", "mlp.down_reduce")
    ]
    local_query_heads = config.heads // 2
    local_kv_heads = config.kv_heads // 2
    local_query = local_query_heads * config.head_dim
    local_kv = local_kv_heads * config.head_dim
    local_intermediate = config.intermediate // 2
    expected_embedding = embedding.index_select(
        0, torch.tensor([3, config.mask_token_id, config.mask_token_id, config.mask_token_id])
    )
    for rank, (draft, runtime, embedding_runtime, vocabulary_runtime) in enumerate(
        zip(rank_drafts, runtimes, embedding_runtimes, vocabulary_runtimes, strict=True)
    ):
        assert runtime.declarations == expected_names
        assert runtime.calls == [(rank, name) for name in expected_names]
        assert len(set(runtime.declarations)) == 2 * config.layers
        assert embedding_runtime.calls == [(rank, "dflash.draft.embedding_gather")]
        assert vocabulary_runtime.calls == [(rank, "dflash.draft.lm_head.vocabulary_gather")]
        assert torch.equal(
            embedding_runtime.gathered["dflash.draft.embedding_gather"], expected_embedding
        )
        assert draft.embedding_local.shape == (config.block_size, config.hidden // 2)
        assert draft.draft_logits_local.shape == (2, padded_vocabulary // 2)
        assert draft.draft_logits.shape == (2, padded_vocabulary)
        assert draft.attn_partial.shape == (config.block_size, config.hidden)
        assert draft.mlp_partial.shape == (config.block_size, config.hidden)
        assert draft.q_buf.shape == (config.block_size, local_query)
        assert draft.k_buf.shape == (config.block_size, local_kv)
        assert draft.v_buf.shape == (config.block_size, local_kv)
        assert draft.q_normed.shape == (config.block_size, local_query_heads, config.head_dim)
        assert draft.k_normed.shape == (config.block_size, local_kv_heads, config.head_dim)
        assert draft.staged_k.shape == (1, 128, local_kv_heads, config.head_dim)
        assert draft.staged_v.shape == (1, 128, local_kv_heads, config.head_dim)
        assert draft.attended.shape == (config.block_size, local_query_heads, config.head_dim)
        assert draft.mlp_gate_buf.shape == (config.block_size, local_intermediate)
        assert draft.mlp_up_buf.shape == (config.block_size, local_intermediate)
        assert draft.mlp_act.shape == (config.block_size, local_intermediate)
        assert draft.fa2.kwargs["num_qo_heads"] == local_query_heads
        assert draft.fa2.kwargs["num_kv_heads"] == local_kv_heads

        for name in ("hidden", "normed", "conv_before", "attn_out", "mlp_out", "head_hidden", "draft_logits", "shortlist_vals", "shortlist_ids", "selector_feat"):
            torch.testing.assert_close(
                getattr(draft, name), getattr(reference, name), atol=0.05, rtol=0.05
            )
        assert torch.equal(draft.shortlist_ids, reference.shortlist_ids)
        assert (draft.shortlist_ids < valid_vocabulary).all()
        assert (draft.draft_logits[:, valid_vocabulary:] > 100).all()
        for key in reference.block_state:
            torch.testing.assert_close(
                draft.block_state[key], reference.block_state[key], atol=0.05, rtol=0.05
            )
        for name in ("q_normed", "k_normed", "attended"):
            heads = (
                local_query_heads if name != "k_normed" else local_kv_heads
            )
            expected = getattr(reference, name)[
                :, rank * heads : (rank + 1) * heads, :
            ]
            torch.testing.assert_close(
                getattr(draft, name), expected, atol=0.05, rtol=0.05
            )
        for name in ("staged_k", "staged_v"):
            expected = getattr(reference, name)[
                :, :, rank * local_kv_heads : (rank + 1) * local_kv_heads, :
            ]
            torch.testing.assert_close(
                getattr(draft, name), expected, atol=0.05, rtol=0.05
            )
        for name in ("mlp_gate_buf", "mlp_up_buf", "mlp_act"):
            expected = getattr(reference, name)[
                :, rank * local_intermediate : (rank + 1) * local_intermediate
            ]
            torch.testing.assert_close(
                getattr(draft, name), expected, atol=0.05, rtol=0.05
            )

    for key in reference.block_state:
        torch.testing.assert_close(
            rank_drafts[0].block_state[key], rank_drafts[1].block_state[key], atol=0, rtol=0
        )
    for name in ("draft_logits", "shortlist_vals", "shortlist_ids"):
        assert torch.equal(getattr(rank_drafts[0], name), getattr(rank_drafts[1], name))


def test_draft_layer_world_size_one_keeps_full_width_without_reductions(monkeypatch):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    _load_torch()
    dflash = _prepare(monkeypatch)
    torch.manual_seed(4321)
    config = _config(layers=1)
    weights = _weights(config)
    pool, _ = _pool(config, config.kv_heads)
    embedding = _full_embedding()
    head = _linear(_random((32, config.hidden), 0.04))
    plain = dflash.PreparedDraft(
        weights,
        embedding,
        head,
        pool,
        object(),
        batch=1,
        width=3,
        valid_vocabulary=32,
        device=torch.device("cpu"),
    )
    runtime = SimpleNamespace(declarations=[], calls=[], shared={}, barrier=threading.Barrier(2))
    tp1 = dflash.PreparedDraft(
        weights,
        embedding,
        head,
        pool,
        object(),
        batch=1,
        width=3,
        valid_vocabulary=32,
        device=torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        runtime=runtime,
    )
    plain.propose(**_propose_kwargs())
    tp1.propose(**_propose_kwargs())

    for draft in (plain, tp1):
        assert draft.embedding_local is None
        assert draft.attn_partial is None
        assert draft.mlp_partial is None
        assert draft.attention_reductions == [None]
        assert draft.mlp_reductions == [None]
        assert draft.q_buf.shape == (config.block_size, config.heads * config.head_dim)
        assert draft.k_buf.shape == (config.block_size, config.kv_heads * config.head_dim)
        assert draft.mlp_act.shape == (config.block_size, config.intermediate)
        assert draft.fa2.kwargs["num_qo_heads"] == config.heads
        assert draft.fa2.kwargs["num_kv_heads"] == config.kv_heads
    assert runtime.declarations == []
    assert runtime.calls == []
    for name in ("hidden", "normed", "attn_out", "mlp_out", "head_hidden", "draft_logits"):
        assert torch.equal(getattr(plain, name), getattr(tp1, name))


def test_draft_vocabulary_gather_checks_candidate_row_capacity(monkeypatch):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    _load_torch()
    dflash = _prepare(monkeypatch)
    torch.manual_seed(9876)
    config = _config(layers=1)
    weights = _weights(config)
    embedding = _full_embedding()
    head = _linear(_random((32, config.hidden), 0.04))
    pool, _ = _pool(config, config.kv_heads // 2)
    runtime = SimpleNamespace(
        rank=0,
        shared={},
        barrier=threading.Barrier(2),
        declarations=[],
        calls=[],
    )
    embedding_runtime = SimpleNamespace(buffers=[], barrier=threading.Barrier(2))
    vocabulary_runtime = SimpleNamespace(
        buffers=[], barrier=threading.Barrier(2), max_batch_size=1
    )
    with pytest.raises(ValueError, match="vocabulary gather.*rows"):
        dflash.PreparedDraft(
            _rank_weights(weights, 0),
            embedding[:, :16].contiguous(),
            _row_shard(head, 0),
            pool,
            object(),
            batch=1,
            width=3,
            valid_vocabulary=32,
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            runtime=runtime,
            coordinator=object(),
            embedding_runtime=embedding_runtime,
            vocabulary_runtime=vocabulary_runtime,
        )


def test_gathered_raw_logits_shortlist_matches_tp1_on_both_ranks(monkeypatch):
    """Compare exact shortlist values after gathering two synthetic rank shards."""
    _load_torch()
    dflash = _prepare(monkeypatch)
    torch.manual_seed(2026)
    raw = torch.randn((2, 40), dtype=torch.bfloat16)
    raw[:, 32:] = 1000
    runtime = SimpleNamespace(buffers=[])

    class Gather:
        def __call__(self, source, output=None):
            rows = source.shape[0]
            output.copy_(torch.cat([buffer[:rows] for buffer in runtime.buffers], dim=1))
            return output

    def selection_draft(local=None):
        # Direct construction isolates the selection contract; normal local TP2
        # planning also accepts speculation, while two-host TP2 remains rejected.
        draft = object.__new__(dflash.PreparedDraft)
        draft.config = SimpleNamespace(selector_top_k=2)
        draft.valid_vocabulary = 32
        draft.shortlist_vals = torch.zeros((1, 2, 2), dtype=torch.float32)
        draft.shortlist_ids = torch.zeros((1, 2, 2), dtype=torch.int64)
        draft.draft_logits_local = local
        draft.draft_logits = raw.clone() if local is None else torch.empty((2, 40), dtype=torch.bfloat16)
        draft.vocabulary_gather = None if local is None else Gather()
        return draft

    reference = selection_draft()
    reference._select_shortlist(raw)
    rank_drafts = []
    for rank in (0, 1):
        local = raw[:, rank * 20 : (rank + 1) * 20].contiguous()
        draft = selection_draft(local)
        rank_drafts.append(draft)
    runtime.buffers = [draft.draft_logits_local for draft in rank_drafts]
    for draft in rank_drafts:
        draft._select_shortlist(draft.draft_logits_local)
        assert torch.equal(draft.draft_logits, raw)
        assert torch.equal(draft.shortlist_ids, reference.shortlist_ids)
        assert torch.equal(draft.shortlist_vals, reference.shortlist_vals)
    assert torch.equal(rank_drafts[0].shortlist_ids, rank_drafts[1].shortlist_ids)
    assert torch.equal(rank_drafts[0].shortlist_vals, rank_drafts[1].shortlist_vals)
    assert (reference.shortlist_ids < 32).all()


def test_draft_tp2_requires_hidden_and_vocabulary_gather_runtimes(monkeypatch):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    _load_torch()
    dflash = _prepare(monkeypatch)
    torch.manual_seed(2028)
    config = _config(layers=1)
    weights = _weights(config)
    pool, _ = _pool(config, config.kv_heads // 2)
    embedding = _random((40, config.hidden), 0.2)
    head = _linear(_random((40, config.hidden), 0.04))
    runtime = SimpleNamespace(
        rank=0, shared={}, barrier=threading.Barrier(2), declarations=[], calls=[]
    )
    with pytest.raises(ValueError, match="gather runtimes"):
        dflash.PreparedDraft(
            _rank_weights(weights, 0),
            embedding[:, :16].contiguous(),
            _row_shard(head, 0),
            pool,
            object(),
            batch=1,
            width=3,
            valid_vocabulary=32,
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 2),
            runtime=runtime,
            coordinator=object(),
        )


def test_draft_disposable_tensors_cover_every_mutable_buffer(monkeypatch):
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard

    _load_torch()
    dflash = _prepare(monkeypatch)
    torch.manual_seed(2027)
    config = _config(layers=1)
    weights = _weights(config)
    pool, _ = _pool(config, config.kv_heads // 2)
    embedding = _random((40, config.hidden), 0.2)
    head = _linear(_random((40, config.hidden), 0.04))
    runtime = SimpleNamespace(
        rank=0, shared={}, barrier=threading.Barrier(2), declarations=[], calls=[]
    )
    embedding_runtime = SimpleNamespace(buffers=[], barrier=threading.Barrier(2))
    vocabulary_runtime = SimpleNamespace(
        buffers=[], barrier=threading.Barrier(2), max_batch_size=2
    )
    draft = dflash.PreparedDraft(
        _rank_weights(weights, 0),
        embedding[:, :16].contiguous(),
        _row_shard(head, 0),
        pool,
        object(),
        batch=1,
        width=3,
        valid_vocabulary=32,
        device=torch.device("cpu"),
        shard=TensorParallelShard(0, 2),
        runtime=runtime,
        coordinator=object(),
        embedding_runtime=embedding_runtime,
        vocabulary_runtime=vocabulary_runtime,
    )
    names = (
        "draft_tokens_in", "block_positions", "hidden", "normed", "embedding_local",
        "conv_delta", "conv_before", "qkv_buf", "q_buf", "k_buf", "v_buf",
        "q_normed", "k_normed", "staged_k", "staged_v", "attended", "attn_out",
        "attn_partial", "mlp_gate_up_buf", "mlp_gate_buf", "mlp_up_buf", "mlp_act",
        "mlp_out", "mlp_partial", "head_hidden", "draft_logits_local", "draft_logits",
        "shortlist_vals", "shortlist_ids", "selector_feat",
    )
    expected = [getattr(draft, name) for name in names]
    expected.extend(draft.block_state.values())
    expected = [tensor for tensor in expected if tensor is not None]
    owned = draft.disposable_tensors()
    assert {id(tensor) for tensor in owned} == {id(tensor) for tensor in expected}
    assert len(owned) == len(expected)
