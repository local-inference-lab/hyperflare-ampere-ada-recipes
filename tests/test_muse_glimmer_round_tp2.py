# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU round-integration contracts for Muse Glimmer TP2 speculation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = None


def _load_torch():
    global torch
    if torch is None:
        import torch as torch_module

        torch = torch_module


class _FakeDraft:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.width = kwargs["width"]
        self.block_state = kwargs["block_state"]
        self.fa2 = SimpleNamespace(wrapper=SimpleNamespace(_kv_lens_buffer=None))
        self.owned = [
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.bfloat16),
        ]
        self.events = []

    def propose(self, **kwargs):
        self.events.append("propose")
        pending = kwargs["pending_tokens"]
        depth = self.width - 1
        sampled = pending[:, None] + torch.arange(1, depth + 1, dtype=torch.int64)
        self.block_state["sampled"].copy_(sampled)
        support_ids = self.block_state["support_ids"]
        support_ids.copy_(sampled[:, :, None].expand_as(support_ids))
        probabilities = self.block_state["support_probabilities"]
        probabilities.zero_()
        probabilities[..., 0] = 1
        self.block_state["valid"].copy_(
            kwargs["active"][:, None].expand_as(self.block_state["valid"])
        )
        return self.block_state

    def disposable_tensors(self):
        return list(self.owned)


class _FakeDistributions:
    @staticmethod
    def scratch_layout(*args):
        return {}

    def __init__(self, logits_2d, *args, **kwargs):
        self.batch = kwargs["batch"]
        self.width = kwargs["width"]
        self.probabilities = torch.zeros(
            (self.batch, self.width, logits_2d.shape[1]), dtype=torch.float32
        )
        self.valid = torch.ones((self.batch, self.width), dtype=torch.bool)
        self.library_scratch = []
        self.normalization = None
        self.grammar_delivery = None
        self.events = []

    def prepare(self):
        pass

    def __call__(self):
        self.events.append("distributions")


class _FakeVerification:
    def __init__(self, *args, **kwargs):
        self.batch = kwargs["batch"]
        self.output = SimpleNamespace()
        self.events = []

    def prepare(self):
        pass

    def run(self, **kwargs):
        self.events.append("accept")
        self.run_kwargs = kwargs
        return SimpleNamespace(valid=torch.ones(self.batch, dtype=torch.bool))


class _FakeCommit:
    def __init__(self, requests, *args, **kwargs):
        self.requests = requests
        self.events = []

    def prepare(self):
        pass

    def __call__(self, logits, *, sample_indices):
        self.events.append("commit")
        self.logits_shape = tuple(logits.shape)
        self.sample_indices = sample_indices.clone()
        emitted = torch.tensor([2, 1], dtype=torch.int64)
        self.requests.consumed_tokens.add_(emitted)
        return SimpleNamespace(emitted_count=emitted)


class _TargetDecoder:
    def __init__(self, events, packed_tokens=5, hidden=4, vocabulary=64):
        self.events = events
        self.hidden = torch.arange(
            packed_tokens * hidden, dtype=torch.float32
        ).reshape(packed_tokens, hidden).to(torch.bfloat16)
        self.taps = self.hidden.clone()
        self.logits = torch.arange(
            packed_tokens * vocabulary, dtype=torch.float32
        ).reshape(packed_tokens, vocabulary).to(torch.bfloat16)
        self.scratch = SimpleNamespace(
            logits=torch.empty((packed_tokens, vocabulary), dtype=torch.bfloat16)
        )

    def verify_forward(self, metadata, *, token_req_ids, token_offsets, auxiliary_out):
        self.events.append("verify")
        self.metadata = metadata
        self.token_req_ids = token_req_ids.clone()
        self.token_offsets = token_offsets.clone()
        self.auxiliary_out = auxiliary_out
        auxiliary_out.copy_(self.taps)
        self.scratch.logits.copy_(self.logits)
        return self.hidden, self.scratch.logits

    def commit_verify_swa(self, **kwargs):
        self.events.append("target_commit")
        self.commit_kwargs = {key: value.clone() for key, value in kwargs.items()}


class _Absorber:
    def __init__(self, rank, world_size, fields, events):
        self.aux_buf = torch.zeros((5, 4), dtype=torch.bfloat16)
        self.max_tokens = 5
        self.rings = [torch.zeros((2, 8, 1, 2), dtype=torch.bfloat16) for _ in range(2)]
        self.marker = rank + 1 if world_size == 2 else 7
        self.events = events
        for name, value in fields.items():
            setattr(self, name, value)

    def absorb(self, auxiliary, positions, state_rows, valid_mask):
        self.events.append("absorb")
        self.accepted_mask = valid_mask.clone()
        self.positions = positions.clone()
        self.state_rows = state_rows.clone()
        for ring in self.rings:
            ring.zero_()
            for row in range(valid_mask.numel()):
                if not bool(valid_mask[row]):
                    continue
                slot = int(state_rows[row]) * 8 + int(positions[row]) % 8
                ring[0, slot % 8, 0, 0].fill_(self.marker)


def _metadata(batch=2, packed_tokens=5, blocks=2):
    return SimpleNamespace(
        live_counts=torch.zeros((1,), dtype=torch.int32),
        query_start_loc=torch.zeros((batch + 1,), dtype=torch.int32),
        token_ids=torch.zeros((packed_tokens,), dtype=torch.int64),
        positions=torch.zeros((packed_tokens,), dtype=torch.int64),
        requests=torch.zeros((packed_tokens,), dtype=torch.int64),
        starts=torch.zeros((batch,), dtype=torch.int32),
        lengths=torch.zeros((batch,), dtype=torch.int32),
        state_rows=torch.zeros((batch,), dtype=torch.int64),
        page_table=torch.zeros((batch, blocks), dtype=torch.int64),
        token_page_table=torch.zeros((packed_tokens, blocks), dtype=torch.int64),
        sample_indices=torch.zeros((packed_tokens,), dtype=torch.int64),
    )


def _make_round(monkeypatch, world_size, rank, explicit_tp1=False):
    _load_torch()
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_ampere_ada_recipes.components.parallel import TensorParallelShard
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import bootstrap, dflash

    # Direct construction isolates the round contract; normal local TP2 planning
    # also accepts speculation, while two-host TP2 remains rejected.
    monkeypatch.setattr(dflash, "PreparedDraft", _FakeDraft)
    monkeypatch.setattr(dflash, "PreparedSpeculativeDistributions", _FakeDistributions)
    monkeypatch.setattr(dflash, "PreparedSparseDraftVerification", _FakeVerification)
    monkeypatch.setattr(dflash, "PreparedSpeculativeCommit", _FakeCommit)

    events = []
    batch, width, packed_tokens, blocks = 2, 3, 5, 2
    requests = DeviceRequestState.allocate("cpu", vocab_size=64, capacity=2)
    requests.generation.fill_(7)
    requests.status.fill_(RUNNING)
    requests.pending_token.copy_(torch.tensor([10, 20], dtype=torch.int64))
    requests.consumed_tokens.copy_(torch.tensor([5, 8], dtype=torch.int64))
    requests.seed.copy_(torch.tensor([123, 456], dtype=torch.int64))
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([7, 7], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        query_lengths=torch.tensor([3, 2], dtype=torch.int32),
        page_tables=torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
        request_state_rows=torch.tensor([[3], [4]], dtype=torch.int64),
    )
    reserved_consumed = torch.zeros((8, 1), dtype=torch.int64)
    pool = SimpleNamespace(
        memory_capacity=torch.tensor([8, 4], dtype=torch.int64),
        last_hidden=torch.zeros((8, 4), dtype=torch.bfloat16),
        reserved_region=lambda name: reserved_consumed,
    )
    markers = {
        "coordinator": object(),
        "runtime": object(),
        "vocabulary_runtime": object(),
        "embedding_runtime": object(),
    }
    shard = TensorParallelShard(rank, world_size) if world_size == 2 else None
    runtime_kwargs = bootstrap._draft_round_runtime_kwargs(shard=shard, **markers)
    if explicit_tp1:
        runtime_kwargs["shard"] = TensorParallelShard(0, 1)
    ctx = dflash.DFlashRoundContext(
        weights=SimpleNamespace(embedding=object()),
        draft_weights=SimpleNamespace(
            config=SimpleNamespace(selector_top_k=2, block_size=4)
        ),
        pool=pool,
        requests=requests,
        inputs=inputs,
        completion=object(),
        frame=torch.zeros((1,), dtype=torch.int32),
        sequence=torch.zeros((1,), dtype=torch.int64),
        rng=object(),
        draft_offset=torch.zeros((2,), dtype=torch.int64),
        draft_generation=torch.zeros((2,), dtype=torch.int64),
        fa2_workspace=object(),
        locks=None,
        session=None,
        **runtime_kwargs,
    )
    fields = {name: getattr(ctx, name) for name in runtime_kwargs}
    absorber = _Absorber(rank, world_size, fields, events)
    target = _TargetDecoder(events)
    metadata = _metadata(batch=batch, packed_tokens=packed_tokens, blocks=blocks)
    round_op = dflash.PreparedDFlashRound(
        ctx,
        target,
        metadata,
        absorber,
        batch=batch,
        width=width,
        packed_tokens=packed_tokens,
        head_linear=object(),
    )
    round_op.draft.events = events
    round_op.target_dist.events = events
    round_op.verify_op.events = events
    round_op.commit_op.events = events
    return SimpleNamespace(
        round=round_op,
        ctx=ctx,
        target=target,
        absorber=absorber,
        requests=requests,
        pool=pool,
        reserved_consumed=reserved_consumed,
        events=events,
    )


def _run_round(harness):
    harness.round()
    return harness


def _assert_round_ownership(harness):
    round_op = harness.round
    owned = {id(tensor) for tensor in round_op.disposable_tensors()}
    expected = [round_op.candidates, round_op.packed_ids, *round_op.draft.owned]
    assert all(id(tensor) in owned for tensor in expected)


def _result_tensors(harness):
    round_op = harness.round
    return {
        "packed_ids": round_op.packed_ids.clone(),
        "packed_positions": round_op.packed_positions.clone(),
        "packed_req_ids": round_op.packed_req_ids.clone(),
        "packed_offsets": round_op.packed_offsets.clone(),
        "packed_state_rows": round_op.packed_state_rows.clone(),
        "packed_valid": round_op.packed_valid.clone(),
        "metadata": {
            name: getattr(harness.target.metadata, name).clone()
            for name in (
                "live_counts", "query_start_loc", "token_ids", "positions", "requests",
                "starts", "lengths", "state_rows", "page_table", "token_page_table",
                "sample_indices",
            )
        },
        "taps": harness.target.auxiliary_out.clone(),
        "logits": harness.target.scratch.logits.clone(),
        "accepted_mask": harness.absorber.accepted_mask.clone(),
        "last_hidden": harness.pool.last_hidden.clone(),
        "consumed": harness.requests.consumed_tokens.clone(),
        "reserved_consumed": harness.reserved_consumed.clone(),
        "rings": [ring.clone() for ring in harness.absorber.rings],
    }


def _assert_same_result(left, right):
    assert left.keys() == right.keys()
    for name in left:
        if name == "rings":
            for left_ring, right_ring in zip(left[name], right[name], strict=True):
                assert torch.equal(left_ring, right_ring)
        elif name == "metadata":
            for key in left[name]:
                assert torch.equal(left[name][key], right[name][key]), key
        else:
            assert torch.equal(left[name], right[name]), name


def test_round_tp2_pack_verify_commit_absorb_and_ownership(monkeypatch):
    _load_torch()
    first = _run_round(_make_round(monkeypatch, world_size=2, rank=0))
    second = _run_round(_make_round(monkeypatch, world_size=2, rank=1))
    for harness in (first, second):
        _assert_round_ownership(harness)
        assert harness.events == [
            "propose", "verify", "distributions", "accept", "commit",
            "target_commit", "absorb",
        ]
        round_op = harness.round
        assert round_op.draft.kwargs["shard"] is harness.ctx.shard
        assert round_op.draft.kwargs["coordinator"] is harness.ctx.coordinator
        assert round_op.draft.kwargs["runtime"] is harness.ctx.runtime
        assert round_op.draft.kwargs["vocabulary_runtime"] is harness.ctx.vocabulary_runtime
        assert round_op.draft.kwargs["embedding_runtime"] is harness.ctx.embedding_runtime
        assert torch.equal(round_op.packed_ids, torch.tensor([10, 11, 12, 20, 21]))
        assert torch.equal(
            round_op.packed_positions, torch.tensor([5, 6, 7, 8, 9])
        )
        assert torch.equal(round_op.packed_req_ids, torch.tensor([0, 0, 0, 1, 1]))
        assert torch.equal(round_op.packed_offsets, torch.tensor([0, 1, 2, 0, 1]))
        assert torch.equal(round_op.packed_state_rows, torch.tensor([3, 3, 3, 4, 4]))
        assert harness.target.auxiliary_out.shape == (5, 4)
        assert harness.target.scratch.logits.shape == (5, 64)
        assert torch.equal(
            harness.absorber.accepted_mask,
            torch.tensor([True, True, False, True, False]),
        )
        assert torch.equal(harness.requests.consumed_tokens, torch.tensor([7, 9]))
        assert torch.equal(harness.pool.last_hidden[3], harness.target.hidden[1])
        assert torch.equal(harness.pool.last_hidden[4], harness.target.hidden[3])
        assert harness.reserved_consumed[3, 0] == 7
        assert harness.reserved_consumed[4, 0] == 9
    left = _result_tensors(first)
    right = _result_tensors(second)
    for name in ("packed_ids", "packed_positions", "packed_req_ids", "packed_offsets", "packed_state_rows", "packed_valid", "metadata", "taps", "logits", "accepted_mask", "last_hidden", "consumed", "reserved_consumed"):
        if name == "metadata":
            for key in left[name]:
                assert torch.equal(left[name][key], right[name][key]), key
        else:
            assert torch.equal(left[name], right[name]), name
    for left_ring, right_ring in zip(left["rings"], right["rings"], strict=True):
        assert not torch.equal(left_ring, right_ring)
        assert torch.count_nonzero(left_ring) > 0
        assert torch.count_nonzero(right_ring) > 0


def test_round_rejects_mismatched_or_small_context(monkeypatch):
    _load_torch()
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer import dflash

    harness = _make_round(monkeypatch, world_size=2, rank=0)
    ctx = harness.ctx
    absorber = object.__new__(dflash.PreparedContext)
    for field in ("shard", "coordinator", "runtime", "vocabulary_runtime", "embedding_runtime"):
        setattr(absorber, field, getattr(ctx, field))
    absorber.max_tokens = 5
    absorber.runtime = object()
    with pytest.raises(ValueError, match="runtime handles"):
        dflash.PreparedDFlashRound(
            ctx,
            harness.target,
            harness.round.verify_metadata,
            absorber,
            batch=2,
            width=3,
            packed_tokens=5,
            head_linear=object(),
        )
    absorber.runtime = ctx.runtime
    absorber.max_tokens = 4
    with pytest.raises(ValueError, match="context capacity"):
        dflash.PreparedDFlashRound(
            ctx,
            harness.target,
            harness.round.verify_metadata,
            absorber,
            batch=2,
            width=3,
            packed_tokens=5,
            head_linear=object(),
        )


def test_round_world_size_one_results_match_unsharded(monkeypatch):
    _load_torch()
    plain = _run_round(_make_round(monkeypatch, world_size=1, rank=0))
    explicit_tp1 = _run_round(
        _make_round(monkeypatch, world_size=1, rank=1, explicit_tp1=True)
    )
    _assert_round_ownership(plain)
    _assert_round_ownership(explicit_tp1)
    assert plain.ctx.shard is None
    assert explicit_tp1.ctx.shard is not None
    assert explicit_tp1.ctx.shard.world_size == 1
    assert plain.ctx.runtime is None and explicit_tp1.ctx.runtime is None
    _assert_same_result(_result_tensors(plain), _result_tensors(explicit_tp1))
