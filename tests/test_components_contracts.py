# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract and reference tests for SM80/SM86/SM89 components."""

from __future__ import annotations

import subprocess
import sys

import pytest

from hyperflare_ampere_ada_recipes.components.capabilities import (
    ADA_CAPABILITIES,
    AMPERE_ADA_CAPABILITIES,
    AMPERE_CAPABILITIES,
    is_ampere_or_ada,
    normalize_capability,
    require_ampere_or_ada,
    sm_version,
    supports_native_fp8,
)


# ---------------------------------------------------------------------------
# Offline import & capability contracts (no torch loaded at collection time)
# ---------------------------------------------------------------------------


def test_components_package_import_stays_offline():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import hyperflare_ampere_ada_recipes.components as c; "
                "import hyperflare_ampere_ada_recipes.parameters; "
                "import hyperflare_ampere_ada_recipes.recipes; "
                "assert 'torch' not in sys.modules; "
                "assert 'triton' not in sys.modules; "
                "assert 'humming' not in sys.modules; "
                "assert 'flashinfer' not in sys.modules; "
                "assert c.AMPERE_ADA_CAPABILITIES == ((8, 0), (8, 6), (8, 9))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_capability_constants_and_validation():
    assert AMPERE_CAPABILITIES == ((8, 0), (8, 6))
    assert ADA_CAPABILITIES == ((8, 9),)
    assert AMPERE_ADA_CAPABILITIES == ((8, 0), (8, 6), (8, 9))

    for cap in AMPERE_ADA_CAPABILITIES:
        assert is_ampere_or_ada(cap)
        assert require_ampere_or_ada(cap) == cap
    assert sm_version((8, 0)) == 80
    assert sm_version((8, 6)) == 86
    assert sm_version((8, 9)) == 89

    assert not supports_native_fp8((8, 0))
    assert not supports_native_fp8((8, 6))
    assert supports_native_fp8((8, 9))

    for unsupported in ((7, 5), (8, 7), (9, 0), (10, 3), (12, 0), (12, 1)):
        assert not is_ampere_or_ada(unsupported)
        with pytest.raises(ValueError, match="SM80, SM86, SM89"):
            require_ampere_or_ada(unsupported)

    for bad in ((8,), (8, 6, 0), (True, 6), "86"):
        with pytest.raises(ValueError):
            normalize_capability(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# FlashInfer FA2 attention contracts & reference planner
# ---------------------------------------------------------------------------


def test_fa2_config_validation():
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        FA2AttentionConfig,
        validate_fa2_attention_config,
    )

    valid = FA2AttentionConfig(
        num_qo_heads=32,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_tokens=256,
        batch_size=4,
        max_pages=64,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    assert validate_fa2_attention_config(valid, paged=True, capability=(8, 6)).gqa_group == 4

    with pytest.raises(ValueError, match="divisible"):
        validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=30,
                num_kv_heads=8,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=64,
                max_tokens=64,
                batch_size=2,
                max_pages=16,
            ),
            paged=True,
            capability=(8, 0),
        )

    with pytest.raises(ValueError, match="power-of-two"):
        validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=8,
                num_kv_heads=8,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=48,
                max_tokens=64,
                batch_size=2,
                max_pages=16,
            ),
            paged=True,
            capability=(8, 6),
        )

    with pytest.raises(ValueError, match="head_dim"):
        validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=8,
                num_kv_heads=8,
                head_dim_qk=96,
                head_dim_vo=128,
                max_tokens=64,
                batch_size=2,
            ),
            paged=False,
            capability=(8, 9),
        )

    with pytest.raises(ValueError, match="query dtype"):
        validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=8,
                num_kv_heads=8,
                head_dim_qk=128,
                head_dim_vo=128,
                max_tokens=64,
                batch_size=2,
                q_dtype=torch.float32,
            ),
            paged=False,
            capability=(8, 6),
        )

    with pytest.raises(ValueError, match="SM80, SM86, SM89"):
        validate_fa2_attention_config(valid, paged=True, capability=(12, 0))


def _small_paged_storage():
    import torch
    from ignition.components.state import StateLayout
    from hyperflare_ampere_ada_recipes.components.paged_runtime import PagedStateStorage

    layout = StateLayout.from_specs(
        (
            ("last_hidden", (1,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    return PagedStateStorage.allocate(
        layout,
        (("layer0.key", (1,)), ("layer0.value", (1,))),
        slots=2,
        pages=1,
        device="cpu",
    )


def _prefill_batch(validate_prefill):
    import torch
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    pool = _small_paged_storage()
    requests = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=1)
    inputs = BatchInputs.allocate(tokens=4, blocks=1, device="cpu", capacity=1)
    metadata = Metadata.allocate(tokens=4, rows=1, blocks=1, device="cpu")
    batch = PreparedBatch(
        inputs,
        requests,
        metadata,
        mode="prefill",
        pool=pool,
        page_tokens=4,
        validate_prefill=validate_prefill,
    )
    requests.generation[0] = 3
    requests.status[0] = RUNNING
    requests.consumed_tokens[0] = 0
    requests.pending_token[0] = -1
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 3
    inputs.live_rows[0] = 1
    inputs.request_state_rows[0, 0] = 1
    inputs.query_lengths[0] = 2
    inputs.page_tables[0].copy_(torch.tensor([0], dtype=torch.int32))
    inputs.token_ids.copy_(torch.tensor([11, 22, 33, 44], dtype=torch.int64))
    return batch, requests, inputs


def test_prepared_batch_prefill_validation_hook_rejects():
    import torch
    from ignition.components.sampling import ERROR
    from hyperflare_ampere_ada_recipes.components.paged_runtime import BATCH_VALIDATION_ERROR

    seen = []

    def reject(tokens, lengths):
        seen.append((tokens.clone(), lengths.clone()))
        return torch.tensor(False)

    batch, requests, inputs = _prefill_batch(reject)
    metadata = batch.begin()
    assert requests.status[0].item() == ERROR
    assert requests.error_code[0].item() == BATCH_VALIDATION_ERROR
    assert metadata.lengths.tolist() == [0]
    assert len(seen) == 1
    assert seen[0][0].tolist() == inputs.token_ids.tolist()
    assert seen[0][1].tolist() == [2]


def test_prepared_batch_prefill_validation_hook_none_preserves_batch():
    from ignition.components.sampling import RUNNING

    batch, requests, _ = _prefill_batch(None)
    metadata = batch.begin()
    assert requests.status[0].item() == RUNNING
    assert metadata.lengths.tolist() == [2]


def test_prepared_batch_rejects_prefill_hook_for_decode():
    from ignition.components.sampling import DeviceRequestState
    from hyperflare_ampere_ada_recipes.components.paged_runtime import (
        BatchInputs,
        Metadata,
        PreparedBatch,
    )

    pool = _small_paged_storage()
    requests = DeviceRequestState.allocate("cpu", vocab_size=1000, capacity=1)
    inputs = BatchInputs.allocate(tokens=1, blocks=1, device="cpu", capacity=1)
    metadata = Metadata.allocate(tokens=1, rows=1, blocks=1, device="cpu")
    with pytest.raises(ValueError, match="prefill"):
        PreparedBatch(
            inputs,
            requests,
            metadata,
            mode="decode",
            pool=pool,
            page_tokens=4,
            validate_prefill=lambda tokens, lengths: True,
        )


def test_prepared_batch_prefill_validation_hook_accepts_valid_batch():
    import torch
    from ignition.components.sampling import RUNNING

    batch, requests, _ = _prefill_batch(lambda tokens, lengths: torch.tensor(True))
    metadata = batch.begin()
    assert requests.status[0].item() == RUNNING
    assert metadata.lengths.tolist() == [2]


def test_prepared_batch_prefill_validation_hook_preserves_builtin_validation():
    import torch
    from ignition.components.sampling import ERROR
    from hyperflare_ampere_ada_recipes.components.paged_runtime import BATCH_VALIDATION_ERROR

    seen = []

    def accept(tokens, lengths):
        seen.append(lengths.clone())
        return torch.tensor(True)

    batch, requests, inputs = _prefill_batch(accept)
    inputs.query_lengths[0] = -1
    metadata = batch.begin()
    assert requests.status[0].item() == ERROR
    assert requests.error_code[0].item() == BATCH_VALIDATION_ERROR
    assert metadata.lengths.tolist() == [0]
    assert seen[0].tolist() == [0]


def test_fa2_paged_plan_reference_handles_inactive_rows_and_split_kv():
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        compute_fa2_paged_plan_reference,
    )

    # Batch of 4 requests: req 0 active (130 tokens across 3 pages), req 1 inactive (seqlen=0),
    # req 2 inactive (q_len=0), req 3 active (64 tokens on 1 page).
    page_table = [
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        [30, 31, 32, 33],
        [40, 41, 42, 43],
    ]
    cache_seqlens = [130, 0, 128, 64]
    cu_seqlens_q = [0, 2, 2, 2, 3]

    plan = compute_fa2_paged_plan_reference(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        page_size=64,
        gqa_group=4,
        cta_tile_q=16,
        padded_batch_size=8,
        total_num_rows=4,
        window_left=-1,
        split_kv=True,
    )
    assert plan.kv_indptr == (0, 3, 3, 3, 4)
    assert plan.kv_indices == (10, 11, 12, 40)
    assert plan.kv_last_len == (2, 0, 0, 64)
    assert plan.total_num_rows == 3
    # req 0 has 3 pages, min_chunk=2 pages -> 2 chunks; req 3 has 1 page -> 1 chunk => 3 active CTAs.
    assert sum(plan.valid_mask) == 3
    assert plan.request_indices[:3] == (0, 0, 3)
    assert plan.kv_tile_indices[:3] == (0, 1, 0)
    assert plan.o_indptr == (0, 4, 4, 4, 5)
    assert plan.merge_indptr == (0, 2, 4, 5, 5)


def test_fa2_paged_plan_reference_sliding_window_and_overflow():
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        compute_fa2_paged_plan_reference,
    )

    page_table = [[0, 1, 2, 3, 4, 5, 6, 7]]
    plan = compute_fa2_paged_plan_reference(
        page_table,
        cache_seqlens=[512],
        cu_seqlens_q=[0, 1],
        page_size=64,
        gqa_group=4,
        cta_tile_q=16,
        padded_batch_size=8,
        total_num_rows=1,
        window_left=64,
        split_kv=True,
    )
    # Window covers ceil((64 + 16) / 64) = 2 pages, matching min_chunk=2 -> 1 CTA.
    assert sum(plan.valid_mask) == 1
    assert plan.kv_chunk_size == 128

    with pytest.raises(ValueError, match="padded_batch_size"):
        compute_fa2_paged_plan_reference(
            [[0], [1]],
            cache_seqlens=[64, 64],
            cu_seqlens_q=[0, 1, 2],
            page_size=64,
            gqa_group=4,
            cta_tile_q=16,
            padded_batch_size=1,
            total_num_rows=2,
            split_kv=False,
        )


def test_paged_kv_write_validates_shapes():
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import paged_kv_write

    k = torch.zeros((2, 4, 96), dtype=torch.bfloat16)
    v = torch.zeros((2, 4, 96), dtype=torch.bfloat16)
    kc = torch.zeros((4, 16, 4, 96), dtype=torch.bfloat16)
    vc = torch.zeros((4, 16, 4, 96), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="power-of-two"):
        paged_kv_write(k, v, kc, vc, slots)

    k2 = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    v2 = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    kc2 = torch.zeros((4, 16, 4, 64), dtype=torch.bfloat16)
    vc2 = torch.zeros((4, 16, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="slot_mapping"):
        paged_kv_write(k2, v2, kc2, vc2, torch.tensor([0], dtype=torch.int32))


# ---------------------------------------------------------------------------
# Linear contracts (Dense cuBLAS + Humming capability contract)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_prepared_dense_linear_cpu_parity_and_caller_output(dtype_name, with_bias):
    import torch
    from hyperflare_ampere_ada_recipes.components.linear import (
        DenseLinearWeight,
        PreparedDenseLinear,
        prepare_linear,
    )

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(0)
    w = torch.randn((32, 64), dtype=dtype)
    b = torch.randn((32,), dtype=dtype) if with_bias else None
    linear = prepare_linear(DenseLinearWeight(w, b), persist=False)
    assert isinstance(linear, PreparedDenseLinear)

    x = torch.randn((3, 5, 64), dtype=dtype)
    out = torch.empty((3, 5, 32), dtype=dtype)
    ret = linear(x, output=out)
    assert ret is out
    ref = torch.nn.functional.linear(x, w, b)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    empty_x = torch.empty((0, 64), dtype=dtype)
    assert linear(empty_x).shape == (0, 32)


def test_dense_linear_rejects_bad_inputs():
    import torch
    from hyperflare_ampere_ada_recipes.components.linear import (
        DenseLinearWeight,
        PreparedDenseLinear,
    )

    w = torch.randn((16, 32), dtype=torch.bfloat16)
    linear = PreparedDenseLinear(w, persist=False)
    with pytest.raises(ValueError, match="expected input"):
        linear(torch.randn((4, 16), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        bad_out = torch.empty((16, 4), dtype=torch.bfloat16).t()
        linear(torch.randn((4, 32), dtype=torch.bfloat16), output=bad_out)
    with pytest.raises(ValueError, match="dtype"):
        DenseLinearWeight(torch.randn((8, 8), dtype=torch.float32))


def test_humming_capability_and_weight_contracts():
    import torch
    from hyperflare_ampere_ada_recipes.components.linear import (
        HummingLinearWeight,
        validate_humming_capability_contract,
    )

    for cap in ((8, 0), (8, 6), (8, 9)):
        validate_humming_capability_contract(
            a_dtype_str="bfloat16",
            b_dtype_str="uint4",
            c_dtype_str="bfloat16",
            shape_n=256,
            shape_k=256,
            capability=cap,
        )
        validate_humming_capability_contract(
            a_dtype_str="int8",
            b_dtype_str="int8",
            c_dtype_str="bfloat16",
            shape_n=256,
            shape_k=256,
            capability=cap,
        )

    validate_humming_capability_contract(
        a_dtype_str="float8e4m3",
        b_dtype_str="float8e4m3",
        c_dtype_str="bfloat16",
        shape_n=256,
        shape_k=256,
        capability=(8, 9),
    )
    for ampere in ((8, 0), (8, 6)):
        with pytest.raises(ValueError, match="Ada SM89"):
            validate_humming_capability_contract(
                a_dtype_str="float8e4m3",
                b_dtype_str="float8e4m3",
                c_dtype_str="bfloat16",
                shape_n=256,
                shape_k=256,
                capability=ampere,
            )

    with pytest.raises(ValueError, match="output dtype"):
        validate_humming_capability_contract(
            a_dtype_str="bfloat16",
            b_dtype_str="uint4",
            c_dtype_str="float32",
            shape_n=256,
            shape_k=256,
            capability=(8, 6),
        )

    with pytest.raises(ValueError, match="power of two"):
        HummingLinearWeight(
            shape_n=64,
            shape_k=64,
            weight=torch.zeros((64, 8), dtype=torch.int32),
            weight_scale=torch.ones((1, 64), dtype=torch.bfloat16),
            weight_schema={"weight_bits": 4},
            hadamard_block_size=48,
        )


# ---------------------------------------------------------------------------
# MoE routing & dense expert contracts
# ---------------------------------------------------------------------------


def test_align_moe_routes_reference_and_inactive_rows():
    from hyperflare_ampere_ada_recipes.components.moe import (
        align_moe_routes_reference,
        max_padded_moe_tokens,
    )

    ref = align_moe_routes_reference(
        [[2, 0], [-1, -1], [0, 3]],
        num_experts=4,
        block_size=4,
    )
    assert ref.num_tokens_padded == 12
    assert ref.expert_ids[:3] == (0, 2, 3)
    assert ref.sorted_ids[:12] == (1, 4, 6, 6, 0, 6, 6, 6, 5, 6, 6, 6)
    assert max_padded_moe_tokens(num_tokens=3, top_k=2, num_experts=4, block_size=4) == 20

    all_inactive = align_moe_routes_reference([[-1, -1], [99, -2]], num_experts=4, block_size=4)
    assert all_inactive.num_tokens_padded == 0


def test_resolve_indexed_block_m():
    from hyperflare_ampere_ada_recipes.components.moe import resolve_indexed_block_m

    assert resolve_indexed_block_m({"block_shape": (64, 128, 64)}, shape_m=16) == 64
    intervals = [
        [0, 16, {"block_shape": (16, 128, 64)}],
        [16, 128, {"block_shape": (64, 128, 64)}],
    ]
    assert resolve_indexed_block_m(intervals, shape_m=8) == 16
    assert resolve_indexed_block_m(intervals, shape_m=32) == 64


def test_prepared_dense_moe_cpu_parity_and_inactive_zeroing():
    import torch
    from hyperflare_ampere_ada_recipes.components.moe import (
        DenseMoEWeight,
        HummingMoEWeight,
        PreparedDenseMoE,
    )

    torch.manual_seed(1)
    w = torch.randn((4, 16, 32), dtype=torch.bfloat16)
    b = torch.randn((4, 16), dtype=torch.bfloat16)
    moe = PreparedDenseMoE(DenseMoEWeight(w, b), persist=False)

    x = torch.randn((3, 32), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[1, 3], [-1, 0], [2, -1]], dtype=torch.int32)
    out = torch.full((3, 2, 16), 7.0, dtype=torch.bfloat16)
    ret = moe(x, topk_ids, output=out)
    assert ret is out

    for t in range(3):
        for k in range(2):
            eid = int(topk_ids[t, k])
            if eid < 0:
                assert torch.all(out[t, k] == 0)
            else:
                expected = torch.nn.functional.linear(x[t], w[eid], b[eid])
                torch.testing.assert_close(out[t, k], expected, atol=1e-2, rtol=1e-2)

    with pytest.raises(ValueError, match="positive"):
        HummingMoEWeight(
            num_experts=0,
            shape_n=64,
            shape_k=64,
            weight=torch.zeros((1,), dtype=torch.int32),
            weight_scale=torch.ones((1,), dtype=torch.bfloat16),
            weight_schema={"weight_bits": 4},
        )
