# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in SM80/SM86/SM89 CUDA numerical parity and CUDA-graph stability tests for Mistral 5.

Skipped unless ``FLARE_RUN_CUDA_TESTS=1`` is set on an Ampere (SM80/SM86) or
Ada Lovelace (SM89) GPU. Imports PyTorch lazily inside test functions so
offline CPU test collection keeps GPU runtimes out of ``sys.modules``.
"""

from __future__ import annotations

import math
import os

import pytest

from hyperflare_ampere_ada_recipes.components.capabilities import is_ampere_or_ada


def _require_sm8x_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM80/SM86/SM89 Mistral 5 CUDA parity tests")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    if not is_ampere_or_ada(cap):
        pytest.skip(f"requires SM80/SM86/SM89 GPU, found SM{cap[0]}{cap[1]}")
    return device


def _hadamard_128_matrix(device):
    """Build the exact orthonormal 128x128 Sylvester Hadamard matrix in FP32."""
    import torch

    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(128.0)


def _apply_h128_ref(x, h128):
    """Apply block-128 orthonormal Walsh-Hadamard transform along the last dimension in FP32."""
    shape = x.shape
    return (x.float().reshape(-1, shape[-1] // 128, 128) @ h128.T).reshape(shape)


def _clamped_relu2_bf16_ref(x, clamp_scale: float):
    """Exact BF16-rounded clamped squared-ReLU reference matching Hadamard/MoE bridge kernels."""
    import torch

    x_f32 = x.float()
    clamped = (clamp_scale * torch.tanh(x_f32 / clamp_scale)).to(torch.bfloat16).float()
    pos = torch.where(x_f32 > 0.0, clamped, torch.zeros_like(clamped))
    return (pos * pos).to(torch.bfloat16).float()


def _mul1_decode_window_f16_ref(windows_u16):
    """Decode uint16/int64 MUL1 16-bit windows to FP16 values using the exact 0x83DCD12D law."""
    import torch

    w = windows_u16.to(torch.int64) & 0xFFFF
    prod = (w * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    )
    h = (1024 + bsum).to(torch.float32)
    # 0x1eee in FP16 = 0.00676727294921875; 0xc931 in FP16 = -10.3828125.
    return (h * 0.00676727294921875 + (-10.3828125)).to(torch.float16)


def _dequant_trellis_t256_mul1_ref(trellis_i16, bits: int | float):
    """Pure-PyTorch FP32 reference decoder for EXL3 MUL1 ``[K//16, N//16, 16*bits]`` trellis tiles."""
    import torch

    k_tiles, n_tiles, tile_i16 = map(int, trellis_i16.shape)
    half_bits = int(round(2 * float(bits)))
    assert tile_i16 == 8 * half_bits
    ring_u32 = 4 * half_bits
    ring_bits = 32 * ring_u32

    # View each tile as [num_tiles, ring_u32] uint32 words in CPU int64 for exact bit shifts.
    words = (
        trellis_i16.detach()
        .cpu()
        .contiguous()
        .view(torch.int32)
        .reshape(k_tiles * n_tiles, ring_u32)
        .to(torch.int64)
        & 0xFFFFFFFF
    )
    # Expand to big-endian ring bits [num_tiles, ring_bits].
    shifts = torch.arange(31, -1, -1, dtype=torch.int64)
    bits_be = ((words.unsqueeze(-1) >> shifts) & 1).reshape(k_tiles * n_tiles, ring_bits)

    is_half = half_bits % 2 == 1
    ka = half_bits // 2
    end_bits = []
    for code in range(256):
        if is_half:
            pair, rem = divmod(code, 2)
            end_bits.append((pair + 1) * half_bits if rem == 1 else pair * half_bits + ka)
        else:
            end_bits.append((code + 1) * int(bits))

    end_t = torch.tensor(end_bits, dtype=torch.int64)
    win_offsets = torch.arange(-16, 0, dtype=torch.int64)
    gather_idx = (end_t[:, None] + win_offsets[None, :]) % ring_bits  # [256, 16]
    bit_slices = bits_be[:, gather_idx]  # [num_tiles, 256, 16]
    powers = (1 << torch.arange(15, -1, -1, dtype=torch.int64)).view(1, 1, 16)
    windows = (bit_slices * powers).sum(dim=-1)  # [num_tiles, 256]
    vals = _mul1_decode_window_f16_ref(windows).float()  # [num_tiles, 256]

    # Map each lane l in 0..31 and weight j in 0..7 to its (k_local, n_local) MMA coordinate.
    w_tiles = torch.empty((k_tiles * n_tiles, 16, 16), dtype=torch.float32)
    for lane in range(32):
        gid = lane >> 2
        t4 = lane & 3
        coords = (
            (2 * t4, gid),
            (2 * t4 + 1, gid),
            (2 * t4 + 8, gid),
            (2 * t4 + 9, gid),
            (2 * t4, gid + 8),
            (2 * t4 + 1, gid + 8),
            (2 * t4 + 8, gid + 8),
            (2 * t4 + 9, gid + 8),
        )
        for j, (kl, nl) in enumerate(coords):
            w_tiles[:, kl, nl] = vals[:, 8 * lane + j]

    # Reshape [k_tiles, n_tiles, 16, 16] -> [K, N].
    return (
        w_tiles.view(k_tiles, n_tiles, 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(k_tiles * 16, n_tiles * 16)
        .to(device=trellis_i16.device)
    )


def _exl3_linear_ref(x, trellis_i16, suh, svh, bits: int | float, h128):
    """Pure-PyTorch FP32 reference for ``(H128(x * suh) @ W_trellis) @ H128 * svh``."""
    w_mat = _dequant_trellis_t256_mul1_ref(trellis_i16, bits)  # [K, N]
    x_rot = _apply_h128_ref(x.float() * suh.float(), h128)
    y_rot = x_rot @ w_mat
    return _apply_h128_ref(y_rot, h128) * svh.float()


def _make_random_exl3_weight(k: int, n: int, bits: int | float, device, *, generator):
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight

    tile_i16 = int(round(16 * float(bits)))
    trellis = torch.randint(
        -(1 << 15), 1 << 15, (k // 16, n // 16, tile_i16), dtype=torch.int16, device=device, generator=generator
    )
    suh = (torch.randint(0, 2, (k,), device=device, generator=generator).float() * 2.0 - 1.0).to(torch.float16)
    svh = (torch.randn((n,), device=device, generator=generator) * 0.25).to(torch.float16)
    return EXL3TrellisWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        in_features=k,
        out_features=n,
        codebook="mul1",
    )


# ---------------------------------------------------------------------------
# 1. Hadamard-128 & fused expert pre / clamped-ReLU^2 bridge / post-reduce
# ---------------------------------------------------------------------------


def test_hadamard_128_and_expert_pipeline_parity_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.hadamard import (
        had_r_128,
        had_r_128_expert_clamped_relu2_bridge,
        had_r_128_expert_post_reduce,
        had_r_128_expert_pre,
    )

    gen = torch.Generator(device=device).manual_seed(101)
    h128 = _hadamard_128_matrix(device)

    # Dense had_r_128 with pre_scale, post_scale, and scalar factor across mixed BF16/FP16.
    x = torch.randn((5, 256), dtype=torch.bfloat16, device=device, generator=gen)
    pre_s = torch.randn((256,), dtype=torch.float16, device=device, generator=gen)
    post_s = torch.randn((256,), dtype=torch.float16, device=device, generator=gen)
    out = torch.empty((5, 256), dtype=torch.float16, device=device)
    had_r_128(x, out, pre_scale=pre_s, post_scale=post_s, scale=0.75)
    ref = _apply_h128_ref(x.float() * pre_s.float(), h128) * 0.75 * post_s.float()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)

    # Expert pre + clamped_relu2 bridge + post_reduce with inactive (-1) routes.
    t_rows, top_k, num_e, k_dim, inter_dim = 4, 2, 5, 256, 256
    hidden = torch.randn((t_rows, k_dim), dtype=torch.bfloat16, device=device, generator=gen)
    w1_suh = torch.randn((num_e, k_dim), dtype=torch.float16, device=device, generator=gen)
    w1_svh = torch.randn((num_e, inter_dim), dtype=torch.float16, device=device, generator=gen)
    w2_suh = torch.randn((num_e, inter_dim), dtype=torch.float16, device=device, generator=gen)
    w2_svh = torch.randn((num_e, k_dim), dtype=torch.float16, device=device, generator=gen)
    topk_ids = torch.tensor([[0, 3], [-1, 2], [4, -1], [-1, -1]], dtype=torch.int32, device=device)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.0, 1.0], [0.75, 0.25], [0.5, 0.5]], dtype=torch.float32, device=device
    )

    pre_out = torch.full((t_rows * top_k, k_dim), 9.0, dtype=torch.float16, device=device)
    had_r_128_expert_pre(hidden, pre_out, w1_suh, topk_ids)
    for t in range(t_rows):
        for k in range(top_k):
            r = t * top_k + k
            e = int(topk_ids[t, k].item())
            if e < 0:
                assert torch.all(pre_out[r] == 0)
            else:
                ref_r = _apply_h128_ref(hidden[t].float() * w1_suh[e].float(), h128)
                torch.testing.assert_close(pre_out[r].float(), ref_r, atol=2e-2, rtol=2e-2)

    w1_act_in = torch.randn((t_rows * top_k, inter_dim), dtype=torch.float16, device=device, generator=gen)
    bridge_out = torch.full_like(w1_act_in, 9.0)
    clamp_scale = 16.0
    had_r_128_expert_clamped_relu2_bridge(
        w1_act_in, bridge_out, w1_svh, w2_suh, topk_ids, clamp_scale=clamp_scale
    )
    for t in range(t_rows):
        for k in range(top_k):
            r = t * top_k + k
            e = int(topk_ids[t, k].item())
            if e < 0:
                assert torch.all(bridge_out[r] == 0)
            else:
                post_w1 = _apply_h128_ref(w1_act_in[r].float(), h128) * w1_svh[e].float()
                act = _clamped_relu2_bf16_ref(post_w1, clamp_scale)
                ref_b = _apply_h128_ref(act * w2_suh[e].float(), h128)
                torch.testing.assert_close(bridge_out[r].float(), ref_b, atol=5e-2, rtol=5e-2)

    w2_in = torch.randn((t_rows * top_k, k_dim), dtype=torch.float16, device=device, generator=gen)
    post_out = torch.full((t_rows, k_dim), 9.0, dtype=torch.bfloat16, device=device)
    had_r_128_expert_post_reduce(w2_in, post_out, w2_svh, topk_ids, topk_weights)
    for t in range(t_rows):
        ref_t = torch.zeros((k_dim,), dtype=torch.float32, device=device)
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if e >= 0:
                r = t * top_k + k
                ref_t += _apply_h128_ref(w2_in[r].float(), h128) * w2_svh[e].float() * topk_weights[t, k]
        torch.testing.assert_close(post_out[t].float(), ref_t, atol=3e-2, rtol=3e-2)


# ---------------------------------------------------------------------------
# 2. exl3_small_m_gemv (M=1, 4, 8) & TrellisProjection (M=1, 4, 16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [1, 1.5, 2, 4, 5])
@pytest.mark.parametrize("m_rows", [1, 4, 8])
def test_exl3_small_m_gemv_parity_cuda(bits, m_rows):
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        compile_small_m_gemv,
        get_small_m_counters,
        run_small_m_gemv,
    )

    gen = torch.Generator(device=device).manual_seed(200 + m_rows * 17 + int(bits * 10))
    k_dim, n_dim = 256, 256
    h128 = _hadamard_128_matrix(device)
    weight = _make_random_exl3_weight(k_dim, n_dim, bits, device, generator=gen)
    x = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.25

    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    compiled = compile_small_m_gemv(m_rows, k_dim, n_dim, bits, "bfloat16", "bfloat16", sms, device.index)
    partials = torch.empty((compiled.required_partials_elements,), dtype=torch.float32, device=device)
    counters = get_small_m_counters(device, n_dim // 128)
    out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=device)

    run_small_m_gemv(x, weight, compiled=compiled, partials=partials, counters=counters, output=out)
    ref = _exl3_linear_ref(x, weight.trellis, weight.suh, weight.svh, bits, h128)
    torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    ("bits", "m_rows"),
    [
        (1, 1),
        (1, 4),
        (1.5, 1),
        (1.5, 4),
        (1.5, 16),
        (2, 1),
        (2, 4),
        (2, 16),
        (4, 1),
        (4, 16),
        (5, 4),
        (5, 16),
    ],
)
def test_trellis_projection_parity_cuda(bits, m_rows):
    device = _require_sm8x_cuda()
    import torch
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        TrellisProjection,
        release_exl3_session_state,
    )

    gen = torch.Generator(device=device).manual_seed(300 + m_rows * 19 + int(bits * 10))
    k_dim, n_dim = 256, 256
    h128 = _hadamard_128_matrix(device)
    weight = _make_random_exl3_weight(k_dim, n_dim, bits, device, generator=gen)
    x = torch.randn((m_rows, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        proj = TrellisProjection(x, weight, out, session=session, name=f"test_proj_k{bits}_m{m_rows}")
        if getattr(session, "_requests", None):
            session.tune()
        proj(x)
        ref = _exl3_linear_ref(x, weight.trellis, weight.suh, weight.svh, bits, h128)
        torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)
        release_exl3_session_state(session)


# ---------------------------------------------------------------------------
# 3. exl3_small_m_moe & PreparedEXL3MixedRateRoutedExperts (incl. K=1 & -1)
# ---------------------------------------------------------------------------


def _routed_experts_ref(hidden, experts_list, topk_ids, topk_weights, clamp_scale: float, h128):
    """Pure-PyTorch FP32 reference for clamped-ReLU^2 routed EXL3 MoE across mixed bitrates."""
    import torch

    t_rows, h_dim = hidden.shape
    top_k = topk_ids.shape[1]
    out = torch.zeros((t_rows, h_dim), dtype=torch.float32, device=hidden.device)
    for t in range(t_rows):
        for k in range(top_k):
            e = int(topk_ids[t, k].item())
            if e < 0:
                continue
            w1_t, w1_suh, w1_svh, w1_b, w2_t, w2_suh, w2_svh, w2_b = experts_list[e]
            y1 = _exl3_linear_ref(hidden[t : t + 1], w1_t, w1_suh, w1_svh, w1_b, h128)
            act = _clamped_relu2_bf16_ref(y1, clamp_scale)
            y2 = _exl3_linear_ref(act.to(torch.bfloat16), w2_t, w2_suh, w2_svh, w2_b, h128)
            out[t] += y2.squeeze(0) * topk_weights[t, k]
    return out


def _check_routed_parity(op, inputs, pristine, output, experts, clamp_scale, h128):
    import torch

    # W4A16 can finalize lazily and zero its bound inputs during warmup.
    op(*inputs)
    for dst, src in zip(inputs, pristine, strict=True):
        dst.copy_(src)
    output.fill_(float("nan"))
    op(*inputs)
    hidden, ids, weights = pristine
    expected = _routed_experts_ref(hidden, experts, ids, weights, clamp_scale, h128)
    active = (ids >= 0).any(dim=1)
    assert active.any()
    assert torch.isfinite(output).all()
    assert (output[active] != 0).any(dim=1).all()
    assert (output[~active] == 0).all()
    torch.testing.assert_close(output.float(), expected, atol=1e-1, rtol=1e-1)


def _check_decode_destinations(op, expected):
    """Replay strided and misaligned copies through the shared output buffer."""
    import torch

    # A storage slice has its own base address. Its tensor offset can be zero
    # even when the first element is two bytes past an aligned allocation.
    backing = expected.new_full((expected.numel() + 2,), -17)
    sliced = expected.new_empty(0).set_(
        backing.untyped_storage()[2:-2], 0, expected.shape, expected.stride()
    )
    assert sliced.is_contiguous() and sliced.storage_offset() == 0
    assert sliced.data_ptr() % 16 == 2
    wide = expected.new_full((op.tokens, 2 * op.hidden_size), -17)
    for dst in (sliced, wide[:, ::2]):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op(output=dst)
        assert result is dst
        dst.fill_(float("nan"))
        op._bucket_out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(dst, expected)
        assert torch.equal(op._bucket_out, expected)
    assert backing[0].item() == backing[-1].item() == -17
    assert torch.all(wide[:, 1::2] == -17)


def _check_decode_addition_order(op):
    """Make the FP32 association observable after conversion to FP16."""
    import torch
    from ignition.preparation.triton import launch_triton
    from hyperflare_ampere_ada_recipes.components.exl3 import _reduce_mixed_rate_buckets_fp32_kernel

    # Even lanes lose the small term if either large term absorbs it first.
    # Odd lanes lose the unit increment if the accumulator rounds to FP16.
    values = ((32768, 2048), (-32768, 1), (2**-11, -2048))
    op._batched_bucket_counts.fill_(1)
    for plane, (even, odd) in zip(op._batched_bucket_out, values, strict=True):
        plane[:, ::2].fill_(even)
        plane[:, 1::2].fill_(odd)
    dst = torch.empty_like(op._bucket_out)
    launch_triton(
        _reduce_mixed_rate_buckets_fp32_kernel,
        op._batched_reduce_compiled,
        (op._batched_bucket_out, op._batched_bucket_counts, dst),
        op._batched_reduce_grid,
        **op._batched_reduce_opts,
    )
    assert torch.all(dst[:, ::2] == 2**-11)
    assert torch.all(dst[:, 1::2] == 1)



def _check_mixed_decode_replay(dispatcher, weights, inputs, session):
    import torch

    hidden, _, _ = inputs
    ids = hidden.new_tensor([[0, 1, 2], [2, 3, 1], [1, -1, 3], [-1, -1, -1]], dtype=torch.int32)
    routes = hidden.new_full(ids.shape, 1 / 3, dtype=torch.float32)
    storage = hidden.new_empty(hidden.numel() + 1, dtype=torch.float16)
    output = storage[1:].view_as(hidden)
    op = dispatcher(hidden, weights, ids, routes, output, session=session, name="decode")
    assert op._use_batched_small_m and not op._needs_fp32_bucket_accum
    op._finalize()
    assert not op._views_stale()

    def views():
        return (op._batched_bucket_ids, op._batched_bucket_weights, op._batched_bucket_counts,
                op._batched_bucket_out, op._bucket_out)

    old = views()
    larger = dispatcher(
        hidden.repeat(2, 1), weights, ids.repeat(2, 1), routes.repeat(2, 1),
        output.repeat(2, 1), session=session, name="decode_larger",
    )
    assert larger._pool is op._pool and op._views_stale()
    op()
    assert not op._views_stale()
    pool = op._pool
    buffers = (pool.batched_bucket_ids, pool.batched_bucket_weights, pool.batched_bucket_counts,
               pool.batched_bucket_out_by_dtype[output.dtype], pool.bucket_out_by_dtype[output.dtype])
    for prev, bound, backing in zip(old, views(), buffers, strict=True):
        assert prev.data_ptr() != bound.data_ptr() == backing.data_ptr()

    active = ids.clone()
    aligned = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(output=aligned)
    for pattern in (active.new_full(active.shape, -1), active):
        ids.copy_(pattern)
        op._batched_bucket_out.fill_(float("nan"))
        op._batched_bucket_counts.fill_(-1)
        graph.replay()
        expected = torch.zeros_like(output, dtype=torch.float32)
        partial = torch.empty_like(output)
        for index, bucket in enumerate(op._bucket_ops):
            hit = (ids >= 0) & (weights.expert_to_bucket[ids.clamp_min(0)] == index)
            counts = hit.sum(dim=1, dtype=torch.int32)
            assert torch.equal(op._batched_bucket_counts[index], counts)
            local = torch.where(hit, weights.expert_to_slot[ids.clamp_min(0)], -1)
            bucket(hidden, local, torch.where(hit, routes, 0.0), output=partial, token_active_counts=counts)
            # Empty buckets can leave their output untouched.
            expected.add_(torch.where(counts[:, None] > 0, partial, 0.0))
        assert torch.equal(aligned, expected.half())
    assert torch.equal(output, aligned)
    _check_decode_destinations(op, aligned)
    _check_decode_addition_order(op)


@pytest.mark.parametrize(
    ("t_rows", "layout"),
    [(1, "mixed"), (4, "mixed"), (8, "mixed")]
    + [(rows, layout) for rows in (16, 32) for layout in ("mixed", "packed", "uniform")],
)
def test_exl3_small_m_moe_and_mixed_rate_routed_experts_parity_cuda(t_rows, layout):
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateRoutedExpertsWeight,
        EXL3RoutedExpertsWeight,
        PreparedEXL3MixedRateRoutedExperts,
        PreparedEXL3RoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_moe import (
        choose_moe_small_m_schedule,
        compile_moe_small_m_w1_bridge,
        compile_moe_small_m_w2_reduce,
        get_moe_small_m_counters,
        run_moe_small_m,
    )

    gen = torch.Generator(device=device).manual_seed(400 + t_rows)
    h_dim, inter_dim, top_k = 256, 256, 2
    clamp_scale = 16.0
    h128 = _hadamard_128_matrix(device)

    # Four experts spanning three buckets including K=1 / 1.5 (1.25 bpw average) and (1.5, 2) and (2, 2).
    bucket_specs = [
        (1, 1.5, [0, 3]),
        (1.5, 2, [1]),
        (2, 2, [2]),
    ]
    if layout == "packed":
        bucket_specs = [(3, 3, [0, 3]), (3.5, 3.5, [1, 2])]
    elif layout == "uniform":
        bucket_specs = [(3, 3, [0, 1, 2, 3])]
    num_experts = 4
    packed_w1_suh = torch.empty((num_experts, h_dim), dtype=torch.float16, device=device)
    packed_w1_svh = torch.empty((num_experts, inter_dim), dtype=torch.float16, device=device)
    packed_w2_suh = torch.empty((num_experts, inter_dim), dtype=torch.float16, device=device)
    packed_w2_svh = torch.empty((num_experts, h_dim), dtype=torch.float16, device=device)
    e2b = torch.empty((num_experts,), dtype=torch.int32, device=device)
    e2s = torch.empty((num_experts,), dtype=torch.int32, device=device)
    e2p = torch.empty((num_experts,), dtype=torch.int32, device=device)

    experts_ref = [None] * num_experts
    buckets = []
    offset = 0
    for b_idx, (w1_b, w2_b, members) in enumerate(bucket_specs):
        bn = len(members)
        w1_t_list, w2_t_list = [], []
        for slot, e_id in enumerate(members):
            w1 = _make_random_exl3_weight(h_dim, inter_dim, w1_b, device, generator=gen)
            w2 = _make_random_exl3_weight(inter_dim, h_dim, w2_b, device, generator=gen)
            w1_t_list.append(w1.trellis)
            w2_t_list.append(w2.trellis)
            p_idx = offset + slot
            packed_w1_suh[p_idx].copy_(w1.suh)
            packed_w1_svh[p_idx].copy_(w1.svh)
            packed_w2_suh[p_idx].copy_(w2.suh)
            packed_w2_svh[p_idx].copy_(w2.svh)
            e2b[e_id] = b_idx
            e2s[e_id] = slot
            e2p[e_id] = p_idx
            experts_ref[e_id] = (w1.trellis, w1.suh, w1.svh, w1_b, w2.trellis, w2.suh, w2.svh, w2_b)

        buckets.append(
            EXL3RoutedExpertsWeight(
                w1_trellis=torch.stack(w1_t_list, dim=0).contiguous(),
                w1_suh=packed_w1_suh[offset : offset + bn],
                w1_svh=packed_w1_svh[offset : offset + bn],
                w2_trellis=torch.stack(w2_t_list, dim=0).contiguous(),
                w2_suh=packed_w2_suh[offset : offset + bn],
                w2_svh=packed_w2_svh[offset : offset + bn],
                w1_bits=w1_b,
                w2_bits=w2_b,
                num_experts=bn,
                hidden_size=h_dim,
                intermediate_size=inter_dim,
                clamp_scale=clamp_scale,
                codebook="mul1",
            )
        )
        offset += bn

    mixed_weights = EXL3MixedRateRoutedExpertsWeight(
        buckets=tuple(buckets),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=num_experts,
        hidden_size=h_dim,
        intermediate_size=inter_dim,
        clamp_scale=clamp_scale,
        codebook="mul1",
        expert_to_packed=e2p,
        packed_w1_suh=packed_w1_suh,
        packed_w1_svh=packed_w1_svh,
        packed_w2_suh=packed_w2_suh,
        packed_w2_svh=packed_w2_svh,
    )

    hidden = torch.randn((t_rows, h_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    # Include both active routes across all buckets and inactive -1 routes.
    ids_list = []
    for t in range(t_rows):
        if t == t_rows - 1 and t_rows > 1:
            ids_list.append([-1, -1])
        elif t % 3 == 0:
            ids_list.append([0, 2])
        elif t % 3 == 1:
            ids_list.append([-1, 3])
        else:
            ids_list.append([1, 0])
    topk_ids = torch.tensor(ids_list, dtype=torch.int32, device=device)
    topk_weights = torch.full((t_rows, top_k), 0.5, dtype=torch.float32, device=device)

    # Direct exl3_small_m_moe check on bucket 0 (K=1 / 1.5) for T <= 8.
    if t_rows <= 8:
        b0 = buckets[0]
        b0_ids = torch.where(topk_ids == 0, 0, torch.where(topk_ids == 3, 1, -1)).to(torch.int32)
        sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        w1_wk, w2_wk, w2_sk = choose_moe_small_m_schedule(t_rows, h_dim, inter_dim, top_k, sms)
        w1_c = compile_moe_small_m_w1_bridge(h_dim, inter_dim, top_k, b0.w1_bits, "bfloat16", device.index, warps_k=w1_wk)
        w2_c = compile_moe_small_m_w2_reduce(inter_dim, h_dim, top_k, b0.w2_bits, "bfloat16", device.index, warps_k=w2_wk, split_k=w2_sk)
        w2_in = torch.empty((t_rows * top_k, inter_dim), dtype=torch.float16, device=device)
        partials = torch.empty((t_rows * top_k * w2_sk, h_dim), dtype=torch.float32, device=device)
        counters = get_moe_small_m_counters(device, min_slots=t_rows * (h_dim // 128))
        out_b0 = torch.empty((t_rows, h_dim), dtype=torch.bfloat16, device=device)
        run_moe_small_m(
            hidden=hidden,
            w1_suh=b0.w1_suh,
            w1_trellis=b0.w1_trellis,
            w1_svh=b0.w1_svh,
            w2_suh=b0.w2_suh,
            w2_trellis=b0.w2_trellis,
            w2_svh=b0.w2_svh,
            topk_ids=b0_ids,
            topk_weights=topk_weights,
            w2_in=w2_in,
            partials=partials,
            counters=counters,
            output=out_b0,
            clamp_scale=clamp_scale,
            w1_compiled=w1_c,
            w2_compiled=w2_c,
        )
        b0_ref = _routed_experts_ref(
            hidden, [experts_ref[0], experts_ref[3]], b0_ids, topk_weights, clamp_scale, h128
        )
        torch.testing.assert_close(out_b0.float(), b0_ref, atol=8e-2, rtol=8e-2)

    # Cover the 16-row decode limit and both W4A16 dispatchers above it.
    from ignition.preparation.tuning import RecordedPreparationSession

    inputs = (hidden, topk_ids, topk_weights)
    pristine = tuple(t.clone() for t in inputs)
    out_mixed = torch.empty((t_rows, h_dim), dtype=torch.bfloat16, device=device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        dispatcher = PreparedEXL3RoutedExperts if layout == "uniform" else PreparedEXL3MixedRateRoutedExperts
        op = dispatcher(
            hidden,
            buckets[0] if layout == "uniform" else mixed_weights,
            topk_ids,
            topk_weights,
            out_mixed,
            session=session,
            name=f"test_mixed_moe_t{t_rows}",
        )
        if getattr(session, "_requests", None):
            session.tune()
        if layout == "uniform":
            assert op._use_small_m == (t_rows <= 16)
        elif t_rows <= 16:
            assert op._use_batched_small_m and not op._needs_fp32_bucket_accum
        elif layout == "packed":
            assert op._hoist_hadamard
        else:
            assert op._needs_fp32_bucket_accum
        _check_routed_parity(op, inputs, pristine, out_mixed, experts_ref, clamp_scale, h128)
        if layout == "mixed" and t_rows == 4:
            _check_mixed_decode_replay(dispatcher, mixed_weights, pristine, session)
        release_exl3_session_state(session)


# ---------------------------------------------------------------------------
# 4. gdp_prefill_sm8x chunkwise prefill & state update vs FP32 reference
# ---------------------------------------------------------------------------


def _gdp_naive_fp32_ref(q, k, v, a, b, a_log, dt_bias, init_state, cu_seqlens, *, scale, eps):
    """Naive FP32 reference for Gated DeltaProduct recurrence and state update."""
    import torch

    total_t, heads, k_dim = q.shape
    num_h = k.shape[2]
    v_dim = v.shape[3]
    num_seqs = int(cu_seqlens.numel()) - 1
    out = torch.zeros((total_t, heads, v_dim), dtype=torch.float32, device=q.device)
    final_states = init_state.clone().float()

    for s in range(num_seqs):
        start = int(cu_seqlens[s].item())
        end = int(cu_seqlens[s + 1].item())
        state = final_states[s]  # [heads, v_dim, k_dim]
        for t in range(start, end):
            q_t = q[t].float()
            q_hat = q_t * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + eps) * scale
            x_g = a[t].float() + dt_bias.float()
            sp = torch.where(x_g > 20.0, x_g, torch.log1p(torch.exp(x_g.clamp_max(20.0))))
            g_t = -torch.exp(a_log.float()) * sp
            state = state * torch.exp(g_t).view(heads, 1, 1)
            for j in range(num_h):
                k_j = k[t, :, j].float()
                k_hat = k_j * torch.rsqrt((k_j * k_j).sum(dim=-1, keepdim=True) + eps)
                v_j = v[t, :, j].float()
                beta_j = torch.sigmoid(b[t, :, j].float()).view(heads, 1)
                pred = torch.einsum("hvk,hk->hv", state, k_hat)
                delta = beta_j * (v_j - pred)
                state = state + torch.einsum("hv,hk->hvk", delta, k_hat)
            out[t] = torch.einsum("hvk,hk->hv", state, q_hat)
        final_states[s] = state
    return out, final_states


def test_gdp_prefill_sm8x_parity_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components import gdp_prefill_sm8x

    gen = torch.Generator(device=device).manual_seed(501)
    heads, num_h, k_dim, v_dim = 4, 3, 128, 64
    seq_lens = [21, 16]
    total_t = sum(seq_lens)
    max_slots = 4

    q = torch.randn((total_t, heads, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    k = torch.randn((total_t, heads, num_h, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    v = torch.randn((total_t, heads, num_h, v_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    a = torch.randn((total_t, heads), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    b = torch.randn((total_t, heads, num_h), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    a_log = torch.full((heads,), -1.5, dtype=torch.float32, device=device)
    dt_bias = torch.zeros((heads,), dtype=torch.float32, device=device)

    init_state = torch.randn((max_slots, heads, v_dim, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.1
    init_state[0].zero_()
    recurrent_state = init_state.clone()
    cu_seqlens = torch.tensor([0, seq_lens[0], total_t], dtype=torch.int32, device=device)
    init_idx = torch.tensor([1, 2], dtype=torch.int64, device=device)
    final_idx = torch.tensor([1, 2], dtype=torch.int64, device=device)
    num_seqs = torch.tensor([2], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([total_t], dtype=torch.int32, device=device)
    output = torch.empty((total_t, heads, v_dim), dtype=torch.bfloat16, device=device)

    caps = gdp_prefill_sm8x.Caps(
        device=device,
        max_tokens=total_t,
        max_seqs=2,
        max_state_slots=max_slots,
        heads=heads,
        num_householder=num_h,
        qk_l2norm=True,
        fused_gate=True,
        null_state_index=0,
    )
    inv = gdp_prefill_sm8x.invocation_from_tensors(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
    )
    plan = gdp_prefill_sm8x.plan(caps, invocation=inv)
    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    binding = gdp_prefill_sm8x.bind(
        plan,
        scratch=scratch,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
    )
    scale = k_dim**-0.5
    eps = 1e-6
    gdp_prefill_sm8x.run(binding, scale=scale, eps=eps)

    ref_out, ref_states = _gdp_naive_fp32_ref(
        q, k, v, a, b, a_log, dt_bias, init_state[init_idx], cu_seqlens, scale=scale, eps=eps
    )
    torch.testing.assert_close(output.float(), ref_out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(recurrent_state[final_idx], ref_states, atol=3e-2, rtol=3e-2)
    assert torch.all(recurrent_state[0] == 0)


# ---------------------------------------------------------------------------
# 5. dsa_indexer_sm8x (quantize + write index keys + supertile scorer + topk)
# ---------------------------------------------------------------------------


def test_dsa_indexer_sm8x_parity_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.dsa_indexer_sm8x import (
        INDEX_HEAD_DIM,
        INDEX_ROW_BYTES,
        PAGE_SIZE,
        norm_and_write_dsa_index_keys,
        quantize_dsa_queries_and_weights,
        run_sm8x_paged_indexer,
        split_index_k_cache_views,
    )

    gen = torch.Generator(device=device).manual_seed(601)
    num_heads, head_dim = 4, INDEX_HEAD_DIM
    num_pages, kv_tokens, q_rows, topk = 10, 600, 4, 512

    k_raw = torch.randn((kv_tokens, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    ln_w = torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 + 1.0
    ln_b = torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
    index_cache = torch.zeros((num_pages, PAGE_SIZE * INDEX_ROW_BYTES), dtype=torch.uint8, device=device)

    # Permute logical pages into physical pages.
    phys_order = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4]
    slots = torch.tensor(
        [phys_order[t // PAGE_SIZE] * PAGE_SIZE + (t % PAGE_SIZE) for t in range(kv_tokens)],
        dtype=torch.int32,
        device=device,
    )
    norm_and_write_dsa_index_keys(k_raw, slots, index_cache, weight=ln_w, bias=ln_b, eps=1e-6)

    q_raw = torch.randn((q_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    raw_w = torch.randn((q_rows, num_heads), dtype=torch.bfloat16, device=device, generator=gen)
    q_fp8 = torch.empty((q_rows, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    q_weights = torch.empty((q_rows, num_heads), dtype=torch.float32, device=device)
    w_scale = (head_dim**-0.5) * (num_heads**-0.5)
    quantize_dsa_queries_and_weights(q_raw, raw_w, q_fp8, q_weights, weights_scale=w_scale)

    page_table = torch.tensor([phys_order], dtype=torch.int32, device=device).expand(q_rows, num_pages)
    cache_lengths = torch.tensor([540, 576, 600, 520], dtype=torch.int32, device=device)
    out_indices = torch.empty((q_rows, topk), dtype=torch.int32, device=device)
    out_scores = torch.empty((q_rows, topk), dtype=torch.float32, device=device)

    run_sm8x_paged_indexer(
        q_fp8=q_fp8,
        weights=q_weights,
        index_k_cache=index_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        output_indices=out_indices,
        output_scores=out_scores,
    )

    # Pure-PyTorch FP32 reference from the quantized FP8 queries and planar FP8 index cache.
    k_u8, k_scales = split_index_k_cache_views(index_cache)
    k_fp8_flat = torch.empty((kv_tokens, head_dim), dtype=torch.float32, device=device)
    k_sc_flat = torch.empty((kv_tokens,), dtype=torch.float32, device=device)
    for t in range(kv_tokens):
        p = phys_order[t // PAGE_SIZE]
        off = t % PAGE_SIZE
        k_fp8_flat[t] = k_u8[p, off].view(torch.float8_e4m3fn).float()
        k_sc_flat[t] = k_scales[p, off]

    q_f32 = q_fp8.float()
    for row in range(q_rows):
        seq_len = int(cache_lengths[row].item())
        dots = torch.einsum("hd,kd->hk", q_f32[row], k_fp8_flat[:seq_len])
        scores_ref = (torch.relu(dots) * q_weights[row, :, None]).sum(dim=0) * k_sc_flat[:seq_len]
        ref_vals, ref_idx = torch.topk(scores_ref, k=topk, largest=True, sorted=True)
        got_vals = out_scores[row]
        got_idx = out_indices[row]
        assert ((got_idx >= 0) & (got_idx < seq_len)).all()
        torch.testing.assert_close(got_vals.sort(descending=True).values, ref_vals, atol=3e-2, rtol=3e-2)
        # Verify selected indices achieve the reference top-k score threshold.
        gathered_ref = scores_ref[got_idx.long()]
        torch.testing.assert_close(gathered_ref.sort(descending=True).values, ref_vals, atol=3e-2, rtol=3e-2)


# ---------------------------------------------------------------------------
# 6. selected_attention_sm8x (write_fp8_block128_kv + direct & split paged GQA)
# ---------------------------------------------------------------------------


def _selected_attention_fp32_ref(q, k_deq, v_deq, page_table, req_ids, q_pos, selected, *, scale, gate=None):
    """Pure-PyTorch FP32 reference for causal selected-position paged MQA/GQA attention."""
    import torch

    rows, q_heads, head_dim = q.shape
    page_size = k_deq.shape[1]
    kv_heads = k_deq.shape[2]
    gqa = q_heads // kv_heads
    out = torch.zeros((rows, q_heads, head_dim), dtype=torch.float32, device=q.device)
    for r in range(rows):
        req = int(req_ids[r].item())
        pos = int(q_pos[r].item())
        if pos < 0:
            continue
        valid_pos = [int(p) for p in selected[r].tolist() if 0 <= int(p) <= pos]
        if not valid_pos:
            continue
        k_list, v_list = [], []
        for lp in valid_pos:
            phys = int(page_table[req, lp // page_size].item())
            off = lp % page_size
            k_list.append(k_deq[phys, off])
            v_list.append(v_deq[phys, off])
        k_sel = torch.stack(k_list, dim=0).repeat_interleave(gqa, dim=1)  # [S, H, D]
        v_sel = torch.stack(v_list, dim=0).repeat_interleave(gqa, dim=1)
        logits = torch.einsum("hd,shd->hs", q[r].float(), k_sel.float()) * scale
        probs = torch.softmax(logits, dim=-1)
        attn = torch.einsum("hs,shd->hd", probs, v_sel.float())
        if gate is not None:
            g = torch.sigmoid(gate[r].float()).to(torch.bfloat16).float().unsqueeze(-1)
            attn = attn.to(torch.bfloat16).float() * g
        out[r] = attn
    return out


def test_selected_attention_sm8x_fp8_block128_and_direct_split_parity_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.selected_attention_sm8x import (
        launch_selected_paged_gqa_direct,
        launch_sparse_paged_gqa,
        write_fp8_block128_kv,
    )

    gen = torch.Generator(device=device).manual_seed(701)
    q_heads, kv_heads, head_dim = 16, 1, 256
    page_size, num_pages, kv_tokens = 64, 4, 140
    rows, sel_width = 4, 2048

    key_in = torch.randn((kv_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    val_in = torch.randn((kv_tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    key_cache = torch.zeros((num_pages, page_size, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    val_cache = torch.zeros_like(key_cache)
    key_scales = torch.zeros((num_pages, page_size, kv_heads, head_dim // 128), dtype=torch.float32, device=device)
    val_scales = torch.zeros_like(key_scales)

    phys_order = [3, 1, 0, 2]
    slots = torch.tensor(
        [phys_order[t // page_size] * page_size + (t % page_size) for t in range(kv_tokens)],
        dtype=torch.int32,
        device=device,
    )
    write_fp8_block128_kv(key_in, val_in, key_cache, val_cache, key_scales, val_scales, slots)

    # Reconstruct dequantized FP8 block-128 K/V cache for numerical reference.
    k_deq = (key_cache.float().view(num_pages, page_size, kv_heads, 2, 128) * key_scales.unsqueeze(-1)).reshape(
        num_pages, page_size, kv_heads, head_dim
    )
    v_deq = (val_cache.float().view(num_pages, page_size, kv_heads, 2, 128) * val_scales.unsqueeze(-1)).reshape(
        num_pages, page_size, kv_heads, head_dim
    )
    # Check block-128 quantization round-trip accuracy against original BF16 inputs.
    for t in (0, 63, 64, kv_tokens - 1):
        p = phys_order[t // page_size]
        off = t % page_size
        torch.testing.assert_close(k_deq[p, off], key_in[t].float(), atol=0.25, rtol=0.15)
        torch.testing.assert_close(v_deq[p, off], val_in[t].float(), atol=0.25, rtol=0.15)

    q = torch.randn((rows, q_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    page_table = torch.tensor([phys_order], dtype=torch.int32, device=device)
    req_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    q_pos = torch.tensor([60, 100, 139, 10], dtype=torch.int64, device=device)
    selected = torch.full((rows, sel_width), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        count = min(sel_width, int(q_pos[r].item()) + 1)
        selected[r, :count] = torch.arange(count, dtype=torch.int32, device=device)

    scale = head_dim**-0.5
    gate = torch.randn((rows, q_heads), dtype=torch.bfloat16, device=device, generator=gen)
    ref_plain = _selected_attention_fp32_ref(q, k_deq, v_deq, page_table, req_ids, q_pos, selected, scale=scale)
    ref_gated = _selected_attention_fp32_ref(
        q, k_deq, v_deq, page_table, req_ids, q_pos, selected, scale=scale, gate=gate
    )

    # Direct kernel parity.
    out_direct = torch.empty_like(q)
    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=key_cache,
        value_cache=val_cache,
        k_descale=None,
        v_descale=None,
        block_table=page_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=q_pos,
        output=out_direct,
        output_lse=None,
        softmax_scale=scale,
        kv_warps=2,
        key_scales=key_scales,
        value_scales=val_scales,
    )
    torch.testing.assert_close(out_direct.float(), ref_plain, atol=3e-2, rtol=3e-2)

    # Split+merge kernel parity with output gate and LSE.
    splits = 4
    out_split = torch.empty_like(q)
    out_lse = torch.empty((rows, q_heads), dtype=torch.float32, device=device)
    partial_out = torch.empty((rows, splits, q_heads, head_dim), dtype=torch.float32, device=device)
    partial_lse = torch.empty((rows, splits, q_heads), dtype=torch.float32, device=device)
    launch_sparse_paged_gqa(
        query=q,
        key_cache=key_cache,
        value_cache=val_cache,
        block_table=page_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=q_pos,
        output=out_split,
        output_lse=out_lse,
        output_gate=gate,
        partial_output=partial_out,
        partial_lse=partial_lse,
        softmax_scale=scale,
        splits=splits,
        direct=False,
        key_scales=key_scales,
        value_scales=val_scales,
    )
    torch.testing.assert_close(out_split.float(), ref_gated, atol=3e-2, rtol=3e-2)
    assert torch.isfinite(out_lse).all()


# ---------------------------------------------------------------------------
# 7. wide_residual + PreparedGatedRMSNorm + clamped_relu2
# ---------------------------------------------------------------------------


def test_wide_residual_gated_rms_norm_and_clamped_relu2_parity_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_ampere_ada_recipes.recipes.mistral5.mlp import clamped_relu2
    from hyperflare_ampere_ada_recipes.recipes.mistral5.wide_residual import (
        expand_embedding,
        readout_norm,
        write_and_dual_read_norm,
    )

    gen = torch.Generator(device=device).manual_seed(801)
    tokens, streams_n, hidden = 6, 3, 512
    eps = 1e-5
    max_forget = 0.1

    # (a) wide_residual: expand_embedding, write_and_dual_read_norm, readout_norm.
    emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    streams = expand_embedding(emb, num_streams=streams_n)
    for s in range(streams_n):
        torch.testing.assert_close(streams[:, s, :], emb)

    update = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    extra = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    w_logit = torch.randn((streams_n,), dtype=torch.float32, device=device, generator=gen)
    ret_logit = torch.randn((streams_n,), dtype=torch.float32, device=device, generator=gen)
    r_logit1 = torch.randn((streams_n,), dtype=torch.float32, device=device, generator=gen)
    r_logit2 = torch.randn((streams_n,), dtype=torch.float32, device=device, generator=gen)
    nw1 = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 + 1.0
    nw2 = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 + 1.0

    new_s, out1, out2 = write_and_dual_read_norm(
        streams,
        update,
        w_logit,
        ret_logit,
        r_logit1,
        nw1,
        max_forget=max_forget,
        extra_update=extra,
        eps_1=eps,
        read_logit_2=r_logit2,
        norm_weight_2=nw2,
        eps_2=eps,
    )
    assert out2 is not None
    # Compare against CPU reference path in wide_residual.
    ref_s, ref_1, ref_2 = write_and_dual_read_norm(
        streams.cpu(),
        update.cpu(),
        w_logit.cpu(),
        ret_logit.cpu(),
        r_logit1.cpu(),
        nw1.cpu(),
        max_forget=max_forget,
        extra_update=extra.cpu(),
        eps_1=eps,
        read_logit_2=r_logit2.cpu(),
        norm_weight_2=nw2.cpu(),
        eps_2=eps,
    )
    torch.testing.assert_close(new_s.cpu(), ref_s, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out1.cpu(), ref_1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out2.cpu(), ref_2, atol=2e-2, rtol=2e-2)

    readout = readout_norm(new_s, r_logit1, nw1, eps=eps)
    ref_readout = readout_norm(new_s.cpu(), r_logit1.cpu(), nw1.cpu(), eps=eps)
    torch.testing.assert_close(readout.cpu(), ref_readout, atol=2e-2, rtol=2e-2)

    # (b) PreparedGatedRMSNorm with inactive tail rows beyond live count.
    heads, h_dim = 8, 64
    h_in = torch.randn((tokens, heads, h_dim), dtype=torch.bfloat16, device=device, generator=gen)
    g_in = torch.randn((tokens, heads, h_dim), dtype=torch.bfloat16, device=device, generator=gen)
    gn_w = torch.randn((heads, h_dim), dtype=torch.bfloat16, device=device, generator=gen)
    gn_out = torch.full_like(h_in, 7.0)
    live = torch.tensor([4], dtype=torch.int32, device=device)

    gn = PreparedGatedRMSNorm(h_in, g_in, gn_w, gn_out, live, eps=1e-5, activation="silu")
    gn()
    h_f = h_in[:4].float()
    g_f = g_in[:4].float()
    var = (h_f * h_f).mean(dim=-1, keepdim=True)
    ref_gn = (h_f * torch.rsqrt(var + 1e-5) * gn_w.float() * (g_f * torch.sigmoid(g_f))).to(torch.bfloat16)
    torch.testing.assert_close(gn_out[:4], ref_gn, atol=2e-2, rtol=2e-2)
    assert torch.all(gn_out[4:] == 0)

    # (c) clamped_relu2 Triton kernel vs FP32 reference.
    x_act = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 10.0
    y_act = clamped_relu2(x_act, clamp_scale=16.0)
    ref_act = torch.relu(16.0 * torch.tanh(x_act.float() / 16.0)).square().to(torch.bfloat16)
    torch.testing.assert_close(y_act, ref_act, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 8. CUDA graph capture & replay allocation-stability check
# ---------------------------------------------------------------------------


def test_mistral5_ops_cuda_graph_capture_and_replay_allocation_stability():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        TrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_ampere_ada_recipes.recipes.mistral5.mlp import clamped_relu2
    from hyperflare_ampere_ada_recipes.recipes.mistral5.wide_residual import (
        PreparedWideWriteDualRead,
    )

    gen = torch.Generator(device=device).manual_seed(901)
    m_rows, hidden = 4, 256
    weight = _make_random_exl3_weight(hidden, hidden, 1, device, generator=gen)
    x = torch.randn((m_rows, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    y_proj = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
    y_act = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
    streams = torch.randn((m_rows, 3, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    out_streams = torch.empty_like(streams)
    out_r1 = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
    w_logit = torch.zeros((3,), dtype=torch.float32, device=device)
    ret_logit = torch.zeros((3,), dtype=torch.float32, device=device)
    r_logit = torch.zeros((3,), dtype=torch.float32, device=device)
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16, device=device)

    gn_h = torch.randn((m_rows, 4, 64), dtype=torch.bfloat16, device=device, generator=gen)
    gn_g = torch.randn((m_rows, 4, 64), dtype=torch.bfloat16, device=device, generator=gen)
    gn_w = torch.ones((4, 64), dtype=torch.bfloat16, device=device)
    gn_out = torch.empty_like(gn_h)
    live = torch.tensor([m_rows], dtype=torch.int32, device=device)

    from ignition.preparation.tuning import RecordedPreparationSession

    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        proj = TrellisProjection(x, weight, y_proj, session=session, name="graph_proj_k1")
        wide = PreparedWideWriteDualRead(
            streams,
            r_logit,
            norm_w,
            update=y_act,
            write_logit=w_logit,
            retention_logit=ret_logit,
        )
        gn = PreparedGatedRMSNorm(gn_h, gn_g, gn_w, gn_out, live, eps=1e-5)
        if getattr(session, "_requests", None):
            session.tune()

        # Warm up outside capture so all Triton/CuTe kernels and pools are finalized.
        proj(x)
        clamped_relu2(y_proj, clamp_scale=16.0, out=y_act)
        wide(streams, y_act, out_streams=out_streams, out_1=out_r1)
        gn()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            proj(x)
            clamped_relu2(y_proj, clamp_scale=16.0, out=y_act)
            wide(streams, y_act, out_streams=out_streams, out_1=out_r1)
            gn()
        torch.cuda.synchronize(device)

        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        first_r1 = out_r1.clone()
        first_gn = gn_out.clone()
        alloc_after_first = torch.cuda.memory_allocated(device)
        clone_bytes = (first_r1.numel() * first_r1.element_size()) + (first_gn.numel() * first_gn.element_size())
        assert alloc_after_first - clone_bytes == alloc_before

        alloc_mid = torch.cuda.memory_allocated(device)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_mid
        torch.testing.assert_close(out_r1, first_r1)
        torch.testing.assert_close(gn_out, first_gn)

        release_exl3_session_state(session)


# ---------------------------------------------------------------------------
# 9. Mixed-rate K=1 prefill batching, OOB guards, state clamping, disposable pools
# ---------------------------------------------------------------------------


def test_mixed_rate_k1_large_prefill_chunking_fp32_accum_and_disposable_pools_cuda():
    device = _require_sm8x_cuda()
    import torch
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateRoutedExpertsWeight,
        EXL3RoutedExpertsWeight,
        PreparedEXL3MixedRateRoutedExperts,
        TrellisProjection,
        _session_state,
        exl3_disposable_tensors,
        release_exl3_session_state,
    )

    gen = torch.Generator(device=device).manual_seed(951)
    t_rows, h_dim, inter_dim, top_k = 64, 256, 256, 2
    clamp_scale = 16.0
    h128 = _hadamard_128_matrix(device)

    bucket_specs = [
        (1, 1.5, [0, 3]),
        (1.5, 2, [1]),
        (2, 2, [2]),
    ]
    num_experts = 4
    packed_w1_suh = torch.empty((num_experts, h_dim), dtype=torch.float16, device=device)
    packed_w1_svh = torch.empty((num_experts, inter_dim), dtype=torch.float16, device=device)
    packed_w2_suh = torch.empty((num_experts, inter_dim), dtype=torch.float16, device=device)
    packed_w2_svh = torch.empty((num_experts, h_dim), dtype=torch.float16, device=device)
    e2b = torch.empty((num_experts,), dtype=torch.int32, device=device)
    e2s = torch.empty((num_experts,), dtype=torch.int32, device=device)
    e2p = torch.empty((num_experts,), dtype=torch.int32, device=device)

    experts_ref = [None] * num_experts
    buckets = []
    offset = 0
    for b_idx, (w1_b, w2_b, members) in enumerate(bucket_specs):
        bn = len(members)
        w1_t_list, w2_t_list = [], []
        for slot, e_id in enumerate(members):
            w1 = _make_random_exl3_weight(h_dim, inter_dim, w1_b, device, generator=gen)
            w2 = _make_random_exl3_weight(inter_dim, h_dim, w2_b, device, generator=gen)
            w1_t_list.append(w1.trellis)
            w2_t_list.append(w2.trellis)
            p_idx = offset + slot
            packed_w1_suh[p_idx].copy_(w1.suh)
            packed_w1_svh[p_idx].copy_(w1.svh)
            packed_w2_suh[p_idx].copy_(w2.suh)
            packed_w2_svh[p_idx].copy_(w2.svh)
            e2b[e_id] = b_idx
            e2s[e_id] = slot
            e2p[e_id] = p_idx
            experts_ref[e_id] = (w1.trellis, w1.suh, w1.svh, w1_b, w2.trellis, w2.suh, w2.svh, w2_b)

        buckets.append(
            EXL3RoutedExpertsWeight(
                w1_trellis=torch.stack(w1_t_list, dim=0).contiguous(),
                w1_suh=packed_w1_suh[offset : offset + bn],
                w1_svh=packed_w1_svh[offset : offset + bn],
                w2_trellis=torch.stack(w2_t_list, dim=0).contiguous(),
                w2_suh=packed_w2_suh[offset : offset + bn],
                w2_svh=packed_w2_svh[offset : offset + bn],
                w1_bits=w1_b,
                w2_bits=w2_b,
                num_experts=bn,
                hidden_size=h_dim,
                intermediate_size=inter_dim,
                clamp_scale=clamp_scale,
                codebook="mul1",
            )
        )
        offset += bn

    mixed_weights = EXL3MixedRateRoutedExpertsWeight(
        buckets=tuple(buckets),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=num_experts,
        hidden_size=h_dim,
        intermediate_size=inter_dim,
        clamp_scale=clamp_scale,
        codebook="mul1",
        expert_to_packed=e2p,
        packed_w1_suh=packed_w1_suh,
        packed_w1_svh=packed_w1_svh,
        packed_w2_suh=packed_w2_suh,
        packed_w2_svh=packed_w2_svh,
    )

    hidden = torch.randn((t_rows, h_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    # Spread routes across all three buckets (including K=1) plus inactive (-1) tail row.
    ids_list = [[t % 4, (t + 1) % 4] for t in range(t_rows - 1)]
    ids_list.append([-1, -1])
    topk_ids = torch.tensor(ids_list, dtype=torch.int32, device=device)
    topk_weights = torch.full((t_rows, top_k), 0.5, dtype=torch.float32, device=device)
    inputs = (hidden, topk_ids, topk_weights)
    pristine = tuple(t.clone() for t in inputs)
    out_mixed = torch.empty((t_rows, h_dim), dtype=torch.bfloat16, device=device)

    dense_w = _make_random_exl3_weight(h_dim, h_dim, 2, device, generator=gen)
    dense_out = torch.empty((t_rows, h_dim), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        proj = TrellisProjection(hidden, dense_w, dense_out, session=session, name="test_disposable_proj")
        op = PreparedEXL3MixedRateRoutedExperts(
            hidden,
            mixed_weights,
            topk_ids,
            topk_weights,
            out_mixed,
            session=session,
            name="test_mixed_moe_k1_t64",
        )
        if getattr(session, "_requests", None):
            session.tune()

        # Verify K=1 fallback batches more than 8 tokens per chunk and uses FP32 bucket accumulation.
        k1_bucket_op = op._bucket_ops[0]
        assert k1_bucket_op._small_m_chunk_tokens > 8
        assert math.ceil(t_rows / k1_bucket_op._small_m_chunk_tokens) < math.ceil(t_rows / 8)
        assert op._needs_fp32_bucket_accum

        proj(hidden)
        _check_routed_parity(op, inputs, pristine, out_mixed, experts_ref, clamp_scale, h128)

        # Verify exl3_disposable_tensors collects all disposable pool buffers and excludes constant ones_w.
        disposable = exl3_disposable_tensors(session)
        disposable_ids = {id(t) for t in disposable}
        assert len(disposable) == len(disposable_ids)
        state = _session_state(session)
        assert state._trellis_pools and state._moe_pools
        for tpool in state._trellis_pools.values():
            assert id(tpool.c_tmp) in disposable_ids
            if tpool.rotated_f16 is not None:
                assert id(tpool.rotated_f16) in disposable_ids
        for mpool in state._moe_pools.values():
            if mpool.pre_in is not None:
                assert id(mpool.pre_in) in disposable_ids
            if mpool.w1_out is not None:
                assert id(mpool.w1_out) in disposable_ids
            if mpool.bucket_accum_f32 is not None:
                assert id(mpool.bucket_accum_f32) in disposable_ids
            if mpool.ones_w is not None:
                assert id(mpool.ones_w) not in disposable_ids

        release_exl3_session_state(session)


def test_exl3_embed_and_hadamard_expert_oob_guards_cuda():
    device = _require_sm8x_cuda()
    import torch
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3EmbeddingWeight,
        PreparedEXL3Embedding,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.hadamard import (
        had_r_128_expert_clamped_relu2_bridge,
        had_r_128_expert_post_reduce,
        had_r_128_expert_pre,
    )

    gen = torch.Generator(device=device).manual_seed(961)
    vocab, hidden = 16, 256
    groups = hidden // 256
    # 4-bit EXL3 embedding trellis: [vocab, groups * 65] int16 + [groups, 256] fp16 signs.
    trellis = torch.randint(
        -(1 << 15), 1 << 15, (vocab, groups * 65), dtype=torch.int16, device=device, generator=gen
    )
    signs = torch.ones((groups, 256), dtype=torch.float16, device=device)
    embed_w = EXL3EmbeddingWeight(trellis=trellis, signs=signs, vocab_size=vocab, hidden_size=hidden)
    tok_ids = torch.tensor([0, -5, vocab, vocab + 999, 3], dtype=torch.int64, device=device)
    embed_out = torch.full((5, hidden), 7.0, dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        embed_op = PreparedEXL3Embedding(embed_w, tok_ids, embed_out, session=session, name="test_oob_embed")
        embed_op(tok_ids)
        torch.cuda.synchronize(device)
        assert torch.isfinite(embed_out).all()
        assert torch.all(embed_out[1] == 0)
        assert torch.all(embed_out[2] == 0)
        assert torch.all(embed_out[3] == 0)
        release_exl3_session_state(session)

    # Hadamard expert kernels must zero-fill OOB expert IDs (>= num_experts and < 0) without IMA.
    t_rows, top_k, num_e, k_dim, inter_dim = 3, 2, 4, 256, 256
    x = torch.randn((t_rows, k_dim), dtype=torch.bfloat16, device=device, generator=gen)
    w1_suh = torch.ones((num_e, k_dim), dtype=torch.float16, device=device)
    w1_svh = torch.ones((num_e, inter_dim), dtype=torch.float16, device=device)
    w2_suh = torch.ones((num_e, inter_dim), dtype=torch.float16, device=device)
    w2_svh = torch.ones((num_e, k_dim), dtype=torch.float16, device=device)
    oob_ids = torch.tensor([[0, num_e], [-1, num_e + 50], [num_e + 1, -7]], dtype=torch.int32, device=device)
    weights = torch.full((t_rows, top_k), 0.5, dtype=torch.float32, device=device)

    pre_out = torch.full((t_rows * top_k, k_dim), 9.0, dtype=torch.float16, device=device)
    had_r_128_expert_pre(x, pre_out, w1_suh, oob_ids)
    assert torch.all(pre_out[1] == 0)
    assert torch.all(pre_out[2] == 0)
    assert torch.all(pre_out[3] == 0)
    assert torch.all(pre_out[4] == 0)
    assert torch.all(pre_out[5] == 0)

    w1_act = torch.randn((t_rows * top_k, inter_dim), dtype=torch.float16, device=device, generator=gen)
    bridge_out = torch.full_like(w1_act, 9.0)
    had_r_128_expert_clamped_relu2_bridge(w1_act, bridge_out, w1_svh, w2_suh, oob_ids, clamp_scale=16.0)
    assert torch.all(bridge_out[1:] == 0)

    w2_in = torch.randn((t_rows * top_k, k_dim), dtype=torch.float16, device=device, generator=gen)
    post_out = torch.full((t_rows, k_dim), 9.0, dtype=torch.bfloat16, device=device)
    had_r_128_expert_post_reduce(w2_in, post_out, w2_svh, oob_ids, weights)
    torch.cuda.synchronize(device)
    assert torch.isfinite(post_out).all()
    assert torch.all(post_out[1] == 0)
    assert torch.all(post_out[2] == 0)


def test_speculative_state_gather_clamps_inactive_oob_rows_cuda():
    device = _require_sm8x_cuda()
    import torch
    from ignition.components.state import gather_rows

    state_cap, dim = 6, 256
    last_hidden = torch.arange(state_cap * dim, dtype=torch.float32, device=device).view(state_cap, dim).to(
        torch.bfloat16
    )
    last_hidden[0].zero_()
    memory_capacity = torch.tensor([state_cap, 16], dtype=torch.int64, device=device)

    # Inactive rows carry sentinel -1 and out-of-range indices >= state_cap.
    active = torch.tensor([True, False, False, True], dtype=torch.bool, device=device)
    state_rows = torch.tensor([2, -1, state_cap + 128, 5], dtype=torch.int64, device=device)
    previous = torch.full((4, dim), -9.0, dtype=torch.bfloat16, device=device)

    max_state_row = (memory_capacity[0] - 1).clamp_min(0)
    safe_state_rows = torch.where(
        active,
        torch.minimum(state_rows.clamp_min(0), max_state_row),
        0,
    )
    gather_rows(last_hidden, safe_state_rows, previous)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(previous[0], last_hidden[2])
    assert torch.all(previous[1] == 0)
    assert torch.all(previous[2] == 0)
    torch.testing.assert_close(previous[3], last_hidden[5])
