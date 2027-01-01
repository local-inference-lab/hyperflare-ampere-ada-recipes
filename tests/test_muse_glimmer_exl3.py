# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM8x CUDA tests for Muse Glimmer EXL3 MUL1 and default FP8 KV support."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from ignition import planning

from hyperflare_ampere_ada_recipes import recipes as recipe_registry
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
    RECIPE,
    _EMBEDDING_BF16_BYTES,
    inspect_replacement,
)


def _sample_exl3_config(*, codebook: str = "mul1") -> dict:
    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "exl3",
            "bits": 2.6,
            "head_bits": 5.0,
            "codebook": codebook,
            "vision_bits": 6,
        },
        "text_config": {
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
            "max_position_embeddings": 1048576,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 1.0,
            "output_multiplier": 0.5,
            "final_logit_softcapping": 30.0,
            "eos_token_id": [1],
        },
    }


def _gpu(index: int, *, capability: tuple[int, int], total_gib: float, free_gib: float) -> planning.Gpu:
    gib = 1 << 30
    return planning.Gpu(
        index=index,
        name=f"Mock SM{capability[0]}{capability[1]}",
        uuid=f"GPU-{index}",
        capability=capability,
        total_bytes=int(total_gib * gib),
        free_bytes=int(free_gib * gib),
    )


def test_exl3_model_config_and_mcg_rejection():
    cfg = ModelConfig.from_dict(_sample_exl3_config(codebook="mul1"))
    assert cfg.weights_format == "exl3"
    assert cfg.hidden == 6656
    assert cfg.intermediate == 19968

    with pytest.raises(ValueError, match="MUL1"):
        ModelConfig.from_dict(_sample_exl3_config(codebook="mcg"))


def test_exl3_checkpoint_registered_and_plans_1m_fp8_on_24gib_sm86(monkeypatch):
    assert "muse-glimmer-1.5-30b-exl3" in recipe_registry.aliases()
    assert RECIPE.parameters.kv_cache_dtype.dtype == "fp8"
    assert not hasattr(RECIPE.parameters, "host_embed")
    assert RECIPE.mapped_host_name == "BF16 embeddings"

    resolved = recipe_registry.resolve("muse-glimmer-1.5-30b-exl3")
    ckpt = resolved.checkpoint
    assert ckpt.repository == "WynnD/Muse-Glimmer-1.5-30B-exl3-2.60bpw-QAD"
    assert ckpt.served_model_name == "Muse-Glimmer-1.5-30B-exl3-2.60bpw-QAD"
    assert ckpt.mapped_host_bytes == _EMBEDDING_BF16_BYTES

    ampere_caps = (*planning.ENGINE_CAPABILITIES, (8, 0), (8, 6))
    monkeypatch.setattr(planning, "ENGINE_CAPABILITIES", ampere_caps)
    ampere_recipe = replace(RECIPE, preparation_capabilities=((8, 0), (8, 6), (8, 9)))

    sm86_24g = (_gpu(0, capability=(8, 6), total_gib=24, free_gib=23.5),)
    plan = planning.fit(ampere_recipe, ckpt, sm86_24g, parameters=ampere_recipe.parameters)
    assert plan.fits
    assert plan.tokens >= 1_048_576

    bf16_params = replace(
        ampere_recipe.parameters,
        kv_cache_dtype=replace(ampere_recipe.parameters.kv_cache_dtype, dtype="bf16"),
    )
    bf16_plan = planning.fit(ampere_recipe, ckpt, sm86_24g, parameters=bf16_params)
    assert bf16_plan.fits
    assert plan.tokens > bf16_plan.tokens


def test_inspect_replacement_exl3_estimates_mapped_host_and_device_bytes(tmp_path: Path):
    ckpt_dir = tmp_path / "Muse-Glimmer-Custom-EXL3"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(_sample_exl3_config()), encoding="utf-8")

    base = replace(RECIPE.checkpoints[0], served_model_name="", repository="")
    replaced = inspect_replacement(ckpt_dir, base)
    assert replaced is not None
    assert replaced.mapped_host_bytes == _EMBEDDING_BF16_BYTES
    assert replaced.draft_bytes > 0
    assert replaced.device_bytes > replaced.draft_bytes
    assert replaced.stored_bytes == (replaced.device_bytes - replaced.draft_bytes) + _EMBEDDING_BF16_BYTES
    assert replaced.served_model_name == "Muse-Glimmer-Custom-EXL3"


def test_load_exl3_linear_validates_mul1_and_128_padded_head():
    import torch

    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3_MUL1_SENTINEL, EXL3TrellisWeight
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.weights import _CheckpointReader, _load_exl3_linear

    class _FakeReader(_CheckpointReader):
        def __init__(self, tensors: dict[str, torch.Tensor]):
            self._tensors = tensors

        def has(self, name: str) -> bool:
            return name in self._tensors

        def get(self, name: str) -> torch.Tensor:
            return self._tensors[name]

    # Exact 128-aligned projection (K=256, N=128, 3 bpw -> last dim 48).
    mul1 = torch.tensor(EXL3_MUL1_SENTINEL, dtype=torch.int64)
    reader = _FakeReader(
        {
            "proj.trellis": torch.zeros((16, 8, 48), dtype=torch.int16),
            "proj.suh": torch.ones((256,), dtype=torch.float16),
            "proj.svh": torch.ones((128,), dtype=torch.float16),
            "proj.mul1": mul1,
            # Padded lm_head (shape_n=200 -> padded 256, K=256, 5 bpw -> last dim 80).
            "lm_head.trellis": torch.zeros((16, 16, 80), dtype=torch.int16),
            "lm_head.suh": torch.ones((256,), dtype=torch.float16),
            "lm_head.svh": torch.ones((256,), dtype=torch.float16),
            "lm_head.mul1": mul1,
        }
    )

    w = _load_exl3_linear(reader, "proj", shape_n=128, shape_k=256, device=torch.device("cpu"))
    assert isinstance(w, EXL3TrellisWeight)
    assert w.bits == 3
    assert (w.in_features, w.out_features) == (256, 128)

    head = _load_exl3_linear(reader, "lm_head", shape_n=200, shape_k=256, device=torch.device("cpu"))
    assert head.bits == 5
    assert (head.in_features, head.out_features) == (256, 256)


def test_inspect_exl3_byte_sizes_does_not_double_subtract_missing_embed(tmp_path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.recipe import (
        _EMBEDDING_BF16_BYTES,
        _inspect_exl3_byte_sizes,
    )

    (tmp_path / "config.json").write_text(json.dumps(_sample_exl3_config()), encoding="utf-8")
    (tmp_path / "quantization_config.json").write_text(
        json.dumps(
            {
                "quant_method": "exl3",
                "tensor_storage": {
                    "model.language_model.layers.0.self_attn.q_proj": {
                        "stored_tensors": {
                            "model.language_model.layers.0.self_attn.q_proj.trellis": {"n_bytes": 5_000_000_000}
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = ModelConfig.load(tmp_path)
    stored, device_bytes, mapped = _inspect_exl3_byte_sizes(tmp_path, cfg)
    assert stored == 5_000_000_000
    assert device_bytes == 5_000_000_000
    assert mapped == _EMBEDDING_BF16_BYTES


def test_softcapped_head_projection_slices_padded_exl3_logits():
    import torch

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.decoder import SoftcappedHeadProjection

    vocab = 200
    padded = 256
    rows = 2

    class _FakePaddedHead:
        out_features = padded

        def __call__(self, hidden: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
            assert output is not None and tuple(output.shape) == (rows, padded)
            vals = torch.arange(padded, dtype=torch.bfloat16).unsqueeze(0).expand(rows, padded) * 0.1
            output.copy_(vals)
            return output

    out_buf = torch.zeros((rows, vocab), dtype=torch.bfloat16)
    pad_buf = torch.zeros((rows, padded), dtype=torch.bfloat16)
    proj = SoftcappedHeadProjection(
        _FakePaddedHead(),
        out_buf,
        output_multiplier=0.5,
        softcap=30.0,
        padded_buffer=pad_buf,
    )
    res = proj(torch.zeros((rows, 16), dtype=torch.bfloat16))
    assert tuple(res.shape) == (rows, vocab)
    expected_raw = torch.arange(vocab, dtype=torch.bfloat16).unsqueeze(0).expand(rows, vocab) * 0.1
    expected = torch.tanh(expected_raw * (0.5 / 30.0)) * 30.0
    torch.testing.assert_close(res, expected)


def test_fused_glimmer_kernels_cpu_and_cuda_parity():
    import torch
    import torch.nn.functional as F

    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.kernels import (
        fused_postnorm_add_prenorm,
        fused_qk_norm_rope_kv_write,
        fused_sigmoid_gate,
        fused_silu_mul,
        fused_softcap_slice,
        rmsnorm,
    )
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.model import norm

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for dev in devices:
        torch.manual_seed(42)
        rows, hidden = 4, 6656
        x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
        y = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
        w1 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev) * 0.1
        w2 = torch.randn((hidden,), dtype=torch.bfloat16, device=dev) * 0.1

        # 1. Centered RMSNorm vs HF MuseGlimmerTextCenteredRMSNorm
        ref_centered = norm("centered", w1, eps=1e-5)(x)
        out_centered = torch.empty_like(x)
        rmsnorm(x, w1, 1e-5, out_centered, centered=True)
        torch.testing.assert_close(out_centered, ref_centered, atol=1e-2, rtol=1e-2)

        # 2. Fused postnorm + residual + prenorm vs HF sequence
        ref_post = norm("centered", w1, eps=1e-8)(y)
        ref_res = x + ref_post
        ref_pre = norm("centered", w2, eps=1e-5)(ref_res)
        res_out = torch.empty_like(x)
        pre_out = torch.empty_like(x)
        fused_postnorm_add_prenorm(
            y, x, w1, w2, post_eps=1e-8, pre_eps=1e-5, residual_out=res_out, normed_out=pre_out
        )
        torch.testing.assert_close(res_out, ref_res, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pre_out, ref_pre, atol=1e-2, rtol=1e-2)

        # 3. Fused sigmoid gate & silu-mul (including strided slices like fused INT4)
        proj = torch.randn((rows, 8192), dtype=torch.bfloat16, device=dev)
        g_s, u_s = proj.chunk(2, dim=-1)
        out_sm = torch.empty((rows, 4096), dtype=torch.bfloat16, device=dev)
        fused_silu_mul(g_s, u_s, out_sm)
        torch.testing.assert_close(out_sm, (F.silu(g_s.float()) * u_s.float()).to(torch.bfloat16), atol=1e-2, rtol=1e-2)

        att = torch.randn((rows, 32, 128), dtype=torch.bfloat16, device=dev)
        out_sg = torch.empty((rows, 4096), dtype=torch.bfloat16, device=dev)
        fused_sigmoid_gate(att, g_s, out_sg)
        torch.testing.assert_close(
            out_sg, (att.reshape(rows, 4096).float() * torch.sigmoid(g_s.float())).to(torch.bfloat16), atol=1e-2, rtol=1e-2
        )

        # 1b. Unweighted (weight=None) RMSNorm, postnorm+add only (pre_weight=None), and plain pre_centered=False
        out_unweighted = torch.empty_like(x)
        rmsnorm(x, None, 1e-5, out_unweighted, centered=False)
        ref_unweighted = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        torch.testing.assert_close(out_unweighted, ref_unweighted, atol=1e-2, rtol=1e-2)

        res_only = torch.empty_like(x)
        r_ret, n_ret = fused_postnorm_add_prenorm(
            y, x, w1, None, post_eps=1e-8, pre_eps=1e-5, residual_out=res_only, normed_out=None
        )
        assert r_ret is res_only and n_ret is None
        torch.testing.assert_close(res_only, ref_res, atol=1e-2, rtol=1e-2)

        res_plain = torch.empty_like(x)
        pre_plain = torch.empty_like(x)
        fused_postnorm_add_prenorm(
            y, x, w1, w2, post_eps=1e-8, pre_eps=1e-5, residual_out=res_plain, normed_out=pre_plain, pre_centered=False
        )
        ref_pre_plain = (
            ref_res.float() * torch.rsqrt(ref_res.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w2.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(res_plain, ref_res, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pre_plain, ref_pre_plain, atol=1e-2, rtol=1e-2)

        # 4. Fused QK-norm + RoPE + FP8/BF16 paged KV write and write_cache=False (strided & clamped)
        qkv_cat = torch.randn((rows, (32 + 2 + 2) * 128), dtype=torch.bfloat16, device=dev)
        q_in, k_in, v_in = qkv_cat.split([32 * 128, 2 * 128, 2 * 128], dim=-1)
        # Inject an extreme value into v_in to verify FP8 E4M3FN [-448, 448] saturation
        v_in = v_in.clone()
        v_in[0, 0] = 1000.0
        v_in[0, 1] = -1000.0
        q_out = torch.empty((rows, 32, 128), dtype=torch.bfloat16, device=dev)
        cos = torch.randn((rows, 64), dtype=torch.bfloat16, device=dev)
        sin = torch.randn((rows, 64), dtype=torch.bfloat16, device=dev)
        k_cache = torch.zeros((2, 128, 2, 128), dtype=torch.float8_e4m3fn, device=dev)
        v_cache = torch.zeros((2, 128, 2, 128), dtype=torch.float8_e4m3fn, device=dev)
        slots = torch.tensor([0, 1, 128, -1], dtype=torch.int64, device=dev)
        fused_qk_norm_rope_kv_write(
            q_in, k_in, v_in, q_out,
            num_q_heads=32, num_kv_heads=2, head_dim=128, eps=1e-5, q_scale=3.87,
            cos=cos, sin=sin, k_cache=k_cache, v_cache=v_cache, slots=slots, page_size=128,
        )
        # Reference parity check for Q, K_cache, V_cache (FP8 + RoPE + strided input)
        qf = q_in.reshape(rows, 32, 128).float()
        ref_q = ((qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16) * 3.87).to(torch.bfloat16)
        kf = k_in.reshape(rows, 2, 128).float()
        ref_k = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        c_b, s_b = cos[:, None, :], sin[:, None, :]
        ref_q_rot = torch.cat((ref_q[..., :64] * c_b - ref_q[..., 64:] * s_b, ref_q[..., 64:] * c_b + ref_q[..., :64] * s_b), dim=-1)
        ref_k_rot = torch.cat((ref_k[..., :64] * c_b - ref_k[..., 64:] * s_b, ref_k[..., 64:] * c_b + ref_k[..., :64] * s_b), dim=-1)
        torch.testing.assert_close(q_out, ref_q_rot, atol=2e-2, rtol=2e-2)
        assert k_cache[1, 1].float().abs().max().item() == 0.0
        for row_idx, (pg, off) in ((0, (0, 0)), (1, (0, 1)), (2, (1, 0))):
            ref_k_fp8 = ref_k_rot[row_idx].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            ref_v_fp8 = v_in[row_idx].reshape(2, 128).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            torch.testing.assert_close(k_cache[pg, off].float(), ref_k_fp8, atol=1e-1, rtol=1e-1)
            torch.testing.assert_close(v_cache[pg, off].float(), ref_v_fp8, atol=1e-1, rtol=1e-1)
        assert v_cache[0, 0, 0, 0].float().item() == 448.0
        assert v_cache[0, 0, 0, 1].float().item() == -448.0

        # 4b. WRITE_CACHE=False (SWA prefill path) + HAS_ROPE=False (Global NoPE) + BF16 KV cache
        q_nope = torch.empty((rows, 32, 128), dtype=torch.bfloat16, device=dev)
        k_nope = torch.empty((rows, 2, 128), dtype=torch.bfloat16, device=dev)
        fused_qk_norm_rope_kv_write(
            q_in, k_in, v_in, q_nope,
            num_q_heads=32, num_kv_heads=2, head_dim=128, eps=1e-5, q_scale=3.87,
            k_out=k_nope,
        )
        torch.testing.assert_close(q_nope, ref_q, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(k_nope, ref_k, atol=2e-2, rtol=2e-2)

        k_bf16 = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16, device=dev)
        v_bf16 = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16, device=dev)
        fused_qk_norm_rope_kv_write(
            q_in, k_in, v_in, q_nope,
            num_q_heads=32, num_kv_heads=2, head_dim=128, eps=1e-5, q_scale=3.87,
            k_cache=k_bf16, v_cache=v_bf16, slots=slots, page_size=128,
        )
        torch.testing.assert_close(k_bf16[0, 0], ref_k[0], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(v_bf16[1, 0], v_in[2].reshape(2, 128), atol=1e-2, rtol=1e-2)

        # 5. Fused softcap slice
        raw = torch.randn((rows, 256), dtype=torch.bfloat16, device=dev) * 5.0
        capped = torch.empty((rows, 200), dtype=torch.bfloat16, device=dev)
        fused_softcap_slice(raw, capped, output_multiplier=0.5, softcap=20.0)
        ref_cap = (torch.tanh(raw[:, :200].float() * (0.5 / 20.0)) * 20.0).to(torch.bfloat16)
        torch.testing.assert_close(capped, ref_cap, atol=2e-2, rtol=2e-2)


def test_sm8x_trellis_projection_small_m_and_prefill_parity_and_graph():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires Ampere/Ada CUDA GPU")

    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3TrellisWeight,
        TrellisProjection,
        dequantize_exl3_trellis_to_bf16,
        release_exl3_session_state,
    )

    cap = torch.cuda.get_device_capability(0)
    if cap not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"requires SM80/SM86/SM89, got {cap}")

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    k, n, bits = 512, 256, 3
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, bits * 16), dtype=torch.int16, device=device)
    suh = torch.where(torch.rand(k, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = torch.where(torch.rand(n, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    weight = EXL3TrellisWeight(trellis=trellis, suh=suh, svh=svh, bits=bits, in_features=k, out_features=n)
    ref_w = dequantize_exl3_trellis_to_bf16(weight)  # [N, K]

    session = PreparationSession()
    try:
        for rows in (1, 2, 64):
            x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.1
            out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
            proj = TrellisProjection(x, weight, out, session=session, name=f"test_m{rows}")
            if rows <= 8:
                assert proj._use_small_m
            proj._finalize()
            y = proj(x)
            ref = (x.float() @ ref_w.float().t()).to(torch.bfloat16)
            torch.testing.assert_close(y, ref, atol=5e-2, rtol=5e-2)

            if rows == 2:
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    proj(x, output=out)
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out, y, atol=0.0, rtol=0.0)
    finally:
        release_exl3_session_state(session)


def test_select_small_m_config_paired_and_narrow_shapes():
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        _MUL1_SMALL_M_BITS,
        _SM8X_MAX_SHARED_BYTES,
        TrellisMul1PairedSmallMKernel,
        select_small_m_config,
        small_m_gemv_shared_memory_bytes,
    )

    sms = 82  # RTX 3090 (SM86)
    # Paired MLP gate+up (19968 + 19968 = 39936): crosses 2*SM -> split_k=1 (zero split-K reductions).
    assert select_small_m_config(m_rows=1, size_k=6656, size_n=39936, bits=2.5, sm_count=sms) == (8, 1)
    assert select_small_m_config(m_rows=4, size_k=6656, size_n=39936, bits=2.5, sm_count=sms) == (4, 1)
    # Paired Q+gate (4096 + 4096 = 8192): 64 blocks * 4 = 256 CTAs (~3.1 waves).
    assert select_small_m_config(m_rows=1, size_k=6656, size_n=8192, bits=4, sm_count=sms) == (4, 4)
    # Paired K+V (256 + 256 = 512): exact divisor split_k=26 of k128=52 -> 104 CTAs (>1 full wave).
    assert select_small_m_config(m_rows=1, size_k=6656, size_n=512, bits=5, sm_count=sms) == (4, 26)

    # Prime/semi-prime k128 must keep split_k=cap instead of collapsing to 1 or 2.
    wk_prime, sk_prime = select_small_m_config(m_rows=1, size_k=37 * 128, size_n=512, bits=2.5, sm_count=sms)
    assert (wk_prime, sk_prime) == (4, 26)
    wk_semi, sk_semi = select_small_m_config(m_rows=1, size_k=86 * 128, size_n=512, bits=2.5, sm_count=sms)
    assert (wk_semi, sk_semi) == (4, 26)

    for bits in _MUL1_SMALL_M_BITS:
        for size_n in (512, 8192, 39936):
            smem = small_m_gemv_shared_memory_bytes(
                m_rows=4, size_k=6656, size_n=size_n, bits=bits, sm_count=sms
            )
            assert smem <= _SM8X_MAX_SHARED_BYTES

    k_sym = TrellisMul1PairedSmallMKernel(
        m_rows=1, size_k=6656, size_n_a=4096, size_n_b=4096, bits=4, warps_k=4, split_k=4
    )
    assert (k_sym.n_blocks_a, k_sym.n_blocks_b, k_sym.total_n_blocks) == (32, 32, 64)
    k_asym = TrellisMul1PairedSmallMKernel(
        m_rows=2, size_k=512, size_n_a=512, size_n_b=256, bits=2.5, warps_k=4, split_k=2
    )
    assert (k_asym.n_blocks_a, k_asym.n_blocks_b, k_asym.total_n_blocks) == (4, 2, 6)
    with pytest.raises(ValueError, match="multiples of 128"):
        TrellisMul1PairedSmallMKernel(
            m_rows=1, size_k=512, size_n_a=200, size_n_b=256, bits=3
        )


def test_sm8x_paired_trellis_projection_parity_and_graph():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires Ampere/Ada CUDA GPU")

    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3TrellisWeight,
        PairedTrellisProjection,
        dequantize_exl3_trellis_to_bf16,
        exl3_disposable_tensors,
        release_exl3_session_state,
    )

    cap = torch.cuda.get_device_capability(0)
    if cap not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"requires SM80/SM86/SM89, got {cap}")

    device = torch.device("cuda:0")
    torch.manual_seed(7)

    def _rand_weight(k_dim: int, n_dim: int, bits: int | float) -> EXL3TrellisWeight:
        half_bits = int(round(bits * 2))
        trellis = torch.randint(
            -32768, 32767, (k_dim // 16, n_dim // 16, half_bits * 8), dtype=torch.int16, device=device
        )
        suh = torch.where(torch.rand(k_dim, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
        svh = torch.where(torch.rand(n_dim, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
        return EXL3TrellisWeight(
            trellis=trellis, suh=suh, svh=svh, bits=bits, in_features=k_dim, out_features=n_dim
        )

    session = PreparationSession()
    try:
        # 1. Same-bits asymmetric pair with distinct suh/svh (both small-M paired and M=64 fallback).
        k, n_a, n_b, bits = 512, 512, 256, 2.5
        w_a = _rand_weight(k, n_a, bits)
        w_b = _rand_weight(k, n_b, bits)
        assert not torch.equal(w_a.suh, w_b.suh)
        ref_a = dequantize_exl3_trellis_to_bf16(w_a)
        ref_b = dequantize_exl3_trellis_to_bf16(w_b)

        for rows in (1, 4, 64):
            x = torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.1
            out_a = torch.empty((rows, n_a), dtype=torch.bfloat16, device=device)
            out_b = torch.empty((rows, n_b), dtype=torch.bfloat16, device=device)
            paired = PairedTrellisProjection(
                x, w_a, w_b, out_a, out_b, session=session, name=f"paired_m{rows}"
            )
            if rows <= 8:
                assert paired._use_paired_small_m
            else:
                assert not paired._use_paired_small_m
            paired._finalize()
            y_a, y_b = paired(x)
            torch.testing.assert_close(y_a, (x.float() @ ref_a.float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(y_b, (x.float() @ ref_b.float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2)

            if rows == 4:
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    paired(x, output_a=out_a, output_b=out_b)
                # Poison disposable scratch with NaN and verify clean multi-replay + counter reset
                for _ in range(2):
                    out_a.zero_()
                    out_b.zero_()
                    if paired._small_m_partials is not None:
                        paired._small_m_partials.fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out_a, y_a, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(out_b, y_b, atol=0.0, rtol=0.0)
                    if paired._small_m_counters is not None:
                        assert int(paired._small_m_counters.max().item()) == 0
                assert len(exl3_disposable_tensors(session)) > 0
                fn_a, fn_b = paired.functional(session=session)(x, output_a=out_a, output_b=out_b)
                torch.testing.assert_close(fn_a, y_a, atol=0.0, rtol=0.0)
                torch.testing.assert_close(fn_b, y_b, atol=0.0, rtol=0.0)

        # 2. Wide paired projection exercising split_k == 1 (warps_k == 8) path.
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        wide_n = max(128, ((sm_count * 128 + 127) // 128) * 128)
        w_wa = _rand_weight(1024, wide_n, 2.5)
        w_wb = _rand_weight(1024, wide_n, 2.5)
        xw = torch.randn((1, 1024), dtype=torch.bfloat16, device=device) * 0.1
        owa = torch.empty((1, wide_n), dtype=torch.bfloat16, device=device)
        owb = torch.empty((1, wide_n), dtype=torch.bfloat16, device=device)
        wide_paired = PairedTrellisProjection(xw, w_wa, w_wb, owa, owb, session=session, name="paired_wide_sk1")
        assert wide_paired._use_paired_small_m
        wide_paired._finalize()
        assert wide_paired._small_m_compiled is not None and wide_paired._small_m_compiled.split_k == 1
        ywa, ywb = wide_paired(xw)
        torch.testing.assert_close(
            ywa, (xw.float() @ dequantize_exl3_trellis_to_bf16(w_wa).float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(
            ywb, (xw.float() @ dequantize_exl3_trellis_to_bf16(w_wb).float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2
        )

        # 3. Mismatched-bits pair transparently falls back to two TrellisProjections.
        w_3 = _rand_weight(512, 256, 3)
        w_4 = _rand_weight(512, 256, 4)
        x1 = torch.randn((1, 512), dtype=torch.bfloat16, device=device) * 0.1
        oa = torch.empty((1, 256), dtype=torch.bfloat16, device=device)
        ob = torch.empty((1, 256), dtype=torch.bfloat16, device=device)
        mixed = PairedTrellisProjection(x1, w_3, w_4, oa, ob, session=session, name="paired_mixed")
        assert not mixed._use_paired_small_m
        mixed._finalize()
        ya, yb = mixed(x1)
        torch.testing.assert_close(
            ya, (x1.float() @ dequantize_exl3_trellis_to_bf16(w_3).float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(
            yb, (x1.float() @ dequantize_exl3_trellis_to_bf16(w_4).float().t()).to(torch.bfloat16), atol=5e-2, rtol=5e-2
        )
    finally:
        release_exl3_session_state(session)
