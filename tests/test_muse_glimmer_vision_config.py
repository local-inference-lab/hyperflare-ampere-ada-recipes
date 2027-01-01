# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Muse Glimmer image geometry, frontend, and graph contracts."""

from __future__ import annotations

import json

import pytest

from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.config import ModelConfig


def _text_config() -> dict:
    return {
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
        "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
        "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "max_position_embeddings": 1048576,
    }


def _config(weights_format: str = "exl3") -> dict:
    raw = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": _text_config(),
    }
    if weights_format == "exl3":
        raw["quantization_config"] = {
            "quant_method": "exl3",
            "bits": 2.6,
            "head_bits": 5.0,
            "codebook": "mul1",
            "vision_bits": 6,
        }
    elif weights_format == "int4":
        raw["quantization_config"] = {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": 256,
            "vision_encoder": "int4_affine gs=32 + int8_symmetric gs=32",
            "packed_layout": "see packed_quant_config.json",
        }
    else:
        layers = {
            "model.language_model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        }
        for layer in range(52):
            base = f"model.language_model.layers.{layer}"
            for name in ("q", "k", "v", "gate", "o"):
                layers[f"{base}.self_attn.{name}_proj"] = {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                }
            for name in ("gate", "up", "down"):
                layers[f"{base}.mlp.{name}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [
                "model.vision_tower.patch_embedder.patch_embedding",
                "model.vision_adapter.fc1",
                "model.vision_adapter.fc2",
                "model.vision_projection",
            ],
            "quantized_layers": layers,
        }
    return raw


def _vision_config() -> dict:
    return {
        "model_type": "muse_glimmer_vision",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 16,
        "num_hidden_layers": 50,
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "hidden_act": "gelu",
        "layer_types": (["window_attention"] * 3 + ["full_attention"]) * 12
        + ["window_attention", "full_attention"],
        "layer_norm_eps": 1e-5,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }


def _with_vision(weights_format: str = "exl3") -> dict:
    raw = _config(weights_format)
    raw.update(
        image_token_id=200092,
        video_token_id=200091,
        out_hidden_size=6144,
        projector_hidden_size=4096,
        projector_hidden_act="gelu",
        vision_config=_vision_config(),
    )
    return raw


def test_vision_config_is_validated_and_text_only_is_none():
    cfg = ModelConfig.from_dict(_with_vision())
    assert cfg.weights_format == "exl3"
    assert cfg.vision["hidden_size"] == 1536
    assert cfg.vision_bits == 6
    assert ModelConfig.from_dict(_config()).vision is None

    for weights_format in ("int4", "nvfp4"):
        recognized = ModelConfig.from_dict(_with_vision(weights_format))
        assert recognized.weights_format == weights_format
        assert recognized.vision["num_hidden_layers"] == 50


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("image_token_id", 1),
        ("video_token_id", 1),
        ("out_hidden_size", 1),
        ("projector_hidden_size", 1),
        ("projector_hidden_act", "silu"),
    ],
)
def test_vision_rejects_wrong_projector_geometry(key, value):
    raw = _with_vision()
    raw[key] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(raw)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model_type", "other"),
        ("hidden_size", 1),
        ("intermediate_size", 1),
        ("num_attention_heads", 1),
        ("num_hidden_layers", 49),
        ("patch_size", 1),
        ("patch_temporal", 1),
        ("merge_size", 1),
        ("pos_emb_height", 1),
        ("pos_emb_width", 1),
        ("hidden_act", "silu"),
        ("layer_types", []),
        ("layer_norm_eps", 0),
        ("rope_parameters", {"rope_theta": 0}),
    ],
)
def test_vision_rejects_wrong_geometry(key, value):
    raw = _with_vision()
    raw["vision_config"][key] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(raw)


@pytest.mark.parametrize("bits", [5, True, "6"])
def test_exl3_rejects_wrong_vision_bits(bits):
    raw = _with_vision()
    raw["quantization_config"]["vision_bits"] = bits
    with pytest.raises(ValueError, match="vision_bits"):
        ModelConfig.from_dict(raw)


def test_exl3_requires_vision_bits():
    raw = _with_vision()
    del raw["quantization_config"]["vision_bits"]
    with pytest.raises(ValueError, match="vision_bits"):
        ModelConfig.from_dict(raw)


def test_non_exl3_does_not_run_vision_quantization_checks():
    for weights_format in ("int4", "nvfp4"):
        cfg = ModelConfig.from_dict(_with_vision(weights_format))
        assert cfg.vision is not None
        assert cfg.vision_bits is None


def _write_frontend_snapshot(path, *, processor: bool = True, patch_id: int = 200092) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    path.mkdir()
    markers = {
        "<|begin_of_text|>": 200000,
        "<|end_of_text|>": 200001,
        "<|eom|>": 200007,
        "<|eot|>": 200008,
        "<|start|>": 200022,
        "<|message|>": 200023,
        "<|image_start|>": 200080,
        "<|image_end|>": 200081,
        "<|video|>": 200091,
        "<|patch|>": patch_id,
    }
    id_to_marker = {token_id: marker for marker, token_id in markers.items()}
    vocab = {id_to_marker.get(index, f"tok_{index}"): index for index in range(200094)}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="tok_0"))
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"}),
        encoding="utf-8",
    )
    (path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    if processor:
        (path / "processor_config.json").write_text(
            json.dumps(
                {
                    "processor_class": "MuseGlimmerProcessor",
                    "image_processor": {
                        "image_processor_type": "MuseGlimmerImageProcessor",
                        "patch_size": 14,
                        "merge_size": 2,
                        "temporal_patch_size": 2,
                        "image_mean": [0.5, 0.5, 0.5],
                        "image_std": [0.5, 0.5, 0.5],
                        "max_image_tokens": 4096,
                    },
                }
            ),
            encoding="utf-8",
        )


def test_frontend_vision_settings_and_validation(tmp_path):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.frontend import prepare_frontend

    vision_dir = tmp_path / "vision"
    _write_frontend_snapshot(vision_dir)
    settings = prepare_frontend(vision_dir, eos_token_ids=200001, vision=True)
    assert settings["image"]["patch_merge"] == {
        "patch_size": 14,
        "min_pixels": 784,
        "max_pixels": 4096 * 784,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_token": "<|patch|>",
        "start_token": "<|image_start|>",
        "end_token": "<|image_end|>",
    }

    bad_token_dir = tmp_path / "bad-token"
    _write_frontend_snapshot(bad_token_dir, patch_id=200093)
    with pytest.raises(ValueError, match="<|patch|>"):
        prepare_frontend(bad_token_dir, eos_token_ids=200001, vision=True)

    bad_processor_dir = tmp_path / "bad-processor"
    _write_frontend_snapshot(bad_processor_dir)
    processor_path = bad_processor_dir / "processor_config.json"
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    processor["image_processor"]["max_image_tokens"] = 0
    processor_path.write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError, match="image preprocessing"):
        prepare_frontend(bad_processor_dir, eos_token_ids=200001, vision=True)


def test_frontend_text_only_matches_ignition_helper(tmp_path):
    from ignition.preparation.frontend import prepare_frontend as ignition_prepare_frontend
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.frontend import prepare_frontend

    snapshot = tmp_path / "text-only"
    _write_frontend_snapshot(snapshot, processor=False)
    expected = ignition_prepare_frontend(snapshot, eos_token_ids=[200001, 200008])
    assert prepare_frontend(snapshot, eos_token_ids=200001) == expected
    explicit = prepare_frontend(snapshot, eos_token_ids=200001, vision=False)
    assert explicit == expected
    assert "image" not in explicit


def _contract_fixture():
    import torch
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
    from ignition.components.state_transfer import StateCommands
    from ignition.preparation.execution import GraphSignature
    from hyperflare_ampere_ada_recipes.components.paged_runtime import BatchInputs
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.pool import ContinuationPool

    cfg = ModelConfig.from_dict(_config("int4"))
    pool = ContinuationPool.allocate(cfg, slots=2, pages=1, device="cpu", kv_dtype="bf16")
    requests = DeviceRequestState.allocate("cpu", vocab_size=cfg.vocabulary, capacity=2)
    inputs = BatchInputs.allocate(tokens=64, blocks=2, device="cpu", capacity=2)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=cfg.vocabulary, capacity=2)
    commands = StateCommands.allocate("cpu", capacity=2)
    frame = torch.zeros(1, dtype=torch.int32)
    sequence = torch.zeros(1, dtype=torch.int64)
    completion = CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + 1), device="cpu")
    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
    )
    prefill_inputs = (
        *inputs.buffers(),
        "sampling_grammar_mask",
        "vision_token_indices",
        "vision_feature_slot",
        "vision_left",
        "vision_right",
    )
    signatures = {
        "prefill64": GraphSignature(
            "prefill", 1, 64, prefill_inputs, speculation_enabled=False
        )
    }
    vision_fields = (
        "vision_pixel_values",
        "vision_position_ids",
        "vision_cu_seqlens",
        "vision_num_patches",
        "vision_num_features",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
        "vision_feature_slot",
    )
    signatures["vision16384"] = GraphSignature(
        "vision", 1, 16384, vision_fields, speculation_enabled=False
    )
    return signatures, buffers, pool, cfg.vocabulary


def test_text_only_contract_is_language_model_only():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.frontend import FRONTEND

    signatures, buffers, pool, vocabulary = _contract_fixture()
    text_signatures = {
        name: signature for name, signature in signatures.items() if signature.kind != "vision"
    }
    text = prepare(text_signatures, buffers, pool, vocabulary=vocabulary)
    assert text["vision"] == {
        "feature_slots": 0,
        "patch_features": 0,
        "features_per_request": 0,
        "max_images": 0,
        "patches_per_feature": 0,
        "patch_capacities": [],
    }
    assert text["frontend"] == FRONTEND
    assert FRONTEND["image_tokens"] is None
    assert FRONTEND["image_preparation"] is None
    assert FRONTEND["image_layout"] is None
    text_prefill = next(graph for graph in text["graphs"] if graph["graph"] == "prefill64")
    text_buffers = {binding["buffer"] for binding in text_prefill["inputs"]}
    assert {"vision_token_indices", "vision_feature_slot"} <= text_buffers
    assert "vision" not in {graph["kind"] for graph in text["graphs"]}


def test_contract_rejects_vision_graphs_without_image_slots():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare

    signatures, buffers, pool, vocabulary = _contract_fixture()
    with pytest.raises(ValueError, match="image_slots"):
        prepare(signatures, buffers, pool, vocabulary=vocabulary)


@pytest.mark.parametrize("image_slots", [2])
def test_contract_rejects_image_slots_without_vision_graph(image_slots):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare

    signatures, buffers, pool, vocabulary = _contract_fixture()
    text_signatures = {
        name: signature for name, signature in signatures.items() if signature.kind != "vision"
    }
    with pytest.raises(ValueError, match="require vision graphs"):
        prepare(text_signatures, buffers, pool, vocabulary=vocabulary, image_slots=image_slots)


def test_contract_vision_inputs_and_input_hygiene():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare

    signatures, buffers, pool, vocabulary = _contract_fixture()
    vision = prepare(signatures, buffers, pool, vocabulary=vocabulary, image_slots=2)
    assert vision["vision"]["feature_slots"] == 2
    assert vision["vision"]["patch_capacities"] == [1024, 4096, 16384]
    vision_prefill = next(graph for graph in vision["graphs"] if graph["graph"] == "prefill64")
    vision_buffers = {binding["buffer"] for binding in vision_prefill["inputs"]}
    assert {"vision_token_indices", "vision_feature_slot"} <= vision_buffers
    assert not {"vision_left", "vision_right"} & vision_buffers
    vision_graph = next(graph for graph in vision["graphs"] if graph["graph"] == "vision16384")
    vision_graph_buffers = {binding["buffer"] for binding in vision_graph["inputs"]}
    assert "vision_pixel_values" in vision_graph_buffers
    assert "vision_feature_slot" in vision_graph_buffers


def test_contract_keeps_every_vision_graph_input():
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare
    from ignition.preparation.execution import GraphSignature

    signatures, buffers, pool, vocabulary = _contract_fixture()
    signatures["vision16384"] = GraphSignature(
        "vision",
        1,
        16384,
        (*signatures["vision16384"].inputs, "vision_left"),
        speculation_enabled=False,
    )
    vision = prepare(signatures, buffers, pool, vocabulary=vocabulary, image_slots=1)
    vision_graph = next(graph for graph in vision["graphs"] if graph["graph"] == "vision16384")
    assert "vision_left" in {binding["buffer"] for binding in vision_graph["inputs"]}


@pytest.mark.parametrize("image_slots", [-1, True])
def test_contract_rejects_invalid_image_slots(image_slots):
    from hyperflare_ampere_ada_recipes.recipes.muse_glimmer.contract import prepare

    with pytest.raises(ValueError, match="nonnegative integer"):
        prepare({}, {}, None, vocabulary=1, image_slots=image_slots)
