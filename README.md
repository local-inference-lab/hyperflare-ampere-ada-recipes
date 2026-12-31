> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Ampere & Ada Recipes

Standalone community repository for NVIDIA Ampere (`SM80`, `SM86`) and Ada
Lovelace (`SM89`) model recipes and CUDA-graph-safe components targeting
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

Official SM103/SM120/SM121 recipes live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes),
and experimental SM87 Jetson Orin recipes live in
[`local-inference-lab/hyperflare-jetson-recipes`](https://github.com/local-inference-lab/hyperflare-jetson-recipes).
This repository stays independent of `hyperflare-recipes` and depends directly
on `ignition` from `NVIDIA/hyperflare-inference`.

## Target hardware

- **Ampere (`SM80`, `SM86`)**: `ga100` (A100, A800, A30), `ga102` (RTX
  3090 Ti / 3090 / 3080 Ti / 3080, RTX A6000 / A5500 / A5000 / A4500, A40,
  A10 / A10G), `ga103`, `ga104`, `ga106`, and `ga107` (RTX 3070 / 3060 / 3050,
  RTX A4000 / A2000 / A1000, A2 / A16).
- **Ada Lovelace (`SM89`)**: `ad102`, `ad103`, `ad104`, `ad106`, and `ad107`
  (RTX 4090 / 4080 / 4070 / 4060 series, RTX 6000 / 5000 / 4500 / 4000 / 2000
  Ada Generation, L40S, L40, L4).

Unlike Blackwell (`SM103`/`SM120`/`SM121`), Ampere and Ada do not support
Blackwell-only `tcgen05` block-scaled FP4/MXFP8 kernels. Recipes in this
repository target SM80/SM86/SM89 directly with SM80/SM86/SM89-compatible
`b12x` kernels (EXL3 trellis GEMM, embeddings, and paged state ops), FlashInfer
FA2 attention and sampling, Humming (`humming-kernels` JIT-compiled dense and MoE
quantized GEMMs for W4A16/W8A16/W8A8/W4A8/FP8/MXFP/NVFP4), Triton,
cuBLAS/cuBLASLt (BF16/FP16/INT8 on SM80/SM86; plus native FP8 E4M3/E5M2 on
SM89), CUTLASS/CuTe DSL, and custom CUDA C++ extensions in `csrc/`. Exported
cores conform to the Helios `ModelContract` and are served by the native `flare`
binary with zero Python at runtime.

## Registered recipes

| Recipe | Checkpoint alias | Architecture & format | Status |
|---|---|---|---|
| `muse_glimmer` | `muse-glimmer-1.5-30b-int4` | TP=1 Muse-Glimmer-1.5-30B QAD INT4 (`fractional_q4`, hybrid SWA-2048 + Global NoPE FlashInfer FA2, language-model only) | Qualified on SM86 (RTX 3090 24 GiB: `ignition-ampere-ada export` + `flare run`); SM80 and SM89 qualification pending |
| `muse_glimmer` | `muse-glimmer-1.5-30b-nvfp4` | TP=1 Muse-Glimmer-1.5-30B QAD NVFP4 (ModelOpt NVFP4, hybrid SWA-2048 + Global NoPE FlashInfer FA2, language-model only) | Implemented for SM80/SM86/SM89; live export and `flare run` qualification pending |
| `muse_glimmer` | `muse-glimmer-1.5-30b-exl3` | TP=1/TP=2 Muse-Glimmer-1.5-30B QAD EXL3 MUL1 2.60bpw (language-model only) | Local two-rank TP2 implemented for draft-free (`--no-mtp`), INT4-draft and EXL3-draft runs (BF16 and NVFP4 drafts rejected at two GPUs); on two RTX 3090 (SM86) with an inspected EXL3 replacement, export and `flare run` qualified for all three, and single-stream greedy decoding measured at 37.8 to 38.1 tokens/s draft-free, 72.5 to 130.0 tokens/s with the EXL3 draft and 73.1 to 134.1 tokens/s with the INT4 draft; output parity of speculative decoding against draft-free decoding not established; SM80 and SM89 qualification pending |
| `mistral5` | `nemochonk-nano-95b-exl3` | TP=1 NemoChonk-Nano-95B EXL3 MUL1 1.66bpw QAD (mixed-rate MCKP routed experts, pinned host-mapped BF16 embeddings, optional 1-layer MTP-3 drafter, language-model only) | Qualified on SM86 (RTX 3090 24 GiB `ga102-tp1`: `ignition-ampere-ada export` + `flare run`); SM80 and SM89 qualification pending |
| `mistral5` | `nemochonk-nano-95b-exl3-1.78bpw` | TP=1 NemoChonk-Nano-95B EXL3 MUL1 1.78bpw QAD (uniform routed experts, 4-bit EXL3 GPU embeddings, optional 1-layer MTP-3 drafter, language-model only) | Implemented for SM80/SM86/SM89; live export and `flare run` qualification pending |
| `qwen3.8-flash` | `qwen3.8-flash-exl3` | TP=1 Qwen3.8-Flash-Next EXL3 MUL1 1.32bpw EidoCal QAD (`WynnD/Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD`, 36 GDN + 12 QSA hybrid layers, 512 routed experts `top_k=10`, host-streamed 4-bit EXL3 PLE table, optional INT8 QSA KV, optional Dynamic-LRU or static host-cold expert offload, optional 1-layer MTP-5 drafter, language-model only) | Qualified on SM86 (RTX 3090 24 GiB ga102-tp1: `ignition-ampere-ada export` + `flare run`); SM80 and SM89 qualification pending |
| `qwen3.8-flash` | `qwen3.8-flash-exl3-2.00bpw` | TP=1 Qwen3.8-Flash-Next EXL3 MUL1 2.00bpw OPD+QAD (`WynnD/Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD`, uniform 2.00bpw routed experts, 6.0bpw dense/head, 36 GDN + 12 QSA hybrid layers, 512 routed experts `top_k=10`, host-streamed 4-bit EXL3 PLE table, optional INT8 QSA KV, Dynamic-LRU expert caching, optional 1-layer MTP-5 drafter, language-model only) | Qualified on SM86 (RTX 3090 24 GiB `ga102-tp1`: `ignition-ampere-ada export` + `flare run` with `--int8-kv --exl3-dynamic-lru-capacity 224`); SM80 and SM89 qualification pending |

## Repository layout

- `hyperflare_ampere_ada_recipes/recipes/` — Ampere and Ada model recipes
  registered in `hyperflare_ampere_ada_recipes/recipes/__init__.py`.
- `hyperflare_ampere_ada_recipes/components/` — reusable CUDA-graph-safe
  SM80/SM86/SM89 attention, projection, MoE, collective, and speculation
  building blocks.
- `hyperflare_ampere_ada_recipes/parameters.py`,
  `hyperflare_ampere_ada_recipes/cli.py` — offline-importable `ParameterGroup`
  definitions and the `ignition-ampere-ada` CLI wrapper calling
  `ignition.cli.main(...)`.
- `csrc/` — custom SM80/SM86/SM89 CUDA C++ kernel sources compiled via PyTorch
  extensions / Ninja.
- `tests/` — offline CPU contract tests and opt-in CUDA/serving tests.
- `docs/` — [commit design review](docs/design-review.md) and open work in
  [docs/TODO.txt](docs/TODO.txt).

## Usage

Install dependencies (including `ignition[prepare]`, `flare-heliopause`,
`humming-kernels[cu13]`, PyTorch CUDA 13.2, Triton, FlashInfer, CUTLASS DSL,
`cuda-python`, `ninja`, and `einops`):

```sh
uv sync --extra test
```

Inspect the CLI and export a model core:

```sh
.venv/bin/ignition-ampere-ada --help
.venv/bin/ignition-ampere-ada export MODEL --gpus 0
```

Serve an exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

### Exporting and serving Mistral 5 EXL3 checkpoints

The `mistral5` recipe exports registered NemoChonk-Nano-95B EXL3 aliases
(`nemochonk-nano-95b-exl3`, `nemochonk-nano-95b-exl3-1.78bpw`) and also accepts
unregistered NemoChonk-Nano-95B EXL3 Hugging Face repository IDs or local
directories directly, deriving `served_model_name` from the repository or
directory basename:

```sh
# Registered 1.66bpw checkpoint (RTX 3090 24 GiB: --prefill-chunk-size 512 keeps KV headroom comfortable)
.venv/bin/ignition-ampere-ada export nemochonk-nano-95b-exl3 \
  --gpus 0 --prefill-chunk-size 512 --max-concurrency 2

# Unregistered 1.73bpw EXL3 checkpoints passed by Hugging Face repository ID
.venv/bin/ignition-ampere-ada export WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.73bpw-v7-QAD \
  --gpus 0 --prefill-chunk-size 512 --max-concurrency 2
.venv/bin/ignition-ampere-ada export WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.73bpw-v8-EidoCal-QAD \
  --gpus 0 --prefill-chunk-size 512 --max-concurrency 2
```

Serve an exported or published `ga102-tp1` core with native `flare` (optional
`--kv-cache-extend 1M` enables full 1M-token host-backed KV extension on 24 GiB
GPUs):

```sh
flare run CORE --kv-cache-extend 1M
```

### Exporting and serving Qwen3.8-Flash-Next EXL3 checkpoints

The `qwen3.8-flash` recipe exports the registered `qwen3.8-flash-exl3` checkpoint
(`WynnD/Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD`, 1.32bpw) and the
registered `qwen3.8-flash-exl3-2.00bpw` checkpoint
(`WynnD/Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD`, uniform 2.00bpw OPD+QAD),
and accepts unregistered Qwen3.8-Flash-Next EXL3 MUL1 Hugging Face repository
IDs or local directories.
On 24 GiB GPUs, combine `--int8-kv` with either `--exl3-dynamic-lru-capacity`
(GPU-native Dynamic-LRU expert pool with 2-ahead prefill staging) or
`--exl3-host-cold-experts` (static zero-copy PCIe cold-expert mapping),
optionally seeded by `--exl3-expert-stats`:

```sh
# RTX 3090 24 GiB with INT8 QSA KV and Dynamic-LRU expert caching
.venv/bin/ignition-ampere-ada export qwen3.8-flash-exl3 \
  --gpus 0 --prefill-chunk-size 512 --max-concurrency 2 \
  --int8-kv --exl3-dynamic-lru-capacity 384

# Static cold-expert host mapping with optional expert-hit statistics
.venv/bin/ignition-ampere-ada export qwen3.8-flash-exl3 \
  --gpus 0 --prefill-chunk-size 512 --max-concurrency 2 \
  --int8-kv --exl3-host-cold-experts 128 --exl3-expert-stats expert_stats.safetensors

# RTX 3090 24 GiB with uniform 2.00bpw OPD+QAD, INT8 QSA KV, and Dynamic-LRU (224/512 slots)
.venv/bin/ignition-ampere-ada export qwen3.8-flash-exl3-2.00bpw \
  --gpus 0 --prefill-chunk-size 2048 --max-concurrency 2 \
  --int8-kv --exl3-dynamic-lru-capacity 224 \
  --exl3-expert-stats expert_stats_v3_25m.safetensors
```

Serve an exported Qwen3.8-Flash-Next core with native `flare`:

```sh
flare run CORE
```

Run the offline CPU test suite:

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

All core publishing and rank-join subcommands (`export`, `debug-serve`,
`bench`, `join`, `convert`, `edit`, `keygen`, `key-password`, `sign`,
`relocate-weights`) are provided by `ignition.cli` and inherited automatically.

## Adding a recipe

1. Add a package under `hyperflare_ampere_ada_recipes/recipes/<model>/` with
   an offline-importable `recipe.py` exposing `RECIPE` (`ignition.declaration.Recipe`).
   Keep PyTorch, Triton, FlashInfer, and CUDA imports out of `recipe.py` and
   `parameters.py` so CLI `--help` and planning run without a GPU.
2. Register the recipe in `hyperflare_ampere_ada_recipes/recipes/__init__.py`.
3. Place reusable SM80/SM86/SM89 operators in
   `hyperflare_ampere_ada_recipes/components/` and any custom CUDA C++ kernels
   in `csrc/`.
4. Add offline CPU contract tests under `tests/`, plus opt-in CUDA parity tests
   (`FLARE_RUN_CUDA_TESTS=1`) and `ignition-ampere-ada export` + `flare run`
   verification on target Ampere or Ada hardware.

## Licensing and contributions

Project code is licensed under the [Apache License 2.0](LICENSE). Contributions
require Developer Certificate of Origin sign-off per
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review per
[docs/design-review.md](docs/design-review.md).
