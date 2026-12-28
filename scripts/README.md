# Eos Scripts & Ferrous Wheel Workflows

Eos uses [Ferrous Wheel](https://github.com/odvcencio/ferrous-wheel) (`.fw`) for standalone native Go workflow, packaging, evaluation, and benchmark scripts instead of ad-hoc Python glue.

Run any `.fw` script directly with:

```bash
ferrous-wheel run scripts/<name>.fw -- [flags]
```

## Core Serving, Packaging & Audio Workflows (`.fw`)

| Script | Purpose |
| --- | --- |
| [`bench.fw`](bench.fw) | Core Eos Go and CUDA microbenchmarks (`EOS_BENCH_ROOT=$PWD`). |
| [`bench_sparse_attention.fw`](bench_sparse_attention.fw) | Subquadratic sparse-attention × TurboQuant scaling benchmark. |
| [`bench_qwen4_long_context.fw`](bench_qwen4_long_context.fw) | Live OpenAI-SSE benchmark for `eos serve` Qwen4 (reasoning, 4K–128K NIAH, multi-turn prefix cache hit, greedy parity check for Stock MTP). |
| [`package_qwen4_tq3.fw`](package_qwen4_tq3.fw) | Packages the 80-file TQ3 expert bank, Linux/macOS Eos binaries, license manifests, `manifest.json`, `quantizer.json`, and `SHA256SUMS` for Hugging Face releases. |
| [`bench_neutts_air_eos.fw`](bench_neutts_air_eos.fw) | Native localhost HTTP streaming benchmark for `eos speech` (NeuTTS Air + NeuCodec, TTFA, first-audible latency, RTF, WAV export). |
| [`prepare_cicada_tts_takes.fw`](prepare_cicada_tts_takes.fw) | Cuts finalized Cicada microphone takes into normalized 16 kHz mono NeuTTS training/eval clips using `ffmpeg` and energy VAD. |
| [`score_teacher_with_vector_cache.fw`](score_teacher_with_vector_cache.fw) | Scores hard-negative retrieval rows against cached BEIR document/query embeddings. |

## Embedder Training, Evaluation & CorkScrewDB Smokes (`.fw`)

- **Production embedder pipeline**: [`acquire_manta_embed_v1_datasets.fw`](acquire_manta_embed_v1_datasets.fw), [`train_manta_embed_v1_candidate.fw`](train_manta_embed_v1_candidate.fw), [`train_manta_embed_v1_shipping_pipeline.fw`](train_manta_embed_v1_shipping_pipeline.fw), [`verify_manta_production.fw`](verify_manta_production.fw).
- **Retrieval evaluation & calibration**: [`eval_manta_embed_v1_retrieval.fw`](eval_manta_embed_v1_retrieval.fw), [`eval_eos_long_context_wedge.fw`](eval_eos_long_context_wedge.fw), [`score_manta_embed_v1_baselines.fw`](score_manta_embed_v1_baselines.fw), [`calibrate_eos_embed_hybrid_retrieval.fw`](calibrate_eos_embed_hybrid_retrieval.fw).
- **CorkScrewDB & serving smokes**: `smoke_corkscrewdb_*.fw`, `smoke_eos_*.fw`.

## Remaining Python Scripts

Python scripts remain only where upstream Python-only ML libraries (`torch`, `transformers`, `onnx`, `scipy`, `phonemizer`, or Google Colab APIs) are explicitly required:

- **Colab & PyTorch training/reference baselines**: `scripts/colab/*.py`, `scripts/train_neutts_air_lora.py`, `scripts/prepare_neutts_air.py`, `scripts/bench_neutts_air.py` (upstream PyTorch/ONNX comparison arm), `scripts/bench_sidd_*.py` (PyTorch/SciPy reference baselines), and `scripts/export_qwen3_retrieval_vectors.py`.
- **Legacy embedder research scripts**: Historical BEIR/AOQT data builders (`scripts/build_*.py`, `scripts/summarize_*.py`, `scripts/q3_r*.py`) and their unit tests (`scripts/test_*.py`) are preserved for archival reproducibility and are being migrated to `.fw` as workflows are touched.

## Comfy-Tatami with Kuda

[`tatami_pbr.py`](tatami_pbr.py) runs the original five-pass `image_tatami_i2mat` workflow. It exports base color, normal, roughness, ambient occlusion and height plus an ORM image with height in the blue channel. With `--kuda`, each LoRA also uses Kuda for Qwen-Image modulation and gated image residuals. ComfyUI still runs attention, projections, LoRAs, sampling and the Marigold VAEs.

1. Use a ComfyUI installation where the original workflow runs with the Qwen-Image-Edit-2509 INT8 ConvRot checkpoint, five Tatami LoRAs and three pairs of Marigold v2 conditioning and VAE files. The adapter requires Linux or WSL, PyTorch with NVIDIA CUDA, and an SM80 or newer GPU.
2. From the Eos root, link the [custom node](comfyui_eos_kuda) into ComfyUI, then restart ComfyUI. Set `COMFYUI` to your installation directory.

```bash
ln -s "$PWD/scripts/comfyui_eos_kuda" "$COMFYUI/custom_nodes/eos_kuda"
```

3. In the ComfyUI Python environment, run the extractor against the local server.

```bash
python scripts/tatami_pbr.py --input walnut.png --out-dir runs/walnut --kuda
```

Check `runs/walnut/walnut/manifest.json` for per-map launch counts such as `kuda.normal.modulate` and `kuda.normal.gate`. The extractor fails if either operation recorded no launches on a requested map. Unsupported tensor layouts and split timesteps use the original block methods. Omit `--kuda` to use the stock workflow without installing the node. Use `--dry-run` to inspect either graph without contacting ComfyUI.

The node loads bundled PTX on the current PyTorch CUDA stream. To verify the generated file and run the adapter tests from the Eos root, use the following commands. The device test skips on hosts without a supported GPU.

```bash
go run github.com/odvcencio/kuda/cmd/kuda@v0.15.2-0.20261228100846-741bd4a09305 run scripts/comfyui_eos_kuda/tatami.kd | cmp - scripts/comfyui_eos_kuda/tatami.ptx
python -m unittest discover -s scripts -p test_tatami_kuda.py -v
```
