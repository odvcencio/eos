# Eos Colab Training Foundry (`gotreesitter` Corpus -> `.mll`)

End-to-end runbook for generating pure-Go AST-validated code corpora locally with `cmd/eos-code-corpus`, scoring and distilling embeddings or causal coder models on Google Colab (L4 / A100), and sealing the exported weights back into Eos `.mll` artifacts.

---

## 1. Local Corpus Generation (`cmd/eos-code-corpus`)

Build and run the pure-Go corpus engine locally across one or more repositories:

```bash
export PATH="/usr/local/go/bin:$PATH"
CGO_ENABLED=0 go build -o /tmp/eos-code-corpus ./cmd/eos-code-corpus

# 1) Dense retrieval pairs (docstring->body, signature->impl, caller->callee)
/tmp/eos-code-corpus embed-pairs \
  --roots /path/to/repo1,/path/to/repo2 \
  --langs go,python,typescript,rust \
  --workers 8 \
  --out ./corpus/embed_pairs.jsonl

# 2) Dependency-ordered, AST-skeleton-deduplicated repository packs
/tmp/eos-code-corpus repo-pack \
  --roots /path/to/repo1,/path/to/repo2 \
  --out ./corpus/repo_pack.jsonl

# 3) AST-aligned Fill-in-the-Middle with <|repo_ctx|> signatures
/tmp/eos-code-corpus ast-fim \
  --roots /path/to/repo1,/path/to/repo2 \
  --max-fim-per-file 8 \
  --out ./corpus/ast_fim.jsonl

# 4) Minimal AST-scoped function edits from git commit history
/tmp/eos-code-corpus git-edits \
  --roots /path/to/repo1,/path/to/repo2 \
  --max-commits 500 \
  --out ./corpus/git_edits.jsonl
```

---

## 2. Colab GPU Tier & Credit Budget Estimates

| Stage | Recommended GPU | VRAM Fit | Est. Speed | Est. Colab Compute Units (100k rows / 1 epoch) |
|---|---|---|---|---|
| `teacher_cache_builder.py` (`Qwen3-Embedding-0.6B` + `bge-reranker-v2-m3`) | **L4 (24 GB)** or **A100 (40 GB)** | ~10–14 GB (`bf16`) | ~120–250 groups/s (A100) / ~70–130 groups/s (L4) | ~1.5–4 units (L4) / ~3–6 units (A100) |
| `teacher_cache_builder.py` (`Qwen3-Embedding-4B` + `bge-reranker-v2-m3`) | **A100 (40/80 GB)** | ~18–26 GB (`bf16`) | ~40–80 groups/s | ~8–15 units |
| `distill_eos_embed_v2.py --mode static` | **L4 (24 GB)** | ~4–8 GB | ~15–25 min total | ~0.5–1.5 units |
| `distill_eos_embed_v2.py --mode mini` (3L–6L BERT + final-20% TQ4/5 QAT) | **L4 (24 GB)** | ~8–14 GB | ~30–60 min / 3 epochs | ~1.5–3 units |
| `train_eos_coder.py` (`SmolLM2-360M` / `Qwen2.5-Coder-0.5B` / `Qwen3-0.6B`) | **A100 (40/80 GB)** (or L4 at `seq_len=2048`) | ~18–32 GB (`bf16` + FA2 + grad ckpt + chunked CE) | ~2–4 hours / 50M–100M tokens | ~12–28 units |

> **Rule of thumb:** Use **L4** for `0.6B` teacher caching, `--mode static`, and `--mode mini`. Use **A100 (40 GB / 80 GB)** for `Qwen3-Embedding-4B` scoring and causal LM training (`seq_len >= 4096`).

---

## 3. Colab Setup, Drive Mount & Resumable Commands

In your Colab notebook cell:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Install dependencies (L4 / A100):

```bash
pip install -U torch transformers safetensors pyarrow accelerate
# Optional speedups on A100/L4:
pip install flash-attn --no-build-isolation
pip install liger-kernel
```

Set a persistent Drive workspace so Colab preemption never loses progress:

```bash
export FOUNDRY="/content/drive/MyDrive/eos-foundry"
mkdir -p "$FOUNDRY/corpus" "$FOUNDRY/teacher_cache" "$FOUNDRY/embed_static" "$FOUNDRY/embed_mini" "$FOUNDRY/coder_lm"
```

### Step A — Teacher Cache Scoring (with BEIR Leakage Guard & Resume)

```bash
python3 scripts/colab/teacher_cache_builder.py \
  --code-pairs "$FOUNDRY/corpus/embed_pairs.jsonl" \
  --msmarco-path "$FOUNDRY/corpus/msmarco_train.jsonl" \
  --msmarco-max-rows 100000 \
  --beir-eval-dirs "$FOUNDRY/beir/scifact" "$FOUNDRY/beir/nfcorpus" "$FOUNDRY/beir/fiqa" \
  --embed-teacher Qwen/Qwen3-Embedding-0.6B \
  --rerank-teacher BAAI/bge-reranker-v2-m3 \
  --batch-size 64 \
  --shard-size 2048 \
  --output-dir "$FOUNDRY/teacher_cache" \
  --resume
```

Outputs `teacher_cache_shard_*.parquet` (or `.jsonl`), `checkpoint_state.json`, and `teacher_cache_manifest.json`.

### Step B1 — Distill Eos Embed v2 (`--mode static` -> `StaticEmbedder`)

```bash
python3 scripts/colab/distill_eos_embed_v2.py \
  --mode static \
  --teacher-cache "$FOUNDRY/teacher_cache" \
  --teacher-model Qwen/Qwen3-Embedding-0.6B \
  --static-dim 256 \
  --epochs 3 \
  --batch-size 64 \
  --output-dir "$FOUNDRY/embed_static" \
  --resume
```

Exports `$FOUNDRY/embed_static/static_export/` containing `eos_static_embedder.safetensors`, `eos_static_embedder_weights.json`, `vocab.json`, and tokenizer files.

### Step B2 — Distill Eos Embed v2 (`--mode mini` -> 3L–6L BERT + TurboQuant STE)

```bash
python3 scripts/colab/distill_eos_embed_v2.py \
  --mode mini \
  --teacher-cache "$FOUNDRY/teacher_cache" \
  --student-model Snowflake/snowflake-arctic-embed-xs \
  --num-layers 6 \
  --pooling masked_mean \
  --max-length 256 \
  --epochs 3 \
  --batch-size 32 \
  --tq-bits 4 \
  --gradient-checkpointing \
  --output-dir "$FOUNDRY/embed_mini" \
  --resume
```

Exports `$FOUNDRY/embed_mini/hf_bert_export/` with `config.json`, `model.safetensors` (stripped of any `bert.` prefix), `vocab.txt`, `tokenizer_config.json`, `1_Pooling/config.json`, `sentence_bert_config.json`, and `turboquant_rotation_meta.json`.

### Step C — Train Eos Coder LM (`midtrain` / `sft` + optional Q4 QAT & TQ4 KV noise)

```bash
# Phase 1: Continued mid-training on repo-pack + ast-fim
python3 scripts/colab/train_eos_coder.py \
  --base-model Qwen/Qwen2.5-Coder-0.5B \
  --corpus "$FOUNDRY/corpus/repo_pack.jsonl" "$FOUNDRY/corpus/ast_fim.jsonl" \
  --stage midtrain \
  --seq-len 4096 \
  --batch-size 2 \
  --grad-accum 8 \
  --epochs 1 \
  --lr 2e-5 \
  --use-liger \
  --output-dir "$FOUNDRY/coder_lm/midtrain" \
  --resume

# Phase 2: AST-edit + FIM SFT with group-128 q4 weight QAT & TurboQuant q4 KV noise
python3 scripts/colab/train_eos_coder.py \
  --base-model "$FOUNDRY/coder_lm/midtrain/hf_lm_export" \
  --corpus "$FOUNDRY/corpus/ast_fim.jsonl" "$FOUNDRY/corpus/git_edits.jsonl" \
  --stage sft \
  --seq-len 2048 \
  --batch-size 2 \
  --grad-accum 8 \
  --epochs 2 \
  --lr 1e-5 \
  --mask-prompt \
  --weight-qat-q4 \
  --kv-qat-tq4 \
  --output-dir "$FOUNDRY/coder_lm/sft" \
  --resume
```

---

## 4. Importing & Sealing into Eos `.mll` Artifacts

After copying the exported directories from Google Drive to your local machine:

### Mini BERT Embedder (`--mode mini`)

```bash
export PATH="/usr/local/go/bin:$PATH"
go build -o /tmp/eos ./cmd/eos

# Verify, decode, and package into a source-free Eos BERT .mll artifact:
/tmp/eos import-pretrained-bert \
  --source ./embed_mini/hf_bert_export \
  --model-name eos-embed-v2-mini \
  --verify-weights \
  --load-weights-smoke \
  --decode-weights-smoke \
  --weights-out ./dist/eos-embed-v2-mini.weights.mll \
  --module-out ./dist/eos-embed-v2-mini.module.mll \
  --package-out ./dist/eos-embed-v2-mini.imported.mll

# Inspect and run a local embedding smoke check:
/tmp/eos inspect-pretrained-bert-package --json ./dist/eos-embed-v2-mini.imported.mll
/tmp/eos embed-pretrained-bert-package --role query ./dist/eos-embed-v2-mini.imported.mll "func parseAST(src []byte)"

# Optional: initialize/seal a q8 trainable/inference package with --weight-dtype q8:
/tmp/eos init-model --weight-dtype q8 ./dist/eos-embed-v2-mini.mll
/tmp/eos export-mll ./dist/eos-embed-v2-mini.imported.mll ./dist/eos-embed-v2-mini.sealed.mll
```

### Static Embedder (`--mode static`)

Use `./embed_static/static_export/` (`eos_static_embedder.safetensors`, `eos_static_embedder_weights.json`, and `vocab.json`) with Eos `StaticEmbedder` loader/importer, then seal with `eos export-mll`:

```bash
# Ingest static_export/ via your StaticEmbedder import path and seal:
/tmp/eos export-mll ./dist/eos-embed-v2-static.mll ./dist/eos-embed-v2-static.sealed.mll
/tmp/eos inspect ./dist/eos-embed-v2-static.sealed.mll
```

### Causal Coder LM (`train_eos_coder.py`)

Import `./coder_lm/sft/hf_lm_export/` (`model.safetensors`, `config.json`, `tokenizer.json`) into Eos with `eos import-lm`, then seal and verify:

```bash
/tmp/eos import-lm \
  --source ./coder_lm/sft/hf_lm_export \
  --out ./dist/eos-coder-0.5b.mll

/tmp/eos export-mll ./dist/eos-coder-0.5b.mll ./dist/eos-coder-0.5b.sealed.mll
/tmp/eos inspect ./dist/eos-coder-0.5b.sealed.mll
```

---

## 5. Native Go+CUDA Eos-Needle-396M + Needle Foundry Notebook

To run **`Eos-Needle-396M` (`44` logical layers)** pretraining, optional `Inkling-2-Mini` distillation, `eos foundry-mint` (dual `.needle` + HF `peft` export + `arctic-xs-q8` router), live `eos delegate` checks, and Hugging Face upload directly on Colab (**L4 / A100**) with Google Drive checkpoint resume and zero local PC load, open:

- [eos_needle_foundry_colab.ipynb](eos_needle_foundry_colab.ipynb)


## 6. Unsupervised NeDO v1 Deformable Optimizer Foundry (`eos-nedo train` -> `eos-nedo import` -> `.mll`)

[eos_nedo_deformable_colab.ipynb](eos_nedo_deformable_colab.ipynb) trains canonical **`nedo_v1`** neural deformable optimizer checkpoints with the Eos stack from start to finish. Training is unsupervised: it minimizes the Implicit Euler incremental potential $G(X)$ (VBD adaptive gravity init, Stable Neo-Hookean triangle membrane energy, dihedral hinge bending, cubic capsule/floor/self contact penalties, and smoothed Coulomb friction) over procedural garments and articulated character motions, plus optional custom `.obj` garments dropped into Google Drive.

- **`nedo-96` (Hero)**: `H=96`, `105,220` params (~207 KB FP16 `.safetensors`, ~211 KB FP16 `.mll`, ~124 KB Q8 `.mll`).
- **`nedo-32` (Mobile)**: `H=32`, `12,548` params (~26 KB FP16 `.safetensors`, ~30 KB FP16 `.mll`, ~23 KB Q8 `.mll`).

Every stage runs through `eos-nedo`. Training runs the network on the GPU through the Eos CUDA backend (pick an A100, L4 or T4 runtime); no cell needs PyTorch except the optional cross-check:

1. Cell 1 checks the GPU and sets `NEDO_DEVICE` (`cuda` by default; it stops if the runtime has no GPU, unless you set `NEDO_DEVICE=cpu`). Cell 3 installs Go, unpacks the Eos source archive from Drive, and builds `eos-nedo` with cgo and the Eos CUDA backend (a pure-Go build for `NEDO_DEVICE=cpu`). The notebook stops there if the archive is missing or has no trainer.
2. Cell 4 (500-step smoke run) and Cells 5-6 (full `nedo-96` and `nedo-32` runs) train with `eos-nedo train --device cuda`, which also runs the benchmarks and writes the bundle: FP32 and FP16 safetensors, `config.json`, `golden.json`, `report.json`. Each ends with `eos-nedo verify`, `eos-nedo import` to FP16 and Q8 `.mll`, and `eos-nedo inspect`.
3. Cell 7 plots the benchmarks (hanging sheet against GD and Jacobi-PCG, 100x stiffness and mass sweeps, zero-shot 3D tet bar twist). Cell 8 seals every finished model again and writes `sealed_mll/SHA256SUMS.txt`.
4. Cell 9 is optional: it loads each Eos-trained bundle into the PyTorch reference model, replays the golden fixture, and reruns the PyTorch benchmarks on the same weights.

All outputs go to the run folder `/content/drive/MyDrive/eos-foundry/nedo-v2/eos-native/` (set `NEDO_RUN_NAME` to change it). The notebook does not write to the older `nedo-96/`, `nedo-32/` and `smoke/` folders next to it, so bundles from earlier PyTorch runs are not overwritten. Training checkpoints there every 2,500 steps (`nedo-H-checkpoint.gob`) and resumes from there. A checkpoint written on one device resumes on the other. The checkpoint is a Go file; it cannot resume a `.pt` checkpoint of the PyTorch trainer.

### Moving or fine-tuning a NeDO model

To move a running job, copy a completed checkpoint and use the original run's training flags, including its width, total steps, learning-rate schedule and curriculum. Give the destination its own empty output directory. `--resume-from` requires the named file and restores the step, weights, optimizer buffers and training log. Version 1 checkpoints regenerate the simulation pool and random stream on resume.

```sh
eos-nedo train --device cuda --latent-dim 96 --steps 100000 \
  --resume-from snapshot/nedo-96-checkpoint.gob --output-dir moved-96
```

To fine-tune exported weights, use `--init-model` with a sealed MLL or safetensors file. Eos infers the width, starts a fresh optimizer and schedule, and writes to a new run directory. Supply custom garments with `--obj-dir`. Evaluate each exported model with the same benchmark settings to compare the solver after quantization.

```sh
eos-nedo train --device cpu --init-model nedo-32-fp16.mll --obj-dir garments \
  --steps 1000 --output-dir adapted-32
eos-nedo eval --model adapted-32/nedo-32-fp32.safetensors > adapted-32-eval.json
eos-nedo eval --model nedo-32-fp16.mll > baseline-32-eval.json
```

### Training with contact truncation

The [NeDO paper](https://zhoujingyu.com/nedo.pdf) identifies training with collision truncation as a direction for future work. Eos can apply the same analytical capsule and floor clipping rule during training that its CPU runtime uses during simulation. Enable it with `eos-nedo train --contact-truncation`. The optimizer evaluates the energy at the applied update and feeds that update into the next iteration's history. The backward pass holds each clipping fraction fixed. Optionally set `--contact-penalty` to penalize the difference between predicted and applied displacement, weighted by each vertex’s inertial stiffness. Continue a checkpoint with the same setting, or use `--init-model` to fine-tune existing weights with the new objective.

At the start of each contact-aware frame, Eos projects free vertices out of overlap with the current colliders before clipping the inertial displacement. It preserves the previous positions and the unconstrained inertial targets for the solver.

Use `eos-nedo eval --model model.mll --contact-rollouts` to compare exported models on the same fixed cape and skirt rollouts. Add `--legacy-contact-warm-start` to measure the effect of overlap recovery with the same checkpoint. The report includes solver residual, the fraction of proposals clipped, removed displacement, and peak penetration before warm start, after warm start, and after the solve. The cases exercise analytical contact at the current collider poses.

### Native trainer (`eos-nedo train`, `runtime/nedo/nedotrain`)

`eos-nedo train` is a Go port of the PyTorch reference trainer [train_nedo.py](train_nedo.py). The network runs in float32 on the Eos SIMD kernels (`backend.MatVecF32`, `backend.DotF32`) with a hand-written backward pass; the cloth physics runs in float64. The loss is the one-step surrogate `<sg(dG/dX(X + dX)), dX>`, so training needs the analytic energy gradient and one backward pass through the network, not autograd through the physics.

`--device` selects where the network trunk (encoder, 1-ring aggregation, direction head: all the per-vertex work) runs:

- `cuda`: the Eos CUDA backend (`cuda.NeDOTrainEngine` in `runtime/backends/cuda/nedo_train_linux.go`). The meshes of a batch are concatenated and run in one forward and one backward pass: cuBLAS for the dense products, Eos NVRTC kernels for GELU, LayerNorm, the CSR mean and its transpose, and the per-mesh sums. The scale head (one vector per mesh), the cloth energy and Muon + AdamW stay on the CPU. Needs a Linux build with cgo and the CUDA toolkit; it fails if CUDA cannot be used.
- `cpu`: everything on the Eos SIMD kernels, with the instances of a batch trained in parallel.
- `auto` (default): `cuda` when the build has it and a device answers, otherwise `cpu`.

The port is tested against PyTorch. `scripts/colab/nedo_parity_oracle.py` writes reference fixtures to `runtime/nedo/nedotrain/testdata/`, and the Go tests compare against them:

| Part | Test | Largest error measured |
|---|---|---|
| Network forward and parameter gradients (incl. clamp and fixed-vertex cases) | `TestModelForwardBackwardParity` | 2.9e-7 of max\|dx\| (forward), 3.5e-7 of the model's largest gradient (backward) |
| Cloth energy and gradient with capsule, floor, self contact and friction | `TestClothEnergyGradParity` | 8.8e-16 relative (energy) |
| Contact context | `TestBuildContactParity` | 4.1e-15 relative |
| Tet energy and gradient | `TestTetEnergyGradParity` | 3.5e-16 relative |
| Muon + AdamW steps | `TestOptimizerParity` | 2.4e-4 of one learning-rate step |
| Character motion | `TestMotionParity` | 4.8e-7 absolute |
| Benchmarks (NeDO and GD curves) | `TestBenchmarksParity` | 5.4e-6 relative (NeDO), 2.0e-3 relative (GD, until the float32 reference stalls) |
| CUDA trunk against the CPU trainer, one step of a 5-mesh batch (needs a CUDA device; skipped without one) | `TestCUDATrunkMatchesCPU` | 7.8e-7 of max\|dx\| (displacement), 8.8e-7 of the largest gradient |
| CUDA training against CPU training, 6 steps from one seed | `TestTrainCUDAMatchesCPU` | 9.5e-7 of each tensor's largest weight |

The garment generators, spawn randomization and training loop draw from a Go random stream, so their values differ from a PyTorch run with the same seed; only the distributions match. Those parts are covered by property tests and by reading against the Python, not by numeric fixtures.

Measured on one host (RTX 5070 Ti, 4 Go threads), full-size garments (400-3,200 vertices, batch 8):

| Model | `--device cuda` | `--device cpu` |
|---|---|---|
| `nedo-96` | 52 steps/s | 6.5-8 steps/s |
| `nedo-32` | 73 steps/s | 27-32 steps/s |

With `--device cuda` the remaining time is CPU work: the cloth energy, the optimizer and instance respawns, so more CPU cores raise the rate. On CPU, the 500-step smoke run trains at about 170-200 steps/s (PyTorch on the same CPU: about 73 steps/s), and three 300-step `H=32` runs reached a hanging-sheet residual of 0.009-0.028 with the Go trainer and 0.015-0.054 with PyTorch. Not measured: a Colab runtime, and a full-length run. Cell 4 measures the speed on the runtime in use and prints the expected training time.

```bash
# Regenerate the PyTorch fixtures (needs torch, numpy, safetensors):
python3 scripts/colab/nedo_parity_oracle.py
go test ./runtime/nedo/nedotrain/        # on a host with CUDA this also runs the CUDA parity tests

# Check a trained bundle against the PyTorch reference:
python3 scripts/colab/nedo_parity_oracle.py --check-bundle ./nedo_out
```

`eos-nedo verify` checks an absolute tolerance (`1e-4` FP32, `1e-3` FP16, `5e-3` Q8). The golden `dx` values are about `1e-5`, so the notebook also gates the error relative to `max|expected_dx_pred|`: it fails above `1e-4` (FP32) or `1e-2` (FP16) and warns above `5e-2` (Q8). The trainer writes the golden outputs from its training forward pass, and `eos-nedo verify` runs the inference runtime, so the check compares two code paths.

### Eos Source Archive on Drive

Build the archive from an Eos checkout and upload it to `MyDrive/eos-foundry/nedo-v2/` on the Drive account that the notebook mounts:

```bash
scripts/colab/pack_nedo_src.sh        # writes dist/eos-src-nedo.tgz (about 3.1 MB)
```

The archive holds `go.mod`, `go.sum`, the non-test files of the packages that `cmd/eos-nedo` imports (including the Eos CUDA backend, `runtime/backends/cuda`), and the two PyTorch reference scripts for the optional cross-check. `go build` fetches the third-party modules from the public Go module proxy. Rebuild and upload the archive again after any change to `cmd/eos-nedo`, `runtime/nedo` or `runtime/backends/cuda`.

### Quick Local Smoke Test & CLI Training

```bash
# With cgo and the CUDA toolkit this build includes the Eos CUDA backend;
# CGO_ENABLED=0 gives a CPU-only build.
go build -o /tmp/eos-nedo ./cmd/eos-nedo

# Fast 20-step smoke check + benchmarks + safetensors/golden export (under 1 s):
/tmp/eos-nedo train --smoke --latent-dim 32 --output-dir /tmp/nedo_smoke_test

# Full unsupervised resumable training (H=96 hero; use --latent-dim 32 for mobile):
/tmp/eos-nedo train \
  --device cuda \
  --latent-dim 96 \
  --steps 500000 \
  --pool-size 12 \
  --batch-size 8 \
  --min-verts 400 --max-verts 4000 \
  --lr-max 1e-4 --lr-min 1e-7 \
  --curriculum-interval 5000 \
  --checkpoint-every 2500 \
  --output-dir /content/drive/MyDrive/eos-foundry/nedo-v2/eos-native/nedo-96 \
  --resume
```

The PyTorch reference trainer takes the same flags (its `--device` is a PyTorch device): `python3 scripts/colab/train_nedo.py --smoke --latent-dim 32 --device cpu --output-dir /tmp/nedo_ref`.

### Sealing & Golden-Parity Verification (`cmd/eos-nedo`)

`eos-nedo train` (or the PyTorch reference trainer) writes `nedo-{H}-fp32.safetensors`, `nedo-{H}.config.json`, and `nedo-{H}-golden.json`. To verify and seal them:

```bash
CGO_ENABLED=0 go build -o /tmp/eos-nedo ./cmd/eos-nedo

# Verify the Eos inference runtime against the golden fixture (tol 1e-6) and seal FP16 / Q8 .mll containers:
/tmp/eos-nedo verify \
  --model ./nedo-96/nedo-96-fp32.safetensors \
  --config ./nedo-96/nedo-96.config.json \
  --golden ./nedo-96/nedo-96-golden.json \
  --tol 1e-6

/tmp/eos-nedo import \
  --safetensors ./nedo-96/nedo-96-fp32.safetensors \
  --config ./nedo-96/nedo-96.config.json \
  --dtype fp16 \
  --golden ./nedo-96/nedo-96-golden.json \
  --out ./dist/nedo-96-fp16.mll

/tmp/eos-nedo import \
  --safetensors ./nedo-96/nedo-96-fp32.safetensors \
  --config ./nedo-96/nedo-96.config.json \
  --dtype q8 \
  --golden ./nedo-96/nedo-96-golden.json \
  --out ./dist/nedo-96-q8.mll
```
