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

