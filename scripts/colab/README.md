# Eos Colab Training Foundry (`gotreesitter` Corpus -> `.mll`)

End-to-end runbook for generating pure-Go AST-validated code corpora locally with `cmd/eos-code-corpus`, scoring and distilling embeddings or causal coder models on Google Colab (L4 / A100), and sealing the exported weights back into Eos `.mll` artifacts.

## Aether Mini and Max

Use a Colab GPU runtime with Python 3.11 or newer and CUDA PyTorch. Run the two jobs one at a time. From this checkout, build the Linux executable with `CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o eos ./cmd/eos`. Upload it to `/content/eos` and copy the Python scripts with their directory structure intact. In a Colab terminal, run the commands from `/content`.

### Mini chat adapter

```bash
chmod +x /content/eos
python3 scripts/colab/aether_mini_posttrain.py --steps 32
```

This prepares the pinned Mini base with TQ3 experts, trains a rank-16 LoRA on layers 20–23 with the vocabulary head frozen, then exports BF16 and Q4 adapters from the same checkpoint. Training masks the prompt and includes the end-of-turn token in the answer. The default pilot samples two sequences per step from 1,173 synthetic examples. It does not cover the full corpus.

Use `--stage prepare`, `--stage train` or `--stage evaluate` to run one phase. The default directory is `/content/aether-mini`. The trainer saves `mini.eosckpt` every four steps and at completion. Keep `recipe.json` with it. Rerun with the same `--steps` to resume to that total. If the checkpoint is already there, training only re-exports the adapters. Use a new `--root` for a different recipe.

Check `comparison.json` and the three `eval-*.json` files for paired gains and losses across 54 held-out prompts. The scorer compares JSON values or exact text and requires a completed answer. These small templated tasks include formatting, lookup, code and arithmetic. They do not establish general chat quality. To try an adapter, serve the same base with `--moe-needle /content/aether-mini/mini-q4.eosn`.

For a separate set of 48 questions, run `python3 scripts/colab/aether_mini_posttrain.py --stage challenge`. It tests corrections across turns, calendar calculations, code edits and other tasks with new prompts. The scores go to `challenge-comparison.json`. Code answers are compared as text. The evaluator never executes generated code.

#### Continue Mini from a checkpoint

Keep the parent's `mini.eosckpt`, `recipe.json`, `mini-q4.eosn` and `mini-q4.json` together. Use a separate output directory with the same prepared base. For example, after the pilot run above, run

```bash
mkdir /content/continued
ln -s /content/aether-mini/base /content/continued/base
python3 scripts/colab/aether_mini_continue.py --parent /content/aether-mini \
  --root /content/continued --steps 352
```

The target includes the parent's steps. From step 32 this adds 320 updates with two draws per update. The 4,674 training examples mix the original corpus with new calculations, date and time questions, record updates, code and list operations. A run of this length samples part of that corpus. Rerun the command with the same paths and total to resume interrupted training. Use another fresh directory to extend the target again.

Use `--stage train` to defer evaluation or `--stage evaluate` to score existing exports. The driver checks the parent checkpoint, training data and Q4 export hashes. It starts one server per adapter. Open `daily-comparison.json` to see gains and losses on 72 fresh questions and the two earlier sets. These checks cover short synthetic answers. Review the actual responses in `daily-eval-*.json` before replacing an adapter.

Add `--reasoning` for a continuation with 8,238 training rows and 24 extra tests. They cover arithmetic, quantities, clocks, dates, list indexing and remainders. The new questions use different wording and input ranges. The original 174 questions remain unchanged.

For a shorter arithmetic run, use `--worked-math` in place of `--reasoning`. From a step 352 parent, use `--steps 400 --worked-math --shuffle-epochs` with a fresh directory. The 96 rows include 48 worked calculations, 24 follow-up turns asking for the final number and 24 replay questions. At two eligible examples per update, that covers one shuffled epoch. Check the training log for filtered examples.

Compare the original 198 tests separately from the new `worked` group. Its 24 questions use different operands and wording and request two equations. A correct calculation in a reply to a digits-only question still fails the original exact-answer check.

Add `--follow-up` during evaluation to ask each adapter for the final number after its own response. The extra 50 turns cover 26 earlier two-step problems and 24 worked problems. `follow-comparison.json` requires both turns to finish and counts tokens and time for both. It leaves the single-turn scores in `daily-comparison.json` unchanged.

Add `--shuffle-epochs` to sample eligible rows without replacement. The first shuffled run can start from an existing version 1 checkpoint. The driver pins its SHA-256 digest and writes a version 2 checkpoint. Future resumes need the same seed, effective corpus, batch settings and migration digest. Reuse the original command and directory to recover an interrupted run. Older binaries reject shuffled checkpoints. The default sampler still uses replacement.

Use `supervised_tokens_per_sec` in the training report to compare how quickly two runs process answer tokens. The existing `tokens_per_sec` also counts masked prompt positions. Export-only commands report zero supervised tokens.

### Max evidence adapter

Prepare the [Max TQ3 cache](../../docs/qwen4-serving.md) under `/content/max` for revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`. Use a fresh output directory.

```bash
python3 scripts/colab/aether_max_evidence.py --cache /content/max --out /content/max-short
python3 scripts/colab/aether_max_evidence.py --cache /content/max --out /content/max-short --stage challenge
```

Eos records hidden states for 24 training and eight validation chains. The driver fits a semantic copy head while keeping Max frozen. Two fresh servers answer the same 24 held-out questions with and without that head. All six fields must match. The challenge keeps the project names, changes the links, reverses the record order, changes the wording and tests the trained server first. Both tests use the same schema.

Inspect `comparison.json`, `challenge-comparison.json` and the paired JSONL responses. To try the head, use `--qwen4-semantic-adapter /content/max-short/fit/adapter.json` with the same base. Copy adapters, checkpoint, recipe and evaluation results to private storage before ending the Colab session.

#### Continue Max on software and operations records

```bash
EOS_RECURRENT_MOE_SEMANTIC_BLOCK=8 EOS_RECURRENT_MOE_SEMANTIC_DRAFT=1 \
  EOS_RECURRENT_MOE_SEMANTIC_ANSWER=1 python3 scripts/colab/aether_max_expand.py \
  --cache /content/max --control /content/max-short/fit/adapter.json \
  --out /content/max-expanded
```

The driver initializes the copy head from the control adapter. It verifies the source of each answer against Eos teacher traces for 128 training and 32 validation chains. The optimizer runs 400 updates. It selects weights using validation loss with and without link features. To include the earlier training and validation chains, add `--replay /content/max-short/states.jsonl`. The control alone supplies weights, without replay.

Use a fresh output directory. To run in stages, use `--stage prepare`, `trace`, `fit` and `evaluate` in order with the same arguments. The new weights and validation metrics are under `fit/`. Inspect `comparison.json` and the two response files for complete answers on 24 software and 24 operations chains, plus 24 earlier challenge questions. The semantic adapter only applies to supported structured requests. It keeps the base weights frozen and requires serial serving.

Add `--incidents` at every stage to include 64 training and 16 validation chains for incident response and maintenance. The paired evaluation then covers 96 held-out questions across four suites. Use the software and operations adapter as the control to continue training.

To continue from the incident adapter, set `--control` to its `fit/adapter.json` and use `--logistics` at every stage. This includes all three earlier domains and adds freight and warehouse questions that start with a date. The four domains supply 256 training and 64 validation chains. The five evaluation suites cover 120 questions, including the original retention check.

For repeated questions about the same archive, try `EOS_RECURRENT_MOE_ARCHIVE_CUT=1` with the version 2 adapter and shared prefix caching. For archives from 4 KiB to below 64 KiB it checkpoints the last complete prefill block that also aligns with the sparse indexer. This preserves the original prefill partition. Check the cached prompt count and compare whole replies with the flag disabled. The optional `EOS_RECURRENT_MOE_SEMANTIC_JOINT=1` also tries verifying the proposed answer with the remaining prompt in one pass. It needs the block, draft and answer settings above. Keep the prefill block size, GPU and adapter fixed when checking parity.

### Max streaming throughput

```bash
python3 scripts/colab/aether_max_speed.py --eos /content/eos --cache /content/max \
  --out /content/max-speed --arms base,fork,fp16,batch2,batch4,batch8,batch16
```

Use a fresh output directory and a GPU with room for every expert bank. The command starts a separate resident CUDA server per setting. It uses the same prompts for each, with one warm-up round and two measured rounds. The widest batch determines the number of distinct prompts per round, with a minimum of four. The `fork` setting enables overlapping CUDA work. The other variants build on it. To test speculative decoding, add `dflash` to the list and pass `--dflash` with the prepared draft directory.

Look in `report.json` for `vs_base` text, token counts and finish reasons. The summary reports end-to-end tokens/s over the request windows, estimated decode tokens/s between first and last visible chunks, median per-client speed and time to first token. Check `chunk_count_differs` for possible buffering. The GPU memory samples cover the whole device at the sampling times and can miss peaks. This benchmark uses plain completions without adapters or prefix caching.

### Repeat training and speed checks with Eusocia

Run these workflows inside Colab. Put the Python scripts and `.eus` files under `/content/workflow/scripts` with their original subdirectories. Keep weights, caches and run outputs outside `/content/workflow` because Eusocia reads the working directory to compute a digest when a run ends. Use a Linux Eusocia executable or replace `/content/eusocia` below with `buckley eusocia`. These workflows call the drivers directly and require no model provider credentials.

Prepare the same two base caches as above. Put the Mini parent files in `/content/control/aether-mini` and the Max control in `/content/control/max-short/fit/adapter.json`. Keep the new Mini run in `/content/aether-mini`, with the prepared base in its `base` subdirectory. Run one workflow at a time.

```bash
set -eu
cd /content/workflow
/content/eusocia run --dir "$PWD" --backend json --no-cache scripts/colab/aether_max.eus
/content/eusocia run --dir "$PWD" --backend json --no-cache --param steps=352 scripts/colab/aether_mini.eus
/content/eusocia run --dir "$PWD" --backend json --no-cache scripts/colab/aether_speed.eus
```

- [Max](aether_max.eus) prepares records, collects traces, fits the copy head and evaluates both heads. Use `--param out=/content/another-max` for a fresh run. A failed trace blocks both fitting and evaluation.
- [Mini](aether_mini.eus) trains, exports and compares the adapters. To resume after a lost runtime, restore the parent files, the child’s `mini.eosckpt` and `recipe.json`, and the same base at the same paths. Keep the original step target. Copy checkpoints to persistent private storage during training. Eusocia’s run journal alone cannot restore model state.
- [Speed](aether_speed.eus) measures Max at 1, 2, 4, 8 and 16 clients, then compares Mini with parallel attention off and on. Both Mini runs use the same Q4 adapter. To compare builds, pass `--param baseline=/content/old-eos --param eos=/content/eos`. Use new `max_out` and `mini_out` paths on repeat runs. Change `adapter` too if you changed the Mini output directory.

Read `/content/max-many/report.json` and `/content/mini-long/summary.json`. Mini runs three times on each of two code prompts and reports the median of the two warm runs. It checks exact prompt and output token IDs across both executables. The first difference fails the comparison. Inspect the individual JSON reports and logs in the output directory. The Mini buffer count excludes the resident experts and driver overhead. Keep all run artifacts and Eusocia history private.

### Let Max dispatch two Mini workers through Buckley

This workflow trains a six-action Max adapter and a separate Mini worker adapter. The demonstration covers Python integer settings and assertions. Max chooses whether to launch, retry, accept or escalate. The other two actions, investigation and verification, are scored in the controller evaluation. The demonstration stops on an unsupported action.

1. Export Eos tool outcomes locally. Use the same checkout in which Buckley ran the swarms.

```bash
mkdir -m 700 -p runs/swarm
python3 scripts/colab/aether_swarm_events.py --workspace "$PWD" --out runs/swarm/events.json
```

The exporter reads terminal swarm records and the Buckley ledger. Each event has only four flags for tool success, change, observed verification and passing verification. The output retains event order and group boundaries. Keep it private. Copy only this export to `/content/events.json` in your Colab runtime. Leave the ledger, logs and Buckley configuration on the original machine.

2. Prepare the caches and workflow directory as above. Put a Linux Buckley binary at `/content/buckley`. Use the step-352 Mini run in `/content/aether-mini`. Keep its checkpoint, recipe and base together. Run the pipeline with fresh output paths.

```bash
cd /content/workflow
mkdir /content/worker-mini
ln -s /content/aether-mini/base /content/worker-mini/base
/content/eusocia run --dir "$PWD" --backend json --no-cache scripts/colab/aether_swarm.eus
```

Max needs at least six swarm histories. The split keeps each swarm together and caps examples per action. Targets follow a rule over the last two events. Launch requests and 56 extra transitions are synthetic. Read `/content/swarm-policy/comparison.json` for separate receipt and launch counts against the frozen model. The stress cases repeat training patterns with different identifiers. Treat them as regression checks. Use `aether_swarm.py --no-augment` in a fresh directory to omit the extra transitions. Max leaves its base frozen and trains a rank-four adapter on the action digits. Use this adapter only for routing.

Mini continues to step 400 by default. The corpus mixes 768 synthetic builder and tester requests with 256 earlier chat examples. The prompts contain the role assignment alone. Buckley adds its own instructions at inference. Change `--param steps=400` to set a different total above the parent step. Save the Mini checkpoint, recipe, exports and Max policy directory privately.

3. To try more jobs, run the driver in the workflow directory. The first request sets a literal. With `--count`, the workers see indices 0 through 12 and must infer the size.

```bash
python3 scripts/colab/aether_swarm_run.py --start --job max_items 24 --out /content/literal.jsonl
python3 scripts/colab/aether_swarm_run.py --start --count --job frames 13 --out /content/count.jsonl
```

The driver binds Max to loopback port 8220 and Mini to 8219. It keeps 30 Max expert banks in host memory by default. Omit `--start` to reuse those servers. The two workers share one Mini model. Each gets one model request and no tools. The driver checks the Buckley dry run, parses the two responses without executing code, keeps correct answers and allows one retry of failed roles. Both answers must pass and Max must accept. The JSONL records contain decisions, answers, checks and elapsed time. The command exits unsuccessfully if any job is rejected.

#### Continue both adapters and measure verified work per minute

Keep the Mini and Max artifacts together in a private parent directory. The continuation expects the frozen export and the original six-action controller fit with augmentation. If you used the example paths above, assemble this directory in Colab.

```bash
mkdir /content/parent
ln -s /content/events.json /content/parent/events.json
ln -s /content/swarm-policy /content/parent/guarded
ln -s /content/worker-mini /content/parent/worker-mini
cd /content/workflow
/content/eusocia run --dir "$PWD" --backend json --no-cache scripts/colab/aether_swarm_continue.eus
```

The [continuation workflow](aether_swarm_continue.eus) runs one stage at a time and uses a fresh `/content/continued` directory. It preserves the parent. Pass `--param root=/content/run2 --param before=/content/old2.jsonl --param after_out=/content/new2.jsonl` to repeat from the same parent.

- **Max** initializes from the fitted action adapter and starts a fresh optimizer. It replays the original examples and adds 148 training and 32 validation prompts for grouped launches and verification outcomes. The 300 updates select weights by validation loss. Use `--param block=384` to reuse a longer common prefix. Changing the prefill block triggers a fresh readout of all states because quantized reductions can change. Check `review/comparison.json` for both versions. The receipt tests share patterns with training. They measure response stability across swarms and formats.
- **Mini** continues from step 400 to 496 by default. Each update samples two of 1,024 examples. The corpus mixes single and grouped assignments, assertions, repair instructions and prior examples. Use `--param system=/content/worker-system.txt` to include a short, fixed worker system message on a quarter of the new examples. Keep application data and user messages out of that file. Set `--param steps=496` to the desired total above the parent step.
- **Throughput** compares one job per swarm with four jobs per swarm. Both adapter pairs get the same 12 literal and 12 inclusive-count jobs, in opposite size order. Each pair has one warm-up job. The timed window includes Max decisions, Buckley validation and launch, both Mini roles, answer verification and any retry. Startup and warm-up are outside the window. An unsuccessful job costs time and adds zero to the verified count. Inspect the summaries in `/content/before.jsonl` and `/content/after.jsonl` alongside individual decisions and checks. The benchmark records rejections and returns success when the measurement completes.

For a single batch, use unique names and integer values from 0 to 1,000. For inclusive counts, use positive values and add `--count`. The two Mini roles return one Python line per item. Each answer is checked independently. Only the failed names go back to each worker, and Max must request that retry. Jobs with identical check results in a round share the same Max decision. A rejected job makes this command exit unsuccessfully.

```bash
python3 scripts/colab/aether_swarm_batch.py --start --size 4 \
  --job pool_size 8 --job time_limit 30 --job max_logins 4 --job partitions 16 \
  --out /content/settings.jsonl
```

Use `--pair` to select a directory with `guarded` and `worker-mini` subdirectories, or pass `--policy` and `--worker` separately. Run `--benchmark --size 1 --size 4` in place of the jobs to repeat the paired measurement on one set of weights. Use fresh output filenames.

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
pip install 'torch>=2.5,<2.8' 'transformers>=4.48,<5' 'safetensors>=0.5,<1' 'pyarrow>=18,<20' 'accelerate>=1.2,<2'
# Optional speedups on A100/L4:
pip install 'flash-attn>=2.7,<3' --no-build-isolation
pip install 'liger-kernel>=0.5,<0.7'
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

### Train compact Omni and a separate language model

Use the [compact EOS notebooks](eos_compact/README.md) for English text retrieval, causal language modeling and adding a needle to a frozen decoder. The main notebook can run either training pipeline or both. It uses public data and needs no Drive mount. The CPU tools load a packed Omni table or a matching language model and its optional needles. Omni has no role in selecting needles. For small CPU retrieval, open the [standalone Omni 563k notebook](eos_omni_563k_colab.ipynb). The [Focus results](eos_compact/WORD_RESULTS.md) include an optional four-bit document index. See the [language model results and controls](eos_compact/RESULTS.md) before selecting a decoder.

### Train an independent Omni student with Inkling and Qwen4

Run [EOS Omni from scratch](eos_omni_scratch_colab.ipynb) in a fresh Colab GPU runtime. The student learns a 16,384-piece WordPiece vocabulary from the training split and starts with random weights. Its 4,194,304 word-vector parameters and 16,384 fixed IDF weights support normalized 256-dimensional retrieval. Only teacher judgments enter the loss. No teacher vocabulary or pretrained weights enter the student.

- **Replay** by placing `omni-teachers.zip` in the Colab working directory before running the notebook. It contains the exact vocabulary, teacher scores in both candidate orders and a manifest. The notebook checks the revisions, data order, score consistency and file hashes. It still downloads the public training and evaluation data.
- **Regenerate scores** by starting without that archive. The full run needs roughly 133 GB of public model downloads. It ran on one 80 GB A100 with high host memory, with the teachers loaded sequentially. An isolated Transformers install handles Inkling's quantized experts and Qwen4's large CPU lookup table. Save the replay zip before disconnecting.

The first stage trains for two epochs on 65,536 AllNLI triplets. The second stage uses 1,024 of those groups for four more epochs. Within each of three random seeds, all five continuations start from identical weights. The `labels` control uses only the original contrastive loss. The `constant` control uses the mean teacher confidence on every pair. Compare both controls with `inkling`, `qwen4` and `ensemble` to measure the contribution of example-specific judgments. The notebook reports approximate Q8 and Q4 nDCG@10 on SciFact, NFCorpus and FiQA, plus unquantized AllNLI development accuracy.

Extract `eos-omni-scratch.zip` into `$FOUNDRY/omni-scratch`. It includes seed 42 from each arm, two 128-dimensional versions with the unused columns removed, the starting student, score reports and the one-negative `teacher-cache`. Quantize an export or pass its directory as `--static-init` in Step B1. To train mini or decoder students on the same judgments, pass this cache to the corresponding trainer. The generic distiller uses its own loss and optimizer, so use the notebook for the matched comparison.

```bash
trial="$FOUNDRY/omni-scratch"
./eos import-static-embedder --source "$trial/ensemble" --weight-dtype q4 \
  --out "$trial/ensemble-q4.mll" --json
./eos embed-static --json "$trial/ensemble-q4.mll" "vector search"
./eos eval-retrieval-static --top-k 100 --json "$trial/ensemble-q4.mll" "$FOUNDRY/beir/scifact"
```

Build a separate document index for each model and output width. Keep the existing Omni index until the new model has been evaluated on the target workload.

**First run.** Both teachers preferred the labeled positive on 1,020 of 1,024 groups and disagreed strictly on only five. The table shows mean nDCG@10 across three seeds with simulated Q8 rounding at 256 dimensions. The final column uses the actual seed-42 Q4 package on 457 EOS Code queries.

| Training signal | SciFact | NFCorpus | FiQA | Native EOS Code Q4 |
|---|---:|---:|---:|---:|
| Labels alone | 0.43887 | 0.18901 | 0.08401 | 0.6288 |
| Constant confidence | 0.43696 | 0.19009 | 0.08394 | 0.6291 |
| Inkling + Qwen4 | 0.43719 | 0.19035 | 0.08380 | 0.6317 |

All three Q4 packages are 2.32 MB. The two teachers gave no consistent advantage on this sample. Before increasing the scoring budget, test more difficult negatives the current retriever confuses with the correct document.

### Optional Omni initialization from Inkling 2 Mini Base and Qwen4

For a public-only T4 experiment, run [the standalone Colab notebook](eos_omni_inkling_qwen4_colab.ipynb). It needs no checkout or Drive mount. It uses AllNLI training triplets, compares single donors with a joint projection and a random control, and exports weights plus SciFact and NFCorpus scores. The checkout workflow below instead uses the existing teacher cache and can train on code.

**Pilot result.** Keep the existing Omni model as the default. After two epochs on 65,536 public training triplets, the combined table led the Inkling-only table on EOS Code. Inkling alone led that pair on the other three sets. The [current Omni 256 Q8](https://huggingface.co/M31-Labs/eos-embed-omni/tree/038dff5c16ffadfa12bbf85c41153c2391772cb4) scored higher throughout. These are native EOS nDCG@10 scores from `eval-retrieval-static --top-k 100`. Both new models used whitening and training-only IDF. The notebook's Python approximation can differ slightly. Treat these as development scores from a single seed.

| Static model | MB | EOS Code (457 queries) | Semantic Code (33) | SciFact (300) | NFCorpus (323) |
|---|---:|---:|---:|---:|---:|
| Current Omni Q8 | 8.23 | 0.7729 | 0.8318 | 0.5117 | 0.2435 |
| Inkling Q8 | 8.23 | 0.6476 | 0.7819 | 0.4740 | 0.2113 |
| Inkling + Qwen4 Q8 | 8.23 | 0.6564 | 0.7566 | 0.4667 | 0.2048 |
| Inkling Q4 | 4.33 | 0.6498 | 0.7537 | 0.4721 | 0.2136 |
| Inkling + Qwen4 Q4 | 4.33 | 0.6473 | 0.7397 | 0.4697 | 0.2106 |

For a small research package, use the notebook's `inkling-65k` export with `--weight-dtype q4`. It led the two Q4 packages on all four splits. This pilot did not include a Q4 version of the current Omni model.

[Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) is a multimodal causal checkpoint. Its 24 physical decoder layers run 48 times in total because layers 6 through 17 run three times each. It routes eight of 128 experts. [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/config.json) uses 40 layers with linear and full attention, eight of 256 routed experts, and a separate n-gram lookup. Their vocabularies, hidden widths and attention operations differ. Neither model supplies a ready-made retrieval head.

[`build_omni_seed.py`](build_omni_seed.py) transfers just the two input tables. Each source tokenizer independently encodes the same student WordPiece strings. The builder averages the subtokens for each spelling, balances plain and space-prefixed word starts, and strips the continuation marker from suffixes. It centers and normalizes each source separately, concatenates the two views, and fits one PCA projection. The static model pools these projected vectors. The optional BERT starts with the projected word embeddings and new contextual layers. Neither output inherits vision, generative reasoning, long context, expert routing or looped execution. Retain `seed.json` with the outputs to identify the source weights and vocabulary.

Run from the EOS checkout with the ML dependencies above. The first run needs about 2 GB of local cache space for the BF16 tables and tokenizers. The downloader verifies the [pinned hashes](omni_sources.py) and rejects servers that ignore byte ranges. Omit `--download` for offline reuse. The cache accepts the EOS Qwen4 layout under its revision directory.

```bash
seed="$FOUNDRY/omni-both-256"
python3 scripts/colab/build_omni_seed.py --download --cache-dir ./runs/omni-cache \
  --source both --dim 256 --layers 2 --heads 4 --output-dir "$seed"
./eos import-static-embedder --source "$seed/static_export" --weight-dtype q8 \
  --out "$seed/seed-q8.mll" --json
./eos eval-retrieval-static --json "$seed/seed-q8.mll" "$FOUNDRY/beir/scifact"
```

Use an empty output directory per run. Repeat with `--source random`, `inkling` and `qwen4` at the same width, vocabulary, pooling and evaluation settings. The untrained random control measures the benefit of word overlap alone. The default is [BERT uncased](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt). Use `--vocab` for an EOS uncased WordPiece vocabulary.

Try `--whiten` to equalize variance along the projected axes. For static pooling, `--idf-corpus` downweights frequent tokens using the query and positive or document fields of a training JSONL file. Keep held-out data out of this input. The notebook computes its IDF over all three fields of its training triplets.

Train either student on the leakage-filtered cache from Step A. Full training matters because the contextual blocks start at random. Use `--num-layers 0` to keep the full chosen depth. Use the same seed directory when resuming.

```bash
python3 scripts/colab/distill_eos_embed_v2.py --mode static \
  --static-init "$seed/static_export" --static-dim 256 \
  --teacher-cache "$FOUNDRY/teacher_cache" --output-dir "$FOUNDRY/omni-static-trained"
python3 scripts/colab/distill_eos_embed_v2.py --mode mini \
  --student-model "$seed/hf_bert" --num-layers 0 --pooling masked_mean \
  --teacher-cache "$FOUNDRY/teacher_cache" --output-dir "$FOUNDRY/omni-2l-trained"
./eos import-static-embedder --source "$FOUNDRY/omni-static-trained/static_export" \
  --weight-dtype q8 --out "$FOUNDRY/omni-static-trained/model-q8.mll"
./eos import-pretrained-bert --source "$FOUNDRY/omni-2l-trained/hf_bert_export" \
  --verify-weights --weight-dtype q8 --package-out "$FOUNDRY/omni-2l-trained/model-q8.mll"
```

For a second mini run, pass `--share-encoder-layers` with a fresh multi-layer Omni seed and a new output directory. This reuses one BERT block across the chosen depth during full-parameter training. The EOS importer still needs a copy per logical layer, so this experiment saves optimizer memory but leaves package size and pass count unchanged. It excludes LoRA and DFlash.

To compare static students with identical teacher rows and native Q8 scoring, use [the trial runner](run_omni_seed_trial.py). It records the binary and shard hashes, seed manifests, import reports and full metric JSON. Use a fresh output directory and filter both input corpora against every evaluation split before training.

```bash
python3 scripts/colab/run_omni_seed_trial.py --eos ./eos --cache-dir ./runs/omni-cache --download \
  --teacher-cache "$FOUNDRY/teacher_cache" --idf-corpus "$FOUNDRY/corpus/train_filtered.jsonl" \
  --baseline "$FOUNDRY/eos-embed-omni-static-256-q8.mll" \
  --eval-dir "$FOUNDRY/beir/scifact" --eval-dir "$FOUNDRY/beir/nfcorpus" \
  --out "$FOUNDRY/omni-seed-comparison"
```

To distill contextual Qwen4 judgments into **any** existing static, mini, or decoder student, start a [local EOS Qwen4 server](../../docs/qwen4-serving.md#scoring-and-streaming). In Step A replace the reranker option with `--qwen4-port 8088 --rerank-teacher qwen4-35b-a3b`, adjusting the port and alias to match the server. Use a fresh output directory. The dense teacher stays in place. Each candidate gets one local reference request with two single-token choices. The reranker logit is log P(A) minus log P(B), where A means relevant. This is an experimental relevance signal. Compare it with the cross-encoder on the same held-out queries before scaling up. Keep the same prompt, model, data and shard settings on resume.

Run `python3 scripts/colab/test_omni_seed.py -v` with the ML dependencies for offline checks including both one-step training paths.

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

Import the table, weights and vocabulary directly into a sealed EOS package.

```bash
/tmp/eos import-static-embedder --source ./embed_static/static_export --weight-dtype q8 \
  --out ./dist/eos-embed-v2-static.sealed.mll --json
/tmp/eos embed-static --json ./dist/eos-embed-v2-static.sealed.mll "vector search"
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

## Qwen4-35B-A3B serving with GPU-resident experts

[eos_qwen4_resident_serve_colab.ipynb](eos_qwen4_resident_serve_colab.ipynb) loads the packed expert bank into CUDA memory once and checks incremental HTTP generation. The cell defaults to Q4 on an A100. It uses the cache from the earlier native notebook on the same VM, checks a warm streaming request, and leaves the service running on loopback.

Build `eos-qwen4-resident-linux-amd64` with `CGO_ENABLED=0 go build -o eos-qwen4-resident-linux-amd64 ./cmd/eos`. Set the notebook's Drive file ID and SHA-256 to match the uploaded executable. To run the same path locally, prepare the desired expert format and point `eos serve` at its cache.

```bash
eos qwen4 prepare --cache /path/to/cache --expert-formats tq3
eos serve --qwen4-cache /path/to/cache --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu --qwen4-dense-format q4 --listen 127.0.0.1:8080
```

Use `q4` to prepare and serve the 16.875 GiB Q4 expert bank. TQ3 stores the same bank in 12.1875 GiB with FP32 norms. Eos can keep the same 3-bit weight codes and store the norms in 8 bits, bringing the bank to 11.4844 GiB. Eos selects the smaller layout when GPU memory is tight. Pass `--qwen4-tq3-norm-bytes 1` to force 8-bit norms or `--qwen4-tq3-norm-bytes 4` to force FP32 norms. Allow extra GPU memory for the driver and execution workspace.

Dense projections, routing, and sequence state run on the CPU. Pass `--ngram-on-disk` during preparation to store the full n-gram table for offline generation.

`/v1/info` reports the startup expert transfers, resident weight bytes, and expert transfers during generation. Resident mode uploads weights at startup and transfers route IDs, coefficients, and activations as requests run.

### Matched A100 comparison

`bench_qwen4_resident.py` runs Q4 and TQ3 one after the other on an A100 using the same Eos executable, decoder precision, checkpoint revision, and request set. It forces 8-bit norms for TQ3 and verifies the startup and runtime expert transfer counters in each run. It times warm streaming HTTP requests and samples device memory throughout the run.

The quality check ranks answer letters on the 100 tinyARC test questions and scores 12 fixed WikiText-103 raw test excerpts. The report records exact dataset hashes, paired answers, and token-weighted perplexity over those excerpts. Eos computes the log probabilities with its decoder.

`POST /v1/score` accepts an `input` string and an optional `model` alias. With no `continuations`, `logprobs` holds the log probability of each token after the first, conditioned on its preceding tokens. With `continuations`, each string must append one distinct token to the encoded input. The server returns one next-token log probability per continuation, in request order, using the same prompt pass.

## Qwen4-35B-A3B native T4 generation

[eos_qwen4_35ba3b_native_colab.ipynb](eos_qwen4_35ba3b_native_colab.ipynb) runs all 40 text layers through Eos on a T4. It checks the CUDA driver before preparing the checkpoint and stages eight selected experts at a time in a 13.5 MiB GPU weight buffer. The notebook uses host RAM for the 16.875 GiB packed expert bank when memory permits, and otherwise reads selected pages from the VM disk. The dense projections, attention, routing, and token generation run in Go on the CPU. The notebook writes logs and a report to `MyDrive/eos-needle-foundry/qwen4-native-t4`.

Build the Linux amd64 `eos-qwen4-paged-linux-amd64` executable with `CGO_ENABLED=0 go build -o eos-qwen4-paged-linux-amd64 ./cmd/eos`. Put it in `MyDrive/eos-needle-foundry` and set the notebook's Drive file ID and executable digest. The notebook uses the Drive API for the executable and the reports. If Google sign-in fails, upload the executable in the notebook's browser file picker. The CUDA path uses the NVIDIA driver and the kernels embedded in the Go binary.

```bash
./eos-qwen4-paged-linux-amd64 qwen4 gpu-check
./eos-qwen4-paged-linux-amd64 qwen4 prepare --cache /content/eos-qwen4
./eos-qwen4-paged-linux-amd64 qwen4 generate --cache /content/eos-qwen4 \
  --backend cuda --prompt 'The capital of France is' --max-tokens 12
```

Preparation downloads about 70 GB and keeps about 24 GB on disk. Use `--expert-storage disk --dense-format q4` to generate on a standard-RAM runtime. Add `--ngram-on-disk` during preparation to save the roughly 41 GB n-gram table and run offline. The default cache fetches the n-gram rows it needs. A local GPU smoke test can use `--dense-only` during preparation and `--stream-experts` during generation to fetch selected checkpoint slices on demand.

## Qwen4-35B-A3B native Go layer

[eos_qwen4_native_layer_colab.ipynb](eos_qwen4_native_layer_colab.ipynb) runs the first Qwen4 decoder layer for three tokens on the Colab CPU. It reads about 230 MB of pinned checkpoint ranges on a cold run. The warm FP32 and Q4 expert runs record elapsed time, peak process RSS, expert selection, and hidden-state differences. A T4 High-RAM session can run this check with its CPU.

The notebook expects `eos-qwen4-layer-linux-amd64` in `MyDrive/eos-needle-foundry`. Build it on Linux amd64 with `CGO_ENABLED=0 go build -o eos-qwen4-layer-linux-amd64 ./cmd/eos-qwen4-layer`. Update the notebook's executable digest when replacing the binary. Reports are stored in `MyDrive/eos-needle-foundry/qwen4-native-layer`.

## Qwen4-35B-A3B gateway experiment

[eos_qwen4_35ba3b_colab.ipynb](eos_qwen4_35ba3b_colab.ipynb) runs the pinned Q4 checkpoint on a Colab A100 with 40 GB or an H100. Its 35.18 GB download stays on the runtime disk. Put a Linux `eos` binary at `/content/eos-linux-amd64`, or save it as `eos-qwen4-colab-linux-amd64` in the notebook's `MyDrive/eos-needle-foundry` folder. A Go-only build is sufficient for the serving process.

```bash
CGO_ENABLED=0 go build -o eos-linux-amd64 ./cmd/eos
./eos-linux-amd64 serve --lm-upstream qwen4-35b-a3b=http://127.0.0.1:8081 --listen 127.0.0.1:8080
```

Use the same `qwen4-35b-a3b` alias in the local OpenAI-compatible inference engine. Eos lists the model and provides chat, text completions, SSE streaming, and request counters. `upstream_openai` in `/v1/info` identifies the execution path. The notebook compares direct and Eos responses, exercises streaming, collects a syntax-checked Go-edit pilot, and saves its report and logs before stopping both processes.

---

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
