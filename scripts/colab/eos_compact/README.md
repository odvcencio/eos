# Compact EOS models on Colab

> **Research boundary:** This directory contains experimental Colab training, evaluation, and sidecar artifacts. It is not the Production Core and its results do not imply production support or release readiness. See [research vs production boundaries](../../../docs/research-boundaries.md).

These experiments produce two independent English text models. **Omni** maps a string to a normalized vector for search. **Needle LM** generates short answers with a causal decoder. Each language model adapter includes a small classifier over the decoder's own tokens. Omni never selects specialists.

## Start with Omni 563k

Use [Focus for retrieval, Refined for code or Sense for short sentence comparisons](FOCUS_SEARCH.md). All three fit below the original 563,301-byte limit. Each includes a tokenizer and produces a 512-dimensional unit vector for nonzero input. The optional four-bit document index takes 256 bytes per vector. Changing encoders requires a fresh index. These choices are independent of the Needle LM training pipeline.

The [standalone Omni 563k notebook](../eos_omni_563k_colab.ipynb) carries the original one-bit table and public-data checkpoints. Upload it to Colab and run all cells for a CPU repack. Choose `refit` on a T4 for training, `evaluate` to measure the saved models or `research` for the longer selection experiments. Download the generated ZIP before stopping the runtime. Its `models/` folder contains data-only `.omni` files and matching Python references. Verify its `SHA256SUMS` after unzipping. The [builder](make_word.py) reads the seven pinned checkpoints from the shipped notebook as data and uses the current experiment sources. Pass `--run "$RUN"` to select a different trusted experiment directory with the listed inputs.

```sh
python3 scripts/colab/eos_compact/make_word.py --out EOS-Omni-563k-Colab.ipynb
```

## Train the original encoders and language models on Colab

Build the notebooks locally with Python 3.11 or newer. This step uses the standard library and reads only the listed experiment files. The three notebooks below contain no checkpoint, access token, private training set or checkout.

```sh
exp=scripts/colab/eos_compact
python3 "$exp/make_notebook.py" --out EOS-Models-Colab.ipynb
python3 "$exp/make_addon.py" --out EOS-Add-Needle.ipynb
python3 "$exp/make_selective.py" --out EOS-Selective.ipynb
python3 "$exp/run.py" both --compact --plan
```

Upload the first notebook at [Colab](https://colab.research.google.com/). Select an A100 with high RAM. Check the available compute units before starting. The preview prints every command without training. Choose `target` as `embedder`, `language` or `both`. Both runs share the GPU sequentially and keep their own checkpoints, vocabularies and evaluation sets.

| Preset | What it runs |
| --- | --- |
| `compact` | Default. Trains portable Q1–Q3 embedders, a seven-layer language model, seven skills and two optional note readers. |
| `donors` | Compares random, Inkling, Qwen4 and joint lexical initialization. The language branch trains a ten-layer decoder with four skills. |
| `research` | Includes the donor trials, six-task retrieval comparisons, similarity tests, a contextual encoder, weight sharing, extended pretraining and the larger seven-skill model. |

The full run takes hours, uses substantial scratch space and consumes Colab compute units. The notebook checks for BF16 support. It fetches public inputs at recorded revisions, computes hashes, uses safetensors and runs the training scripts in a new directory derived from their digest. Inspect [the stage definitions](run.py), [the retrieval data](retrieval_data.json), [the lexical donors](lexical.json), [the comparison models](references.json) and [the language data](lm_data.json) before running.

Rerun the training cell on the **same VM** after an interruption. Completed stages check their saved hashes. Pretraining can resume from its local optimizer state. The downloaded inference checkpoints do not restore the entire training directory. Switching presets or source revisions is simplest on a fresh VM. Download the archive before disconnecting, verify it locally, then release the GPU. No Drive mount is needed.

The two follow-up notebooks run on an L4 or A100. If you want to train the selective reader or calibrate the date example later, select `export_notes` in the optional download cell of the compact or research language run. Save `EOS-Notes.zip` as well as the main checkpoint archive. It includes the public training question index and both public evaluation splits for these experiments.

## Reduce memory during decoder pretraining

Run `python3 pretrain.py --loss-chunk-tokens 4096` from the prepared training directory to calculate full-vocabulary loss for 4,096 positions at a time. The default batch contains 32,768 positions. A smaller chunk reduces logit storage and adds kernel launches. The option also applies during validation. Keep the same value on resume. Zero selects the original loss and works with older checkpoints.

The sampler stores each corpus token in two bytes on the GPU. It widens only the selected training windows to 32-bit IDs. Check `peak_mib`, `tokens_s` and validation loss together when comparing runs. Floating-point gradient accumulation order can change with chunk size.

## Build and unpack

Run from the EOS checkout. The optional `grammar_subset` tag omits the programming-language grammars from these two narrowly scoped binaries. Use the normal build for the full EOS CLI and compiler. On a cross-build host, set `GOOS` and `GOARCH` to the installation target. Preserve the source revision and append `+dirty` for local changes when using the snapshot fallback in [compactversion](../../../internal/compactversion/revision.go).

```sh
exp=scripts/colab/eos_compact
CGO_ENABLED=0 go build -buildvcs=true -tags grammar_subset -trimpath -ldflags="-s -w" -o eos-omni ./cmd/eos-omni
CGO_ENABLED=0 go build -buildvcs=true -tags grammar_subset -trimpath -ldflags="-s -w" -o eos-needle-lm ./cmd/eos-needle-lm
python3 "$exp/unpack.py" EOS-Models-Checkpoints.zip verified
```

The examples use short archive names. Substitute the actual filenames from the download cells. The unpacker requires a new output directory and verifies the member set, sizes, paths and SHA-256 manifest. Check the outer archive hash against the value printed in Colab. Use only archives from a trusted source. A matching internal manifest alone cannot prove who produced the archive.

## Embed text with the original static tables

These paths refer to the compact or research export. The 8,192-piece, 512-dimensional Q1 table is the starting point for a small CPU deployment.

```sh
table=verified/wide_planes/8192/full-vectors-512-q1.pyz
./eos-omni --model "$table" "find a quiet electric car" "battery powered vehicles"
printf '%s\n' "first document" "second document" | ./eos-omni --model "$table"
./eos-omni --model "$table" --tokens "battery powered vehicles"
```

The command returns one JSON array per line. Nonzero vectors have unit length. Skip zero vectors when building an index. Use the dot product for cosine similarity. Keep the identical model file for indexing and querying. A new file, including an alternative bit depth, requires re-embedding both sides. Each packed model has a fixed width. The Go runtime treats the `.pyz` as a data archive without executing Python inside it.

| File under `verified/` | Width | Vocabulary |
| --- | ---: | ---: |
| `planes/8192/full-tiny-vectors-128-q1.pyz` | 128 | 8,192 |
| `wide_planes/8192/full-vectors-256-q1.pyz` | 256 | 8,192 |
| `wide_planes/8192/full-vectors-512-q1.pyz` | 512 | 8,192 |
| `wide_planes/32768/full-vectors-512-q1.pyz` | 512 | 32,768 |

### Why the original files use `.pyz`

This is a ZIP archive that carries `tokens.json`, `codes.bin`, `scales.f16`, `meta.json` and an optional Python entry point for comparing implementations. In the 563,301-byte model the compressed entry point takes 2,993 bytes. The existing [static MLL table loader](../../../runtime/static_embedder.go) supports FP32, Q8 and Q4. This format stores one, two or three bits per coordinate without rounding a second time.

The deployed Go reader parses the data members and checks their hashes. It never invokes the Python entry point. Running `python3 model.pyz` explicitly executes that code and needs NumPy and tokenizers. Only use trusted archives and check the outer digest before executing them.

For the original sum-pooled tables the [Go encoder](../../../runtime/omni/model.go) stores bit planes and a scale per vocabulary entry, expands only the requested rows and normalizes the sum. It has no language model, search service or router dependency. Summation loses word order and struggles with negation and context. The newer [Omni 563k variants](FOCUS_SEARCH.md) use ordered pooling and can also be opened through the existing runtime.

For the existing EOS pipeline, `runtime.OpenEmbedder` and `runtime.LoadStaticTextEncoder` accept the packed format. The full CLI supports `eos embed-static --json "$table" "query"` and `eos eval-retrieval-static --json "$table" path/to/beir-dataset`. An index created with a previous model cannot be reused. To continue static training with [the existing trainer](../distill_eos_embed_v2.py), add `--mode static --static-init verified/seeds/omni-512 --static-dim 512` to the trainer's normal arguments. The other seeds are `omni-128` and `omni-256`. Supply the matching width. These are unrotated training tables with the tokenizer, trainable row weights and hashes. The 256-wide seed uses the larger 32,768-piece vocabulary. It is distinct from the small 256-wide deployment table.

## Ask the language model

The Q4 base and Q8 adapter files can be installed separately. Each pack operation creates a fresh directory. Use **one** of these commands. The compact and larger bases have incompatible adapters.

```sh
./eos-needle-lm pack --source verified/small_general \
  --adapters verified/updated/adapters --adapters verified/document_bank \
  --adapters verified/records/adapters --out bundle

# Alternative for the research export or the combined trial checkpoint archive
./eos-needle-lm pack --source verified/enhanced \
  --adapters verified/extended_update/adapters --adapters verified/extended_documents \
  --out larger
```

```sh
./eos-needle-lm ask --bundle bundle --json \
  --question "What is the capital of Japan? What is the chemical symbol for gold?"
./eos-needle-lm ask --bundle bundle --question "Classify this review. Review sentiment: negative or positive. Give one label." \
  --context "I loved this movie. The songs were wonderful."
printf '%s\n' '{"question":"What is the capital of France?"}' \
  '{"question":"What is the atomic number of oxygen?","use":"elements"}' \
  | ./eos-needle-lm ask --bundle bundle --jsonl
```

Use `--route-only` to inspect selection, `--use base` to disable specialists or `--use geography:1,elements:1` to force a relative mixture. Automatic routing considers the question's BPE unigrams and bigrams. Each calibrated classifier can abstain. The top two eligible scores are normalized to sum to one. The resulting LoRA deltas apply during the same generation. `news`, `review` and `reader` require context. Automatic reading also checks for repeated record structure. The weekday needle learns a countdown and the runtime reads its final answer after the delimiter. Base plus prompt and generated sequence use a 512-token window. Keep one process alive with `--jsonl` for low latency.

The [native session](../../../runtime/needle_lm.go) checks exact base identity, compatible shapes and gate metadata. To disable a skill, omit its `.needle` in the deployment directory or call `Remove` on a session. Keep the original weights unchanged. A source adapter is bound to hashes of the original config, tokenizer and safetensors. A packed needle is bound to the specific native base, including the quantization.

### Lower-memory Linux use

The tools run with no special environment variables. For a constrained device, try the following first with the seven-layer model and no notes.

```sh
GOMAXPROCS=1 GOMEMLIMIT=48MiB ./eos-needle-lm ask --bundle bundle --jsonl
```

Send one JSON request per line as above. This sets a [soft limit for Go-managed memory](https://pkg.go.dev/runtime#hdr-Environment_Variables). Allow extra RAM for the executable, transient allocations, the OS and any other processes. A lower limit can make decoding slower. For ten layers start at `64MiB`. The optional notes index has a separate cost, so omit it when testing a small device.

With the experiment's evidence archive, [check_memory.py](check_memory.py) replays a fixed set of 576 interleaved requests under both the default and selected limits. It checks the input digests, prompt and output token counts, answer text, adapter IDs, weights and stopping reasons. It needs Linux procfs, Python 3.11+ and the exact matching bundle with seven needles. The files from a new training run will have different hashes.

```sh
python3 "$exp/unpack.py" EOS-Evidence.zip evidence
python3 "$exp/check_memory.py" --cli ./eos-needle-lm --bundle bundle \
  --evidence evidence --out memory.json
```

For the ten-layer bundle use `--variant ten --mib 64` and a different output path.

### Optional public notes

These readers belong to `small_general`. Keep them separate from the automatic bank. Use the following steps once.

```sh
./eos-needle-lm pack --source verified/small_general \
  --adapters verified/note_reader/adapters --adapters verified/note_choice/adapters \
  --out notes-build
cmp notes-build/base.mll bundle/base.mll
mkdir notes
cp notes-build/choose.needle notes-build/facts.needle verified/notes.jsonl.gz notes/
./eos-needle-lm ask --bundle bundle --notes notes --use choose --json \
  --question "Who wrote Pride and Prejudice?"
```

This uses a separate lexical index over the training questions only. The model sees three matching question/answer pairs. `--use choose` emits a position and returns that note's answer. `--use facts` generates an answer from the retrieved text and is the default when `--notes` is specified. The index costs additional memory at startup. These are open-book results. A position can be valid while the answer is wrong. Keep the option off for closed-book evaluation.

For a reader that can decline, run `EOS-Selective.ipynb` with `EOS-Notes.zip` and the seven-layer starter described below. The notebook creates training examples by looking up a training question with its own row excluded. It teaches the frozen decoder a fourth response, `?`, for cases where no retrieved answer matches. The model still makes mistakes. Treat the selected answer as a lead to check.

```sh
python3 "$exp/unpack.py" EOS-Verify.zip selective
./eos-needle-lm pack --source verified/small_general \
  --adapters selective/new/adapters --out verify-build
cmp verify-build/base.mll bundle/base.mll
cp verify-build/verify.needle notes/
./eos-needle-lm ask --bundle bundle --notes notes --use verify --json \
  --question "Who wrote Pride and Prejudice?"
python3 "$exp/selective.py" --out selective.json native --cli ./eos-needle-lm \
  --bundle bundle --notes notes/notes.jsonl.gz --cases verified/examples/notes_closed.jsonl
```

In JSON, an intentional decline has `stop_reason` equal to `abstained` and an empty answer. Plain text prints `unknown`. An invalid selection is counted separately. The name `verify` is an adapter ID. A prediction does not establish that a claim is true.

## Train one more needle

Use the second notebook when you already have a compact decoder. It uses a new runtime and does not repeat pretraining or require the earlier working directory. A starter contains 25 files with a manifest. It leaves out private source code, original training corpora and executables. Generate it from an unpacked checkpoint if you do not already have it.

```sh
python3 "$exp/addon_kit.py" verified --out EOS-Needle-Starter.zip
```

For the ten-layer model add `--enhanced`. Upload the starter in the Colab Files sidebar and run `EOS-Add-Needle.ipynb`. The built-in exercise teaches the decoder to write dates in ISO form. The answer is generated token by token. There is no date conversion rule in the serving path.

The baseline pairs dates with geography and chemistry. Training, development and test dates are disjoint. Date plus ordering is an unseen combination in this setting. A second set of 1,000 new dates measures how well changes transfer.

**To reproduce the recommended seven-layer date variant**, upload `EOS-Notes.zip` and enable all three options.

- `expose` trains on single questions that also activate a frozen skill.
- `ordering_pairs` adds 384 training examples for date plus ordering. This becomes a trained combination.
- `calibrate_dates` refits only the classifier on additional phrasings and unrelated questions. The notebook also tests 1,000 new date requests and 1,000 date mentions that do not request conversion. Inspect `calibration.json` in the downloaded archive. The ordinary result without this step uses `metrics.json`.

Keep this extra needle separate until you have checked its effect on existing questions. The classifier can still fire on an unrelated mention of a date.

For a different task, turn off the two date-specific options, select a new lowercase ID and supply a non-sensitive JSONL file. The IDs `auto`, `base`, `choose`, `facts`, `verify` and the names already in your starter are reserved. Each line has `split`, `question` and `answer`. Optional fields are `context` and `partner`. Give a mix of positive examples and phrasings. Reserve disjoint questions, or disjoint passages for a document task, for `dev` and `test`. Include single-task training rows. The following lines illustrate the schema only. A working training set needs many more examples.

```json
{"split":"train","question":"Expand the abbreviation CPU.","answer":"central processing unit"}
{"split":"train","question":"Expand the abbreviation CPU. What is the capital of Japan?","answer":"central processing unit | Tokyo","partner":"geography"}
{"split":"dev","question":"What does CPU stand for?","answer":"central processing unit"}
{"split":"test","question":"Write CPU in full.","answer":"central processing unit"}
```

A partner uses one frozen adapter. Pair answers follow prompt order, separated by ` | `. The incremental notebook uses the ordinary short-answer format, with 16 tokens for a single answer and 24 for a pair on the benchmark. The structured weekday and record lookup skills have additional requirements and are excluded as training partners. Use held-out examples to evaluate both the new task and any change to previous answers. A high task score on the training set is insufficient.

Download the result, then package the extra skill alongside the original seven. The adapter archive contains trained factors, its classifier, hashes and scores. Custom input text stays out of the exported results. The built-in demonstration also records its public test cases and predictions.

```sh
python3 "$exp/unpack.py" EOS-Needle-Starter.zip starter
python3 "$exp/unpack.py" EOS-New-Needle.zip result
./eos-needle-lm pack --source starter/base --adapters starter/bank \
  --adapters result/new/adapters --out expanded
./eos-needle-lm ask --bundle expanded --json --question "Convert 4 October 2013 to ISO date."
```

### Example with a custom passage

The run includes `queue-example.jsonl` with 600 fictional support requests. To replay this experiment, use the seven-layer starter, name the needle `queue`, set `custom_jsonl` to `queue-example.jsonl` and turn on `requires_context`. Use three epochs, length 80 and leave all three date exercise switches off. The file contains 480 training, 60 development and 60 test rows. Each split follows the same two sentence patterns with different numbers. Include independently written messages before drawing conclusions about generalization.

To evaluate the prebuilt result, put `queue.needle` alongside copies of the original seven-layer files in a new directory. A second call using `--bundle bundle` restores the original selection without modifying any model file.

```sh
mkdir queue-bundle
cp bundle/base.mll bundle/*.needle queue.needle queue-bundle/
./eos-needle-lm ask --bundle queue-bundle --json \
  --question "Which queue, refund or shipping?" --context "Order 18138 has not been delivered."
```

## Check the artifacts

Run the small offline Python tests with NumPy installed. `verify_omni.py` also needs the Python `tokenizers` package. The CPU evaluators use the actual binaries. Run the Go checks on the designated build host when working on chi-1.

```sh
python3 -B -m unittest discover -s "$exp"
go test ./runtime/omni ./cmd/eos-omni ./cmd/eos-needle-lm ./internal/compactversion
go test ./runtime -run '^Test(OpenEmbedder|Embedder|Static|EvaluateStatic|Needle|.*Loop|.*LoRA|PretrainedLM)'
python3 "$exp/verify_omni.py" --cli ./eos-omni "$table"
python3 "$exp/evaluate_lm.py" --cli ./eos-needle-lm --bundle bundle \
  --cases verified/examples/test.jsonl --out native.json
python3 "$exp/audit_needle.py" --cli ./eos-needle-lm --before bundle --after expanded \
  --cases verified/examples/test.jsonl verified/examples/closed.jsonl --out impact.json
python3 "$exp/compare_deployment.py" --cases verified/examples/test.jsonl \
  --native native.json --simulation verified/reports/records/test.json
python3 "$exp/score_notes.py" --cli ./eos-needle-lm --bundle bundle --extract \
  --notes notes/notes.jsonl.gz --cases verified/examples/notes_closed.jsonl --out open.json
python3 "$exp/time_cpu.py" --cli ./eos-needle-lm --bundle bundle --repeats 32 --out timing.json
```

The impact check compares hashes for the base and every previous needle. It checks the ordered selection and weights for each distinct request, then runs both decoders on changed routes. With unchanged routes, the deterministic decoder has identical inputs.

The Colab benchmark simulates Q4 and Q8 arithmetic. It can differ from native CPU decoding even when the selected adapters and their weights are identical. Compare prompt hashes before interpreting any discrepancy. An `oracle` score means the evaluator supplied the correct adapter IDs. No reference answer is given to the decoder. `base` disables all adapters, and `wrong` selects an unrelated one.

## What the experiments established

We inspected the [Inkling 2 Mini Base checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) and [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Their input embedding matrices have shapes 201,024 × 2,304 and 248,320 × 2,048. They use different tokenizations and internal architectures. [The Inkling documentation](https://huggingface.co/docs/transformers/main/model_doc/inkling2_loop) describes looping layers 6 through 17. We tested the ideas of lexical transfer and shared depth separately.

- [Lexical initialization](lexical.py) uses verified ranges of the two input tables, maps shared spellings through the respective tokenizers, then centers and projects the features. We never merged full transformer weights. On six English retrieval tasks the 256-dimensional joint initialization gained 0.0024 nDCG@10 over the same random-start training recipe. Its paired 95% interval included zero. The selected portable models learn their own vocabulary and vectors with supervision from MiniLM, BGE and public training labels.
- [Depth distillation](depth.py) compares two 25,337,344-parameter decoders distilled from the EOS ten-layer model. Reusing three layers reduced mean simulated Q4 validation loss from 3.068 to 3.038. The ordinary seven-layer decoder uses fewer passes. The 33,499,648-parameter alternative keeps all ten distinct layers and received longer pretraining. All three variants descend from an independently initialized model trained on public text.
- [The six-dataset comparison](retrieval_report.py) reports an equal-weight mean over SciFact, NFCorpus, FiQA, SciDocs, ArguAna and TREC-COVID. It includes all 3,727 queries. A sensitivity check removes 25 detected training overlaps on the latter three datasets. It cannot exclude every form of contamination. Paired intervals resample queries within each dataset. Many configurations were compared on one seed, so the intervals are descriptive.
- The small language models handle specific short-answer skills much better than open-domain questions. They can generate plausible false answers and choose an incorrect note. These are experimental models. There is no automatic change to the production default.

Model and dataset revisions are recorded for reproducibility. Review the upstream terms before redistributing artifacts or data.

### Train a shared decoder in two stages

To try a shorter first stage, run `python3 depth.py --base pretrained --out staged --shared --stage-depth` with the prepared corpora. For the first half of training, the student visits each of its seven layers once. It then repeats the middle three layers for ten visits. Validation and export always use all ten visits. Compare against `--shared` alone with the same steps, seed and base. For an even number of steps this cuts student layer visits by 15%. The teacher, output projection and optimizer still run at each step.
