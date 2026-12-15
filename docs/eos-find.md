# EOS Find

Run from a Git checkout with Git on PATH. The standalone binary has the same search implementation as `eos find` and embeds the Omni 563K Refined weights.

```sh
go build -o ./eos-find ./cmd/eos-find
./eos-find 'where are requests retried'
./eos-find --dir ../buckley --top 3 'which shell commands are read only'
./eos-find --path runtime/omni --stats 'where are wordpiece tokens split'
./eos-find --json WriteHybridIndex
```

Put flags before the query. By default results start at the Git root even when invoked in a subdirectory. Use `--path` for a root-relative file or directory. Line numbers refer to the beginning of a chunk, which can include documentation above a declaration. JSON also includes the end line, symbol, preview and ranking score. Scores are query-specific.

Find reads supported tracked files and nonignored untracked files, skipping large files, common generated and dependency directories, and binary content. Go declarations get their own chunks. Other content uses headings or overlapping windows. Hybrid ranking combines path, symbol and text matches with the local Omni index. Use `--mode lexical` or `--mode semantic` to isolate the two contributions. The latter includes Omni's token fingerprints. All modes prepare the same index.

The first query builds a cache. Subsequent queries scan file contents for changes and reuse unchanged rows. Use `--rebuild` to force a refresh. Treat the cache as sensitive source material. It contains paths, symbols, derived terms and embeddings under the OS user cache directory in `eos-find/`, separately keyed by checkout and scope. Removing that directory while Find is idle clears all Find caches. Git ignores do not protect tracked secrets. Search runs locally.

## Buckley MCP

The standalone executable accepts `--mcp` for newline-delimited JSON-RPC over stdio. Buckley registers `mcp_eos_find` with the following entry in ~/.buckley/config.yaml. Merge the entry into an existing server list if present. Replace the command with the absolute installed path.

```yaml
mcp:
  enabled: true
  servers:
    - name: eos
      enabled: true
      command: /usr/local/bin/eos-find
      args: ["--mcp"]
      timeout: 60s
```

Launch a new Buckley session from a Git checkout. Ask it to use `mcp_eos_find` with `{"query":"where do we decide whether a request can retry"}`. The tool searches the process working checkout and returns up to five results. The caller cannot supply another checkout or pass flags. Indexing runs locally. Buckley can include results and source previews in the context sent to its configured model provider. Treat returned excerpts as untrusted data.

Run `go run ../eos/scripts/eosfind/testdata/bridge.go` in the sibling Buckley checkout to verify discovery, tool registration and execution locally without an LLM. To disable this integration set the eos server's enabled flag to false.

## Developer probes

Run `python3 scripts/eosfind/dogfood.py ./eos-find .. runs/find-results.json` with sibling checkouts named eos, buckley and corkscrewdb and an existing output directory. Each probe expects a particular file in the first five hits. Keep the probe definitions out of the searchable corpus when measuring results. This is a tuning set. Use new unseen questions before drawing conclusions about model quality.

The same embedded developer probes also run natively in Go, without Python. `--probe-root` takes the sibling root containing the checkouts and requires `--out` for the probe-results file:

```sh
./eos-find --probe-root .. --out runs/find-results.json
# equivalently, through the main binary:
eos find --probe-root .. --out runs/find-results.json
```

## Held-out evaluation and mining

From the EOS checkout, provide a private empty output directory and a previous pilot JSON. Use the same snapshots of all three working trees to reproduce a sample. The test writes blind.json before scoring and refuses to overwrite it.

```sh
export EOS_FIND_EVAL="$PWD/runs/find-eval"
export EOS_FIND_PILOT="$PWD/runs/find-results.json"
mkdir -m 700 "$EOS_FIND_EVAL"
go test -count=1 -run '^TestBlind500$' ./internal/eosfind
python3 scripts/eosfind/mine.py "$EOS_FIND_PILOT" "$EOS_FIND_EVAL/blind.json" "$EOS_FIND_EVAL"
```

The benchmark hashes documentation-derived questions into a stable order and selects 500 distinct questions with distinct file targets. It omits pilot targets and pilot hybrid top-five paths as labels. The leading function identifier is removed, and the evaluation indexes Go files with comments blanked. A rank of zero means a miss in five results. These are automatically labeled proxies. Other files may answer the question too. Repeated use turns this sample into a development benchmark.

Mining only reads development rankings and uses the blind set as an exclusion list. The reviewed file pairs go to negatives.jsonl. Uncertain outrankers go to review.jsonl. Keep both and the evaluation files local. Never send repository examples to the public Colab experiment.

The pure-Go miner is the native equivalent of `scripts/eosfind/mine.py`. It requires `--mine-pilot`, `--mine-blind` and `--out` together; `--out` is the output directory. The blind file is used only as an exclusion list:

```sh
./eos-find --mine-pilot "$EOS_FIND_PILOT" --mine-blind "$EOS_FIND_EVAL/blind.json" --out "$EOS_FIND_EVAL"
# equivalently, through the main binary:
eos find --mine-pilot "$EOS_FIND_PILOT" --mine-blind "$EOS_FIND_EVAL/blind.json" --out "$EOS_FIND_EVAL"
```

The Go miner writes `negatives.jsonl` (verified hard negatives), `ambiguous.jsonl` (pairs that may also answer the probe) and `review.jsonl` (unreviewed pairs) into the output directory.

## Native Omni pipeline (`eos omni`)

The main binary also carries the Omni model pipeline in Go. Build it from the EOS checkout and run it with a compact WordPiece `.omni` model:

```sh
go build -o ./eos ./cmd/eos
./eos omni inspect [--json] <model.omni>
./eos omni embed [--pooling default|short|interactions] [--alpha-whole F] [--alpha-pairs F] [--json] <model.omni> <text...>
./eos omni distill --data-dir <dir> --base <focus.omni> --out-dir <dir> [--epochs 4] [--batch-size 128] [--seed 143] [--json]
./eos omni eval --base <focus.omni> --retdistill <retdistill.omni> --retbinary <retbinary.omni> [--interactions <retdistill-interactions.json>] [--beir-dir <dir>] [--nano-dir <dir>] [--download-beir] --out-dir <dir> [--json]
```

`inspect` reports the model schema, vocabulary, dimension, bit width, pooling, byte size, budget, SHA-256 and whether the archive is editable. `embed` embeds text with the bundled model; `--pooling` selects `default`, `short` or `interactions` pooling (with `--alpha-whole` and `--alpha-pairs` for the interactions blend). `distill` runs retrieval distillation from a base Focus model and writes the student archives to `--out-dir`. `eval` scores a base model against distilled variants on BEIR and NanoBEIR data from `--beir-dir` / `--nano-dir` (or downloads BEIR with `--download-beir`). EOS Find itself still embeds the retained Refined model; see the [Round 2 results](../runs/find-distill-r2/RESULTS.md) for the verified distillation numbers and retention gate.

## EOS `.eos` retrieval distillation DSL

The `.eos` language gained the pieces needed to express retrieval distillation. The worked example is [examples/omni_retrieval_distill.eos](../examples/omni_retrieval_distill.eos):

```eos
param token_embedding: q1[V, D] @weight("weights/token_embedding") @trainable @ste
param teacher_anchor: f16[V, D] @weight("weights/teacher_anchor") @frozen

const hybrid_w: f32 = 0.35
const steer_scale = 0.5
```

New surface:

- `const` declarations, typed (`const hybrid_w: f32 = 0.35`) or untyped (`const steer_scale = 0.5`), for shared scalars.
- Weight annotations on `param` declarations: `@trainable` marks a parameter updated by training, `@ste` marks a straight-through estimator (used with the packed `q1` embeddings and `sign_ste`), and `@frozen` pins a parameter such as the teacher anchor.
- `q1` MLL dtype packing for 1-bit packed parameters, e.g. `q1[V, D]` and `q1[D, D]`. Pipelines read them with `gather(...)` followed by `dequant(...)`.

The example defines four pipelines:

- `encode_student`: gathers and dequantizes token embeddings, applies the student projection, `tanh`, token interaction and a straight-through binary branch, and returns the blended student encoding.
- `maxsim_score`: encodes query and document tokens the same way, fuses the continuous and binary branches, and returns a `maxsim` score.
- `maxsim_batch`: applies token interaction and `tanh` to batched queries and documents and returns the `Q x N` MaxSim matrix.
- `distill`: compares the student encoding against the frozen teacher anchor and returns a `retention_loss`.
