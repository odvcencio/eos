# Serving Qwen4-35B-A3B with Eos

Eos serves the 40-layer **Qwen4-35B-A3B** hybrid MoE decoder (`30` Gated DeltaNet + `10` Indexed Sparse Attention layers, `256` routed experts/layer with `top_k=8`, `1` shared expert, `160M`-row Per-Layer Embeddings, and `248,320`-token vocabulary) natively from a single Go binary across **NVIDIA CUDA (`sm_80`–`sm_120`)**, **Apple Silicon Metal 4**, and **Vulkan 1.1** — with zero Python, PyTorch, or llama.cpp dependencies at runtime.

Pre-packed 3-bit TurboQuant (`tq3g128-v1`) routed expert banks and prebuilt binaries are published at:

- Hugging Face: [`M31-Labs/Qwen4-35B-A3B-Eos-TQ3`](https://huggingface.co/M31-Labs/Qwen4-35B-A3B-Eos-TQ3)
- Binary layout spec: [`docs/qwen4-tq3-format.md`](qwen4-tq3-format.md)

## Architecture & Memory Budget

| Component | Representation | Footprint |
| --- | --- | ---: |
| Routed experts (40 layers × 256 experts) | 3-bit TurboQuant (`tq3g128-v1`, 1-byte log norms in GPU RAM) | **11.48 GiB** GPU |
| Dense projections, routers, shared experts, vocab head | Group-64 Q4 / BF16 | **~4.2 GiB** GPU |
| Per-Layer Embeddings (`160M` rows) | Compact `q4row` on-disk cache (`eos qwen4 prepare`) | **10.73 GiB** disk (vs 38.15 GiB BF16) |
| Total offline disk cache | TQ3 experts + Q4 dense + `q4row` PLE | **~29.6 GiB** disk |
| KV cache (`--qwen4-kv-format q4`) | 4-bit group-64 K/V + FP16 4-token sparse indexer keys | **6.25 KiB/token** (1M ctx ≈ 6.1 GiB) |
| Native DFlash2 block-diffusion drafter (optional) | 5-layer GQA + grouped dynamic conv (`--qwen4-dflash-dir`, BF16) | **~0.74 GiB** GPU (+40 MiB/seq ring KV) |
| Stock Qwen4 MTP speculative layer (optional) | 1-layer TQ3 MoE + sparse attention (`--qwen4-mtp-cache`) | **~0.55 GiB** GPU |
| Multi-LoRA specialist adapters (optional) | 40-layer BF16 Path A (`attn_out` + `shared_down`) | **5.31 MiB** per adapter |

## Quick Start

For the experimental six-field audit adapter, shared 500k-token archives
and the paired accuracy benchmark, see [Qwen4 evidence tuning](qwen4-intent.md).

### 1. Prepare an offline cache

```bash
eos_cache="$PWD/eos-qwen4-cache"

# Option A: download pre-packed TQ3 experts from Hugging Face, then prepare dense + PLE locally
hf download M31-Labs/Qwen4-35B-A3B-Eos-TQ3 --local-dir "$eos_cache/c06f0c19d9411aba77f8d5948f69ae825c7161cb"
eos qwen4 prepare --cache "$eos_cache" --dense-only --ngram-on-disk

# Option B: pack everything directly from the upstream Qwen4 checkpoint
eos qwen4 prepare --cache "$eos_cache" --expert-formats tq3 --ngram-on-disk

# Optional: prepare the stock Qwen4 Multi-Token Prediction (MTP) speculative draft layer
eos qwen4 prepare-mtp --cache "$eos_cache"
```

### 2. Serve with 1M context, `q4` KV, and prefix caching

```bash
eos serve \
  --listen 127.0.0.1:8080 \
  --qwen4-cache "$eos_cache" \
  --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu \
  --qwen4-tq3-norm-bytes 1 \
  --qwen4-profile resident \
  --qwen4-kv-format q4 \
  --qwen4-prefix-cache-mib 4096 \
  --max-length 1048576
```

`--qwen4-profile resident` automatically enables the full GPU-resident stack (`block=64`, GPU DeltaNet/IndexedAttention/ResidualMix/Router/Shared/TQ3/VocabHead, decode graphs/single-command-buffer dispatch, and device greedy readout).

### 3. Serve with Native DFlash2 Block-Diffusion Speculative Decoding (Recommended)

Eos includes a clean-room native Go + Metal 4 + CUDA implementation of **DFlash2** block-diffusion speculative decoding (compatible with the open-weights Apache-2.0 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) 395M drafter: 5 causal GQA layers, two-tap grouped dynamic convolutions, rank-256 top-16 candidate path selector, 2048-token sliding ring KV). Unlike MTP, DFlash2 composes cleanly with `--qwen4-prefix-cache-mib`:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$PWD/eos-qwen4-dflash2"

eos serve \
  --listen 127.0.0.1:8080 \
  --qwen4-cache "$eos_cache" \
  --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu \
  --qwen4-tq3-norm-bytes 1 \
  --qwen4-profile resident \
  --qwen4-kv-format q4 \
  --qwen4-fp16-state delta \
  --qwen4-prefix-cache-mib 4096 \
  --qwen4-shared-format bf16 \
  --qwen4-dflash-dir "$PWD/eos-qwen4-dflash2" \
  --qwen4-dflash-format bf16 \
  --qwen4-dflash-tree off \
  --qwen4-dflash-prompt-lookup \
  --max-length 1048576
```

- `--qwen4-dflash-format`: `bf16` (default; `relDiff=2.0568e-05` CUDA), `q4mlp` (group-64 Q4 FC+MLP with BF16 attention/convs), `q4` (INT8 TC8 Q4 backbone), `nvfp4mlp` (`BF16` attention + Blackwell `sm_120a` FP4 FC+MLP), `nvfp4q4` (`Q4` attention + `sm_120a` FP4 FC+MLP), or `nvfp4` (full Blackwell `sm_120a` FP4 tensor core backbone).
- `--qwen4-dflash-vocab-limit N`: optional shortlisted draft-head vocabulary size (`0` keeps full `248,320` rows; e.g. `65536` reduces `q4`/`nvfp4mlp` round latency to **`0.85–0.93 ms/round`** on RTX 5070 Ti and **`0.65–0.71 ms/round`** on RTX PRO 6000).
- `--qwen4-dflash-prompt-lookup` (`true` by default when DFlash2 is enabled): bypasses DFlash2 neural drafting at `0 ms` whenever `>= 4` trailing tokens match prompt/output history.
- `--qwen4-dflash-tree off|auto|1fork` (`off` by default): enables 1-fork / 2-branch confidence-triggered speculative tree verification across shadow DeltaNet & sparse/sliding KV banks.
- `--qwen4-batch-dflash`: enables round-robin DFlash2 speculation across concurrent active continuous-batching scheduler requests.
- `--qwen4-shared-format bf16|q4|nvfp4` (`bf16` by default): selects the resident shared-expert weight format on GPU (`nvfp4` targets Blackwell `sm_120a` tensor cores).
- `--qwen4-expert-uva-layers N` (`-1` auto by default) & `--qwen4-expert-uva-banks M` (`0` = use `--qwen4-expert-uva-layers`): on CUDA, places routed-expert banks into zero-copy pinned-host UVA memory instead of VRAM in **`down`-first** order (`98 MiB` `down` banks from trailing layers downward before `196 MiB` `gate_up` banks in TQ3-log8). `-1` automatically spills just enough banks when CUDA free VRAM at startup is below `need + 3.875 GiB` (no spill on 24–96 GiB cards; auto-spills `8` `down` banks = `0.77 GiB` on 16 GiB Windows WDDM so all `40` `gate_up` banks stay in GDDR7), while `uva-layers=0` forces all 80 banks into VRAM and `uva-banks=M` pins an explicit bank count.
- Use `--qwen4-dflash-block 8` (default) for math, reasoning, and structured output (**129.5–155.1 tok/s** on Apple M4 Pro), or `--qwen4-dflash-block 6` for open-ended code/GLSL authoring (**74.4 tok/s** on Apple M4 Pro).

### 4. Serve with Stock Qwen4 MTP or Prompt Lookup Speculative Decoding

For lowest single-stream reasoning latency (mutually exclusive with `--qwen4-prefix-cache-mib > 0`):

```bash
eos serve \
  --listen 127.0.0.1:8080 \
  --qwen4-cache "$eos_cache" \
  --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu \
  --qwen4-tq3-norm-bytes 1 \
  --qwen4-profile resident \
  --qwen4-kv-format q4 \
  --qwen4-mtp-cache "$eos_cache" \
  --qwen4-mtp-tokens 1 \
  --max-length 1048576
```

> **Tip:** On bandwidth-bound unified-memory systems like Apple M4 Pro, `--qwen4-mtp-tokens 1` (`B=2` zero-TG `TQ3_PAIR` verification + fused lazy anchor/draft) consistently outperforms `K=2` or `K=3` because each extra draft token adds a full 254 MiB `VocabHead` read. On higher-bandwidth discrete CUDA GPUs, `--qwen4-mtp-tokens 2` can be tested for workloads with high acceptance.

Or enable zero-extra-weight prompt-lookup speculative verification for verbatim extraction and code editing:

```bash
eos serve \
  --listen 127.0.0.1:8080 \
  --qwen4-cache "$eos_cache" \
  --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu \
  --qwen4-tq3-norm-bytes 1 \
  --qwen4-profile resident \
  --qwen4-kv-format q4 \
  --qwen4-prompt-lookup \
  --max-length 1048576
```

### 5. Query via OpenAI-Compatible API

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain how Gated DeltaNet keeps state constant in context length."}],
    "max_tokens": 256,
    "temperature": 0,
    "stream": true
  }'
```

Inspect runtime telemetry (resident expert bytes, KV format, sparse indexer status, MTP draft/acceptance stats) at `GET /v1/info`.

## Scoring and streaming

`POST /v1/score` returns natural log probabilities in request order. With
`continuations`, each choice must append one distinct token without changing
the input tokens. Without choices, the server scores each input token after
the first. Omitting `score_mode` or setting it to `"reference"` selects the
original token-by-token calculation.

To score up to 32 choices with one resident prefill, use a model configured
for resident prefill and request `"score_mode":"resident"`.

```json
{
  "model": "qwen4-35b-a3b",
  "input": "Choose a letter.\n",
  "continuations": ["A", "B", "C", "D"],
  "score_mode": "resident"
}
```

**Resident scoring is approximate.** Quantized prefill can reorder close
choices. Use the reference mode for comparable evaluation scores. The
resident mode requires continuations and does not silently switch to
reference scoring.

With continuous batching, `--qwen4-interleave-prefill` advances existing
streams once between prompt blocks while admitting another request. It is
off by default. It can shorten the longest pause while increasing the number
of smaller pauses and delaying the arriving prompt's first token. The
scheduler skips this step while a speculative verifier is active.

Qwen4 accepts `response_format` set to `{"type":"text"}` and `tool_choice`
set to `"auto"` or `"none"`. With `"none"`, the server omits tool definitions
and leaves generated tool tags in the text.

### One continuing conversation

For a **single serial session**, start a resident server with
`--qwen4-continuation-cache --qwen4-prefix-cache-mib 3584 --qwen4-max-batch 1`.
This example budget covers the estimated Q4 session state at 524,288 tokens.
The budget limits which sessions can be retained. It does not reserve VRAM
or guarantee that a particular device can load this configuration.

Send the full conversation each turn. The slot checks the exact token prefix
and transfers ownership of its previous device session to the incoming
request. CUDA saves the recurrent state, convolution history and partial
index sums on the host at the last full prefill block. After generation EOS
rewinds to that boundary. The next call replays the partial block and the
assistant reply as serialized by the client. This preserves the cold prefill
partition even if the reply tokenizes differently. CUDA prompts shorter than
one block are not retained.
KV rows and completed index keys stay on device. Backends without checkpoint
support can reuse an exact end-of-turn prefix only.

The response header `X-Eos-Cached-Prompt-Tokens` reports how many input
tokens were reused. A divergent prompt, an exact repeat without cached logits
or a request exceeding the retained capacity starts fresh. Failed generations
may discard the session. This mode is opt-in. It supports one history per model
slot, requires resident prefill, disables continuous batching, and excludes
MTP and DFlash. The shared-prefix option below adds a second agent.

For a dedicated WSL server configured for 500k tokens,
add the flags above and run the following from the checkout. The probe uses
the original archive, appends five messages of about 1,000 tokens each, and
checks the resident prefill counter, the key and the host-clock upper estimate
on every turn. The earlier answer also appears in history, so the follow-ups
measure reuse and response consistency. Use the evidence evaluation below
for independent retrieval.

```sh
python3 scripts/bench_qwen4_continuation_wsl.py --output turns.jsonl
```

### Two agents on one CUDA archive

On a dedicated resident CUDA server with DFlash and MTP disabled, add
`--qwen4-shared-prefix --qwen4-continuation-cache --qwen4-prefix-cache-mib 3584 --qwen4-max-batch 1`.
The batch limit controls the number of physical GPU sessions in this mode.
Two requests may be in progress. Extra requests wait for an admission slot.

1. Send one common prompt to establish the archive. EOS retains the last
   complete prefill block boundary that fits the budget.
2. Send the full conversation with each independent continuation. Both
   requests must begin with the identical cached tokens, fit the allocated
   capacity and leave at least one new token. Use the same model and response
   format on all requests because the chat template affects the prefix.
3. Check `X-Eos-Cached-Prompt-Tokens` on each response. The retained boundary
   stays fixed through subsequent turns. The private suffix is prefilled
   again on each request.

The server interleaves decode in eight-token turns while a sibling waits.
It stores the shared KV rows and completed index blocks once on the GPU.
On handoff it copies only the branch's suffix, recurrent state, PLE history
and partial index sums to host memory. This consumes host bandwidth in
proportion to suffix length. The two agents share one GPU execution stream
and may both stream responses before either finishes. An incompatible
request gets HTTP 409 while another branch is suspended. Once idle the slot
can replace the archive on a cache miss. Use this opt-in mode for trusted
clients on a dedicated model slot.

Run the following against a fresh server with the 500k configuration.
The test checks the resident token counter, agent-specific answers, stream
overlap, a normal stop on each branch, and identical content and reasoning
on serial replays.

```sh
python3 scripts/bench_qwen4_agents_wsl.py --output runs/agents
```

On a 16 GiB RTX 5070 Ti with 30 UVA banks and DFlash off, the
496,832-token NIAH request passed with a cold TTFT of 130.77 seconds.
The branches reused 496,640 tokens each and prefilled 770 tokens in
total. Their first tokens arrived in 0.29 and 0.63 seconds. The streams
overlapped for at least 2.17 seconds. Both ended normally with the requested
key and their respective ticket numbers. These are single-run timings.

### Constrained output

For greedy decoding, a named strict `json_schema` response format masks
invalid token continuations. EOS emits compact JSON objects with sorted
keys. Every object must declare `properties`, require every property and
set `additionalProperties` to false. Supported values are nested objects,
arrays with one item schema, strings including string enums, integers,
booleans and null. Unsupported constraints, open-ended `json_object`,
stop strings, explicit thinking, sampling and test-time compute are rejected.
The grammar is bounded by size and depth. Serial CUDA serving with
`--qwen4-prompt-lookup --qwen4-max-batch 1` and the prefix cache disabled
can verify repeated text speculatively. A private copy of the grammar
checks every accepted token and the bonus token. If any token violates
the grammar or crosses the end of the object, EOS rewinds the host and
device state and uses scalar masked logits. Batched, DFlash and MTP
requests retain scalar constrained decoding. In a 5070 Ti check with
DFlash off, prompt lookup reproduced all 40 reference evidence answers
exactly. The verifier processed 341 draft blocks. Six separate JSON
copy prompts also passed. This checks correctness only.

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role":"user","content":"Return the sum of 12 and 7 as quantity."}],
  "temperature": 0,
  "max_tokens": 64,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "sum",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"quantity": {"type": "integer"}},
        "required": ["quantity"],
        "additionalProperties": false
      }
    }
  }
}
```

Chat also supports `tool_choice: "required"` and named function choices
such as `{"type":"function","function":{"name":"lookup"}}`. Supply up to
32 functions with parameter schemas in the same subset. Forced mode returns
one call with validated arguments and finish reason `tool_calls`. The client
executes the function. Do not combine forced tools with a response schema.
For both constraints, the server buffers SSE output until the object closes.
If the token limit interrupts the object, HTTP 422 is returned before any
stream data. Free text and automatic tool parsing retain normal streaming.

### Evidence evaluation

Run against a local server with enough context. Choose new seeds for a
held-out run and keep them fixed across conditions. The oracle sees only
three relevant records. Direct and evidence-first prompts see the same
archive with near-matching inventory codes and superseded or rejected facts.
A pass requires the correct sum and all three distinct integer record IDs,
with no extra fields or prose. The output file must be new. A failed case
produces a nonzero exit status and is included in the summary.

```sh
python3 scripts/eval_qwen4_evidence.py --constrained --lines 180,900,3600 \
  --seeds 3107,6043,7919 --output evidence.jsonl
```

Run `--styles direct,staged,linked,linked-staged` to isolate two interventions.
The staged schema asks for the assignment, code, baseline and adjustment
before the total. The scorer checks each intermediate value against its
source line. Linked modes first select the project assignment and all records
with its exact inventory code, including rejected and superseded entries.
This is a task-specific retrieval baseline. Its input token count and
accuracy must be reported separately from full-archive results. The linked
retrieval step runs in the Python harness outside the timed HTTP request.

### Held-out evidence and tool use

Use a fresh output directory and a local server. The evidence split fixes
40 training, 40 development and 200 test examples before evaluation. Each
training trace is rescored against its source before it can enter the
training set. `specialists` fits a pairwise logistic record selector and
a three-way softmax tool router. These small JSON models run in the Python
client. The underlying Qwen4 weights stay frozen.

```sh
dir=$(mktemp -d runs/heldout-XXXXXXXX)
for split in manifest train test; do
  python3 scripts/eval_qwen4_holdout.py --split "$split" --output "$dir/$split.jsonl"
done
python3 scripts/eval_qwen4_holdout.py --split specialists --output "$dir"
python3 scripts/eval_qwen4_holdout.py --split report --output "$dir"
```

The short evidence task starts with five linked records. The selector
keeps the assignment and the two highest-ranked records. Both arms count
exact, grounded first attempts. The separate checked score permits a
calculator to replace the sum only after all six extracted fields match
the source. The tool task requires the function name and its integer
argument to match exactly. It uses 30 training and 60 test requests with
different phrasings and IDs. In the routed arm the client supplies the
predicted function as a named choice.

In the short held-out test, linked records yielded 199/200 correct
answers. The trained selector yielded 200/200 before arithmetic correction.
The unconditional tool router regressed from 60/60 to 50/60 on the separate
tool suite. Keep model choice as the default. The following optional
experiment uses 30 fresh phrasings and lets the model decide whenever the
router's softmax score is below 0.9 or the winning tool lacks a matching
content word. These scores are uncalibrated. In the transfer test the
router forced 17 choices and deferred 13 to Qwen4. Both this policy and
Qwen4 alone answered 30/30 correctly.

```sh
python3 scripts/eval_qwen4_transfer.py --weights "$dir/tools.json" --output "$dir/transfer"
```

For the shared archive, start a fresh two-agent CUDA server as above.

```sh
python3 scripts/eval_qwen4_shared_archive.py --train "$dir/train.jsonl" --output "$dir/archive"
```

This second test uses a distinct seed domain and 200 projects in one
shuffled archive. The first 20 queries measure unassisted reading. All 200
queries then receive a copy of the learned selector's three source records
next to the question, in addition to the full archive. The scorer uses the
original archive and checks that the actual prefill count agrees with
the reuse headers. The reported Wilson intervals are descriptive for these
synthetic cases. The questions share an archive and a task template.

On the 16 GiB RTX 5070 Ti with 30 UVA banks, Q4 KV, 1,024-token
prefill blocks and DFlash off, the first 507,569-token question established
a 506,880-token shared prefix. Unaided reading answered 6 of 20 questions
correctly. With three selected records repeated near the question, the same
20 questions and all 180 additional questions passed. Each answer had the
correct three source IDs, inventory code, operands and sum. The two clients
saw a median of 2.81 seconds and a 95th percentile of 3.94 seconds per
assisted HTTP request, excluding client-side retrieval. The resident prefill
counter advanced by 675,792 tokens for 111,682,512 submitted prompt tokens
across the 220 requests.

### Training and testing a native numeric readout

This experiment freezes the Qwen4 backbone. It trains a rank-four update to
the ten digit rows of the vocabulary head and a separate attention head for
copying numbers. Both run inside the serial greedy decoder on the host. CUDA
computes the Qwen4 hidden states. The default readout is unchanged unless
you load an adapter. Use a dedicated slot because the adapter applies to
all grammar-constrained requests on that slot.

The attention query comes from the final mixed hidden state. Keys describe
the surrounding tokens of each number and relative matches to recent
numbers in the prompt and generated answer. The key features mask the
numeric values. The head scores every numeric span and a learned choice to
leave generation to Qwen4. Its training labels identify the source for each
of six copied fields and leave the sum to the model. There is no runtime
calculator, external record selector, answer retry or prompt augmentation.
This is a specialized extension of the decoder for numeric evidence tasks.

Start with the verified `train.jsonl` from the held-out experiment above.
Preparation checks the original prompt hashes, reconstructs each answer
from its source records, and shuffles the records into a new archive with
160 distractor projects and 15,200 filler lines. Reserve two independent
archives before training. These commands use Bash and an EOS binary built
with the Qwen4 CUDA backend.

```bash
run=$(mktemp -d runs/native-XXXXXXXX)
python3 scripts/prepare_qwen4_trajectories.py --train "$dir/train.jsonl" --output "$run/teacher.json"
for split in dev test; do
  python3 scripts/eval_qwen4_native.py --freeze "native-$split-v1" --manifest "$run/$split.json"
done
export EOS_QWEN4_GRAPH_FORK=1 EOS_QWEN4_STAGE_UVA_DOWN=1
qwen=(eos serve --listen 127.0.0.1:8080 --qwen4-cache "$eos_cache"
  --qwen4-expert-format tq3 --qwen4-expert-storage gpu --qwen4-tq3-norm-bytes 1
  --qwen4-profile resident --qwen4-prefill-block 1024 --qwen4-prefill-expert-tile 40
  --qwen4-expert-uva-banks 30 --qwen4-fp16-state all --qwen4-kv-format q4
  --qwen4-shared-format nvfp4 --max-length 524288 --qwen4-prefix-cache-mib 3584
  --qwen4-continuation-cache --qwen4-shared-prefix --qwen4-max-batch 1)
"${qwen[@]}" --qwen4-trace-in "$run/teacher.json" --qwen4-trace-out "$run/states.jsonl"
python3 scripts/train_qwen4_native.py --train "$dir/train.jsonl" --trace "$run/states.jsonl" \
  --output "$run/fit" --device cuda
```

Trace mode exits without starting HTTP. It saves hidden states immediately
before each target digit under teacher forcing. Training uses PyTorch with
32 trajectories for fitting and eight for checkpoint selection. The trainer
exports `lora.json` for the digit update alone, `adapter.json` for hidden-state
attention and `with_query.json` for an experimental variant with recent
output token features. The attention variants include the digit update
only when it improves validation cross-entropy. See `fit/metrics.json` for
that decision and the zero-hidden-state control.

Start a fresh server for each measurement. Use `"${qwen[@]}"` for the
baseline or append `--qwen4-evidence-adapter "$run/fit/adapter.json"`
or `--qwen4-evidence-adapter "$run/fit/lora.json"` for the other arms.
Keep DFlash and MTP off. Run one evaluation per server in a second shell
with the same `run` path, changing the output directory for each arm.

```bash
python3 scripts/eval_qwen4_native.py --manifest "$run/dev.json" --count 24 --output "$run/dev"
python3 scripts/eval_qwen4_native.py --manifest "$run/test.json" --output "$run/adapter"
python3 scripts/eval_qwen4_native.py --manifest "$run/test.json" \
  --compare "$run/base" "$run/lora" "$run/adapter"
```

Each arm sends the same unabridged archive, question and strict output
schema. The first request populates the prefix cache. After confirming
reuse, two clients ask independent questions. The paired audit checks
prompt hashes, lengths, cache reuse and model IDs, then rescores all seven
fields against the original facts. The 200 cases share a synthetic archive
and one question format. They measure generalization to new records and
questions within that format.

For a separate stress test, freeze `native-rephrase-v1` and
`native-ticket-v1` and evaluate each with `--count 24`. Both use the next
24 projects in the development archive. The first shortens the question.
The second also appends an unrelated four-digit ticket number. These
probes can reuse the development server after the initial 24 queries.

To train against irrelevant numbers in the question, add `--max-shift 3`
to the training command and choose a fresh output directory. This changes
only pointer supervision. It simulates zero to three intervening numbers by
shifting the recency features for prompt matches. The previously generated
numbers keep their original positions. The same hidden state and label
are reused for each shift, so these are augmented examples, not additional
independent trajectories. The checkpoint minimizes the highest validation
loss across shifts. Evaluate the new `adapter.json` on a fresh server with
the independent `native-robust-v1` manifest. It contains 50 questions per
shift. The unrelated ticket IDs are drawn without excluding real project
numbers.

#### RTX 5070 Ti results on the frozen native test

The following measurements used the same 507,579-token prompts, Q4 KV,
30 pinned UVA banks, DFlash off and the configuration above. Each row used
a fresh server, one cold request and 199 warm requests sharing 506,880
tokens. Times cover the whole HTTP response. They include client wait time
and are single-run observations.

| Decoder | All seven fields correct | Correct sum | Warm median | Warm p95 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 62/200 | 94/200 | 2.70 s | 2.94 s |
| Digit LoRA | 66/200 | 95/200 | 2.57 s | 2.72 s |
| Digit LoRA and hidden-state copy head | 200/200 | 200/200 | 3.60 s | 3.98 s |

The copy head used 191 features and 391,168 learned coefficients. The
rank-four update added 8,232 parameters. The main test contains no exact
training evidence records. Four project names also appear in the training
archive. On the remaining 196 cases the three decoders scored 60, 64 and
196 respectively. The initial copy head scored 24/24 on the shorter
questions and 0/24 after the ticket number was appended. Those probes
motivated training with shifted recency features.

With `--max-shift 3`, the revised head scored 24/24 on both development
probes. It scored **198/200** on the fresh `native-robust-v1` archive
(507,574 to 507,597 tokens). Scores for zero, one, two and three tickets
were 50/50, 50/50, 48/50 and 50/50. In both misses the model followed
a ticket number that also identified another real project in the archive.
It answered four of six such collisions correctly. Both training runs
produced identical digit LoRA weights. The two heads were tested on
different held-out archives, so only the development probes are paired
between the heads.

### Three-hop string evidence

`--qwen4-semantic-adapter` loads a separate experimental copy head. Each
question follows a project to a qualified code symbol, that symbol to a
maintainer, and the maintainer to a release date. Each link has a competing
obsolete or rejected record. Exact scoring requires the three references
and all three values. The schema contains six unrestricted strings. It
supplies no answer choices.

The decoder uses the last paragraph of the user message as the question.
Each earlier line can contribute references, dotted or scoped code symbols,
title-case phrases and numeric dates. The head projects the current Qwen4
hidden state onto span type, surrounding words and equality with mentions
in the question and previously generated values. It masks the literal span
values in the learned keys. A token trie combines the mass of matching
prefixes during generation. The decoder tokenizes required JSON keys and
opening quotes as in training. This prevents a single token from consuming
both the quote and part of a value before the head can score it. A confident
copy ends at a legal, unambiguous delimiter. The language model continues
when the head abstains. Weights are tied to the base model revision.

Use a dedicated serial resident server, greedy decoding, the flat string
schema and a blank line before the question. Keep MTP and DFlash off.
The numeric and semantic adapters are mutually exclusive. This prototype
targets one-line records with copyable text. The benchmark tests transfer
to different layouts with the same roles and status vocabulary. It does
not evaluate code execution, arbitrary prose comprehension or free-form
reasoning.

To reproduce the Colab L4 experiment, set `eos_cache` and define the Bash
`qwen` array as above, changing `--qwen4-shared-format` to `bf16`. Keep the
1,024-token blocks and both exported environment variables. The data builder
writes separate training, development, test and replication archives. The
teacher forces verified answers, with 40 training chains for fitting and
eight for checkpoint selection. Removing link features creates an extra
abstention example for every training state. The trainer updates a single
projection matrix while keeping the Qwen4 checkpoint frozen.

```bash
run=$(mktemp -d runs/semantic-XXXXXXXX)
python3 scripts/qwen4_semantic_data.py --output "$run/data"
"${qwen[@]}" --qwen4-trace-in "$run/data/teacher.json" --qwen4-trace-out "$run/states.jsonl"
python3 scripts/train_qwen4_semantic.py --manifest "$run/data/train.json" \
  --trace "$run/states.jsonl" --output "$run/fit" --device cuda
"${qwen[@]}" --qwen4-semantic-adapter "$run/fit/adapter.json"
```

Run this client in another shell with the same `run` path. Start a fresh
server for each arm. For the baseline omit the adapter and set the output
to `"$run/base"`. For development use `dev.json` and a separate directory.

```bash
python3 scripts/eval_qwen4_semantic.py --manifest "$run/data/test.json" --output "$run/adapted"
```

Each request includes the complete archive and the question. The client
warms the shared prefix, verifies reuse, then runs two concurrent clients
against one decoder. A response passes only if all six strings match and
generation stops normally. An incomplete constrained response (HTTP 422)
counts as one failed attempt. Other server failures abort the evaluation.

On the first 200 held-out questions, base Qwen4 got 0 complete answers
right. Two responses were incomplete and counted as misses. The original
head got 169 right (84.5%). We investigated abstention after seeing those
results. The calibration below uses only the 24 development chains. It
adds the same vector to every span type, shifting the copy scores relative
to abstention while preserving the ranking among spans.

Stop the server before collecting the development states.

```bash
"${qwen[@]}" --qwen4-trace-in "$run/data/dev_teacher.json" \
  --qwen4-trace-out "$run/dev-states.jsonl"
python3 scripts/calibrate_qwen4_semantic.py --manifest "$run/data/dev.json" \
  --trace "$run/dev-states.jsonl" --adapter "$run/fit/adapter.json" --output "$run/calibrated"
"${qwen[@]}" --qwen4-semantic-adapter "$run/calibrated/adapter.json"
```

Evaluate on the separate replication archive. Then restart the server with
`"$run/fit/adapter.json"` and repeat the same command with the output path
changed to `"$run/original_eval"`. The two runs share the same questions
and decoding settings. Each starts with an empty prefix cache.

```bash
python3 scripts/eval_qwen4_semantic.py --manifest "$run/data/replication.json" \
  --output "$run/calibrated_eval"
```

The replication used new facts and references with the same three layouts
and question template. The original and calibrated heads saw identical
506,259–506,261-token prompts. Each run reused 505,856 prefix tokens after
the first request. We restarted the original arm on another L4 after a
disconnect. All 183 responses saved before the disconnect matched the
rerun exactly. Only the complete runs count below.

| Replication layout | Original head | Calibrated head |
| --- | ---: | ---: |
| Table | 63/67 | 67/67 |
| JSON | 63/67 | 67/67 |
| Reverse-order prose | 64/66 | 66/66 |
| All | 190/200 (95%) | 200/200 (100%) |

Calibration corrected ten answers and lost none. All ten errors started
at the binding reference. The original head also scored higher on this
archive than on the first one, so the paired gain is five percentage
points. Each set of 200 questions shares one synthetic archive.

The L4 fit used 288 teacher states and a 65,536-parameter head. Validation
gave both heads 48/48 correct source choices and 48/48 correct abstentions.
Replacing each hidden state with the training mean for its field still
gave 48/48 source choices. Removing the question and output links gave 0/48.
These tests measure EOS-assisted copying along explicit links in a fixed
field order. They give no estimate of unaided reasoning accuracy on general
500k-token documents.

## Test-Time Compute (TTC) & Multi-LoRA Aliases

Model aliases in `/v1/chat/completions` automatically select reasoning and search budgets:

- `qwen4-35b-a3b`: default profile (configurable via `--qwen4-default-ttc`)
- `qwen4-35b-a3b-off`: direct non-thinking response
- `qwen4-35b-a3b-auto`: adaptive entropy-triggered TTC — stays single-stream (`0` clones) on easy prompts and forks parallel D2D branches only when token entropy exceeds `--qwen4-adaptive-entropy` (default `1.15` nats)
- `qwen4-35b-a3b-think` / `qwen4-35b-a3b-max`: extended reasoning and parallel tree search (`B=8`)
- `qwen4-35b-a3b@<adapter>`: per-request 5.31 MiB BF16 multi-LoRA specialist hot-swapping

## Evaluate and collect training data from a running server

`eos serve` decodes up to `--qwen4-max-batch` requests together, so a client that sends one request at a time leaves most of that throughput unused. The commands below send requests concurrently. They work with any OpenAI-compatible endpoint, so you can score or sample Max while it keeps serving, without loading it a second time.

Start the server with room for a batch, for example `--qwen4-max-batch 8`.

### Score frontier tasks

```bash
eos eval-frontier run --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b \
  --tasks tasks.jsonl --max-tokens 512 --timeout 900 --concurrency 8 --out max.json
```

The report keeps task order, so `--concurrency 8` scores the same tasks as `--concurrency 1`. It adds `wall_clock_seconds` and `wall_clock_tokens_per_sec`. The older `tokens_per_sec` divides by the sum of per-request times, which overlap when requests run concurrently. Raise `--timeout` with concurrency, because it also covers the wait for a batch slot.

### Score execution-checked coding tasks

```bash
eos eval-code --endpoint http://127.0.0.1:8080 --endpoint-model qwen4-35b-a3b \
  --tokenizer "$eos_cache/<revision>/tokenizer.json" --lang go,python --max-tasks 12 --json
```

`--tokenizer` sets prompt budgets the way the in-process path does; for Max, use the `tokenizer.json` in the prepared cache. Endpoint mode sends one greedy request per task, one task at a time, and reports no reference NLL, because a server does not return teacher-forced logits.

### Collect a ReST-EM corpus

`eos moe rlvr --endpoint` samples from a server instead of loading a checkpoint. It requests `--samples` completions per task, the first at temperature 0 while `--greedy-anchor` is on, runs each one against the task's tests, and writes the passing samples as a weighted replay corpus:

```bash
eos moe rlvr --endpoint http://127.0.0.1:8080 --model qwen4-35b-a3b \
  --tasks rlvr_tasks.jsonl --samples 4 --temperature 0.8 --max-tokens 384 \
  --concurrency 8 --out-corpus max-restem.jsonl --json
```

Task lines use the existing RLVR format: `id`, `prompt`, `language`, `test_code` (or `stdin` and `expected_stdout`) and optional `stop_strings`. The default `--api completions` sends the prompt unchanged; `--api chat` sends it as one user message. Endpoint collection supports `--mode rest-em` only, because `grpo` needs token log-probabilities from an in-process checkpoint.

Eos cannot train a Max adapter itself yet. Train a PEFT LoRA on the corpus outside Eos, pack it with `eos pack-recurrent-moe-needle --adapter <peft-dir> --out <name>.eosn`, index the directory with `eos needle-index`, start `eos serve` with `--needle-index`, and select the adapter per request with `"needles": ["<name>"]`. Requests that select adapters run through the test-time compute path, which runs them outside the continuous batch.

### Request checks

- `n` must be absent, `null` or `1`. The handler returns one choice per request, so it answers `n > 1` with HTTP 400 instead of ignoring it. For several candidates, send independent requests or use the TTC `samples` and `best_of` options.
- Each tool definition needs a non-empty function name, names must be unique, and `parameters` must be a JSON object when present. Both the OpenAI shape (`{"type":"function","function":{...}}`) and the flat shape (`{"name":...,"parameters":{...}}`) are accepted.
- With TTC, `usage.total_tokens` is `prompt_tokens` plus the returned `completion_tokens`; `usage.total_completion_tokens` counts every token the search generated.

## Verified Live Benchmarks (Real Weights, TQ3-log8, `q4` KV)

Measured end-to-end over live `/v1/chat/completions` SSE streams with real Qwen4-35B-A3B weights (`--qwen4-expert-format tq3 --qwen4-tq3-norm-bytes 1 --qwen4-profile resident --qwen4-kv-format q4 --max-length 1048576`):

### Apple M4 Pro (48 GiB Unified Memory · Metal 4)

| Workload | Prompt Tokens | Mode | Prefill / TTFT | Live Decode | RSS | Accuracy |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Math reasoning (GSM8K-style) | Live SSE | **Native DFlash2 (`blk=8`, BF16)** | Native Metal 4 | **129.5 tok/s** | +0.74 GiB | **AL=5.91** (exact greedy) |
| Structured counting | Live SSE | **Native DFlash2 (`blk=8`, BF16)** | Native Metal 4 | **155.1 tok/s** | +0.74 GiB | **AL=7.06** (exact greedy) |
| WebGL2 GLSL shader / Code | Live SSE | **Native DFlash2 (`blk=6`, BF16)** | Native Metal 4 | **69.9 – 74.4 tok/s** | +0.74 GiB | **AL=2.77–2.97** (exact greedy) |
| Baseline reasoning | 38 | Standard `q4` KV | 0.93s | **67.3 tok/s** | 5.39 GiB | Ref |
| Code reasoning | 30 | Standard `q4` KV | 0.14s | **66.9 tok/s** | 5.39 GiB | — |
| 4K NIAH | 4,711 | Standard `q4` KV | 11.40s (**413.3 tok/s**) | **64.5 tok/s** | 5.04 GiB | 100% PASS |
| 16K NIAH | 18,752 | Standard `q4` KV | 45.87s (**408.8 tok/s**) | **64.3 tok/s** | 5.06 GiB | 100% PASS |
| 32K NIAH | 37,472 | Standard `q4` KV | 92.25s (**406.2 tok/s**) | **64.1 tok/s** | 5.26 GiB | 100% PASS |
| 32K → 36K multi-turn | 42,296 | Prefix cache hit (`4 GiB`) | **12.26s** (**3,448.6 tok/s eff**) | **64.3 tok/s** | 5.26 GiB | 100% PASS (both keys) |
| 64K NIAH | 74,913 | Standard `q4` KV | 184.27s (**406.5 tok/s**) | **63.7 tok/s** | 5.30 GiB | 100% PASS |
| Baseline reasoning | 38 | **Stock Qwen4 `MTP-1`** | 0.41s | **72.8 tok/s** | 5.77 GiB | 75.1% accept |
| Code reasoning | 30 | **Stock Qwen4 `MTP-1`** | 0.15s | **73.9 tok/s** | 5.77 GiB | 75.1% accept |
| 32K NIAH reasoning | 37,472 | **Stock Qwen4 `MTP-1`** | 93.29s (401.7 tok/s) | **77.0 tok/s** | 6.26 GiB | 100% PASS |
| 32K verbatim extraction | 37,477 | **Prompt Lookup (`--qwen4-prompt-lookup`)** | 91.53s (409.5 tok/s) | **79.1 tok/s** | 4.97 GiB | 100% PASS |

Metal 4 kernel microbenchmarks on Apple M4 Pro (`TestQwen4MetalBatchProfile`, `vocab=248,320`, `TQ3-log8`, FP16 DeltaNet):
- `B=1` Real-1PLE: **76.7–79.0 tok/s** (`12.66–13.04 ms/tok`)
- `B=4` Real-1PLE: **137.2 tok/s** (`29.15 ms`)
- `B=8` Real-1PLE: **207.5 tok/s** (`38.55 ms`; **279.8 tok/s** TTC shared-prefix `28.60 ms`)
- `B=16` Real-1PLE: **251.9 tok/s** (`63.51 ms`; **335.5 tok/s** TTC shared-prefix)

### NVIDIA RTX 5070 Ti (16 GiB VRAM · CUDA `sm_120` / `sm_120a`)

- All CUDA kernel entry points across `delta_net_prefill_sm80.ptx`, `resident_prefill_sm80.ptx`, `qwen4_dflash_sm80.ptx`, `routed_q4.ptx` (`sm_120`), and `qwen4_nvfp4_sm120.ptx` (`sm_120a`) audit cleanly with `ptxas -v` at **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
- **Blackwell `sm_120a` & Resident Target Kernel Upgrades**:
  - Native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` NVFP4 (`TestQwen4CUDANVFP4MMAExactParity`: `maxAbs=0.000e+00` up to `32x128`, `maxRel=1.381e-04` at `2048x2048`), multi-mode shared expert (`bf16` / `q4` / `nvfp4`, `TestQwen4CUDASharedExpertModesParity` `maxDiff <= 8.619e-05`), coalesced `uint4` 4-group warp-staged TQ3 short-batch streaming (`matvec_batch_vec4` at `62` regs / `0` spills vs `70` on `matvec_batch`, `tq3_row_dot2` `B=1` at `47` regs / `0` spills vs `56`, `tq3_40` **`6.75 ms`** at `n=8`), and fused TQ3 Gate+Up+SwiGLU+Rotate (`TestQwen4CUDATQ3FusedGateUpBench`: **`82.0–85.9 us`** fused vs `91.5 us` split, `maxDiff=0.000e+00`).
  - Zero-copy shadow-bank DeltaNet speculative verify (`TestQwen4CUDAShadowPingPongVerifyN8`: `n=6` full accept + `n=8` partial rollback, 100% bit-exact), `64 MiB` hot PLE/embedding GPU cache default when `ResidentPrefill` is enabled, and `B=2..16` batch parity (`TestQwen4CUDABatchParity`, `maxDiff=0`).
- **Metal 4 Fused TQ3 Gate+Up+SwiGLU & Constant-Cache LUT**:
  - Updated `runtime/backends/metal/qwen4_resident_moe.metal` and `runtime/backends/metal/qwen4_resident_darwin.go` to place the 64-entry TQ3 `half2` pair LUT + log8 centroids in `constant` memory and execute `eos_qwen4_tq3_gate_up_{matvec,single,pair,multi}` followed by `eos_qwen4_tq3_rotate`, sharing X across gate/up weights and halving intermediate activation DRAM traffic (cross-compile verified on Linux; live macOS runtime testing requires Apple Silicon).
- **Native CUDA + Metal 4 DFlash2** (`--qwen4-dflash-format bf16|q4mlp|q4|nvfp4|nvfp4mlp`, `--qwen4-dflash-adaptive auto|true|false`, `--qwen4-dflash-tree off|auto|1fork`, `--qwen4-dflash-vocab-limit`, `--qwen4-dflash-prompt-lookup`):
  - **2-slice `sm_80+` BF16**, **INT8 TC8 Q4**, and **Blackwell `sm_120a` NVFP4** tensor-core GEMMs, fused `conv_res_rmsnorm`, on-GPU RoPE + block fill, 4-warp Split-K ring attention with `ringCap = SlidingWindow + 8` guard slots, **Overlapped Layer-35 Tap-Commit** (`commitStream` fork/join; `TestQwen4CUDADFlash2OverlapCommitParity` full-accept 100% bit-exact), **Pinned-UVA On-GPU Top-16 Candidate Selector**, **0 ms Prompt-Lookup Bypass** (`>= 4` matching tokens), **1-Fork / 2-Branch Speculative Tree Verify** (`TestQwen4CUDATreeVerify1ForkParity`), and **Continuous Batching × DFlash2** (`--qwen4-batch-dflash`).
  - Measured on `chi-1` RTX 5070 Ti (idle GPU: `13,103 MiB` free of `16,303 MiB`, `3%` util; real RadixArk 395M DFlash2 checkpoint, `TestQwen4CUDARealDFlash2VsCPU` + `TestQwen4CUDARealDFlash2Modes`):
    - `bf16` + Graph (`248,320` vocab + TopK16-TC8 + GPU SelectorProj): `relDiff=2.0568e-05`, **`4.07 ms/round`** (`block=6`) / **`3.22 ms/round`** (`block=8`)
    - `q4mlp` + Graph (`block=6`/`block=8`): `relDiff=5.0392e-03`, `cos=0.999987`, **`1.72 ms/round`** / **`1.71 ms/round`**; UVA GPUSelector (`block=8`): `full248K=1.21 ms/round`, **`short65K=0.93 ms/round`**
    - `q4` + Graph (`block=6`/`block=8`): `relDiff=3.8524e-03`, `cos=0.999993`, **`1.14 ms/round`** / **`1.61 ms/round`**; UVA GPUSelector (`block=8`): `full248K=1.20 ms/round`, **`short65K=0.91 ms/round`**
    - `nvfp4mlp` + Graph (`block=6`/`block=8`): `relDiff=4.3883e-03`, `cos=0.999991`, **`2.26 ms/round`** / **`2.26 ms/round`**; UVA GPUSelector (`block=8`): `full248K=2.83 ms/round`, `short65K=2.01 ms/round`
    - `nvfp4` + Graph (`block=6`/`block=8`): `relDiff=4.0381e-02`, `cos=0.999184`, **`2.14 ms/round`** / **`2.13 ms/round`**; UVA GPUSelector (`block=8`): `full248K=2.21 ms/round`, `short65K=1.43 ms/round`
- **Metal 4 shader table**: all Metal 4 kernels in `runtime/backends/metal/qwen4_resident_moe.metal` are referenced and parameter-mirrored in `runtime/backends/metal/*.go` (cross-compiled with `GOOS=darwin GOARCH=arm64`; live macOS runtime verification requires Apple Silicon).
- **40-Layer Qwen4-35B-A3B Production-Shape Target Decode & Verify Profile** (`TestQwen4SpeculativeVerifyProfile`, synthetic TQ3-log8 + Q4 weights, `vocab=248,320` fused `vocab_greedy_tc8` for `n >= 2`, `past=512`, CUDA-graphed median of 15 replays on `chi-1` RTX 5070 Ti):

| Batch `n` | `bf16` 40L | `bf16_tc8` 40L | `q4` 40L | `nvfp4` 40L | `tq3_40` | `vocab` | `shared40` (`bf16`/`q4`/`nvfp4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (decode) | **`3.32 ms`** | `3.32 ms` | `3.67 ms` | `3.56 ms` | `1.02 ms` | `0.36 ms` | `0.19` / `0.54` / `0.43 ms` |
| `2` (`MTP-1` verify) | **`4.87 ms`** | `5.05 ms` | `4.94 ms` | `5.02 ms` | **`1.89 ms`** | `0.49 ms` | `0.30` / `0.37` / `0.45 ms` |
| `4` (`blk=4` verify) | `6.92 ms` | `7.03 ms` | **`6.91 ms`** | `6.99 ms` | `3.44 ms` | `0.50 ms` | `0.39` / `0.37` / `0.45 ms` |
| `6` (`blk=6` verify) | `9.42 ms` | `9.43 ms` | **`9.29 ms`** | `9.37 ms` | **`5.54 ms`** | `0.55 ms` | `0.50` / `0.38` / `0.46 ms` |
| `8` (`blk=8` verify) | `10.86 ms` | `10.85 ms` | **`10.69 ms`** | `10.77 ms` | **`6.75 ms`** | `0.52 ms` | `0.56` / `0.38` / `0.46 ms` |

- `TestQwen4ProductionProfile` prefill (`tokens=512`, `groups=354`, synthetic TQ3-log8): `131.90 ms` (`3,881.7 tok/s`).

### NVIDIA RTX PRO 6000 Blackwell (96 GiB VRAM · Native Linux CUDA `sm_120`/`sm_120a`)

Measured live via `/v1/chat/completions` on `g4-standard-48` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB`, `--qwen4-dflash-vocab-limit 65536 --qwen4-dflash-block 8 --max-length 16384`):

| Workload | `bf16` Shared + `bf16` DFlash2 | `nvfp4` Shared + `nvfp4` DFlash2 |
| --- | ---: | ---: |
| Math proof (`180 tok`) | `338.04 tok/s` (`158.7 ms` TTFT) | **`395.18 tok/s`** (`157.9 ms` TTFT) |
| GLSL shader (`260 tok`) | `233.13 tok/s` (`157.9 ms` TTFT) | **`270.96 tok/s`** (`157.6 ms` TTFT) |
| Primes counting (`120 tok`) | **`467.23 tok/s`** (`150.8 ms` TTFT) | `443.48 tok/s` (`151.4 ms` TTFT) |
| Verbatim JSON (`200`/`167 tok`) | `409.21 tok/s` (`286.8 ms` TTFT) | **`511.47 tok/s`** (`277.9 ms` TTFT) |
| **GPU VRAM used** (`nvidia-smi`) | `14,943 MiB` | **`14,353 MiB`** (`590 MiB` lighter) |

- Kernel microbenchmarks on RTX PRO 6000: fused TQ3 Gate+Up+SwiGLU+Rotate (`TestQwen4CUDATQ3FusedGateUpBench`) **`45.2 us`** (`maxDiff=0`), real DFlash2 `short65K` round latency **`0.65 ms`** (`q4`) / **`0.67 ms`** (`nvfp4`) / **`0.68 ms`** (`q4mlp`) / **`0.71 ms`** (`nvfp4mlp`), `bf16` `248K` **`1.31–1.35 ms/round`**.

### Windows 11 WSL2 RTX 5070 Ti (16 GiB WDDM · Bank-Granular Pinned-UVA Sweep)

On 16 GiB Windows GPUs where desktop WDDM reserves ~1.3–2.0 GiB of VRAM, leaving all 80 TQ3 banks (`11.48 GiB`) plus dense/KV/DFlash2 in VRAM causes silent WDDM thrashing (`29.57 tok/s`). Spilling only trailing **`down` banks** (`98 MiB` each) into pinned-host UVA keeps all 40 wide `gate_up` banks in GDDR7 and unlocks **3.55× higher throughput** on Windows (`shared=nvfp4`, `--qwen4-dflash-vocab-limit 65536 --qwen4-dflash-block 8`):

| Config (`uva` / `dflash`) | Non-Warmup Avg | `math` | `glsl` | `counting` | `verbatim` | VRAM Used / Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uva-layers=0` / `q4` + `vocab=65536` (WDDM thrashing) | `29.57 tok/s` | `44.74` | `18.17` | `45.29` | `50.77` | `15,260` / `736 MiB` |
| `uva-layers=3` (6 banks: 3G+3D) / `q4` + `vocab=65536` | `66.35 tok/s` | `75.49` | `45.79` | `90.28` | `117.58` | `15,015` / `981 MiB` |
| `uva-layers=-1` (**`auto` -> 8 `down` banks**) / `q4` + `vocab=65536` | `131.12 tok/s` | `105.54` | `83.14` | `224.08` | `111.71` | `15,298` / `698 MiB` |
| **`uva-layers=-1` (`auto`) / `q4` + `vocab=0`** (**recommended safe default**, `16K` ctx) | **`160.60–179.94 tok/s`** | `181.83` | `117.40` | `212.00` | `208.54` | `14,684` / `1,312 MiB` |
| `uva-layers=0` (**`80/80` pure GDDR7**, `0` UVA, `fp16-state=all`, `4K` ctx) / `q4` (`shared=q4`) + `vocab=0` | `212.60 tok/s` | `207.40` | `125.43` | `267.17` | `250.40` | `15,370` / `626 MiB` |
| **`uva-layers=0` (`80/80` pure GDDR7, `0` UVA, `fp16-state=all`, `4K` ctx) / `nvfp4q4` + `adaptive` + `vocab=0`** | **`224.31 tok/s`** | `229.58` | `156.45` | `263.69` | `247.54` | `15,484` / `512 MiB` |
| `uva-banks=1` (**`79/80` GDDR7**, `98 MiB` UVA, `fp16-state=all`, `4K` ctx) / `q4` + `block=8` + `vocab=0` | **`223.91–224.67 tok/s`** | `225.72` | `149.17` | `266.41` | `257.38` | `15,388` / `608 MiB` |
| **`uva-banks=1` (`98 MiB` UVA, `fp16-state=all`, `4K` ctx) / `nvfp4q4` + `adaptive` + `vocab=0`** (**peak**) | **`218.89–229.32 tok/s`** | **`242.08`** | **`163.85`** | **`271.77`** | **`268.02`** | `15,461` / `535 MiB` |

*(With vectorized TQ3 `matvec_batch_vec4` + `gate_up_swiglu_vec4` + `routed_q4` `B=1` kernels on the 16 GiB RTX 5070 Ti (`nvfp4q4` + `adaptive=true` + `vocab=0`, `accept=3.15`): safe `auto` (`8` UVA `down` banks, `16K` ctx, `996–1,180 MiB` free) dropped verify latency from `16.06 ms` -> **`13.46 ms`** (`214.34 tok/s` wall-clock avg / `325.31 tok/s` post-first-token, `counting` **`294.71 tok/s`** wall); `uva-banks=1` (`79/80` GDDR7, `98 MiB` UVA, `524 MiB` free) hit **`11.14 ms` verify**, **`247.70 tok/s` wall-clock avg** / **`392.45 tok/s` post-first-token** (`math=193.17/385.64`, `glsl=188.36/198.62` at 512-tok cap, `counting=342.31/539.61`, `verbatim=266.95/445.92`; `math`/`counting`/`verbatim` verified exact, while `512`-tok GLSL stopped within reasoning). Prior `6e4308a` table rows reflect post-first-token SSE measurements when desktop idle VRAM started >= 14.3 GiB.)*

### 16 GiB Long-Context NIAH (16K – 126K Tokens · Windows 11 WSL2 RTX 5070 Ti)

Using `--qwen4-expert-uva-layers -1 --qwen4-fp16-state all --qwen4-kv-format q4|q8 --qwen4-shared-format nvfp4 --qwen4-dflash-dir "$eos_dflash2" --qwen4-dflash-format nvfp4q4 --qwen4-dflash-adaptive true --qwen4-dflash-vocab-limit 0 --max-length 131072` (`10.72 GiB` expert VRAM + `0.77 GiB` pinned UVA, `gpu_sparse_indexer=true`):

| Context (`kv_format`) | Prompt Tokens | TTFT | Prefill Speed | Post-First-Token Decode (DFlash2) | Retrieval | VRAM Used / Free |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `16K` (`q4`, `6.25 KiB/tok`) | `18,752` | `32.97s` | **`568.8 tok/s`** | **`154.04 tok/s`** | `100% PASS` | `14,902` / `1,094 MiB` |
| `32K` (`q4`, `6.25 KiB/tok`) | `37,472` | `66.65s` | **`562.2 tok/s`** | **`172.25 tok/s`** | `100% PASS` | `14,714` / `1,282 MiB` |
| `64K` (`q4`, `6.25 KiB/tok`) | `74,913` | `133.25s` | **`562.2 tok/s`** | **`171.05 tok/s`** | `100% PASS` | `14,713` / `1,283 MiB` |
| **`126K` (`q4`, `6.25 KiB/tok`)** | **`126,033`** | `226.10s` | **`557.4 tok/s`** | **`169.81 tok/s`** | **`100% PASS`** | `14,714` / **`1,282 MiB`** |
| `32K` (`q8`, `10.94 KiB/tok`) | `37,472` | `65.57s` | **`571.5 tok/s`** | **`152.91 tok/s`** | `100% PASS` | `14,714` / `1,282 MiB` |
| `64K` (`q8`, `10.94 KiB/tok`) | `74,913` | `132.57s` | **`565.1 tok/s`** | **`156.47 tok/s`** | `100% PASS` | `14,679` / **`1,317 MiB`** |

Tuning notes from the full RTX 5070 Ti sweep (`EOS_QWEN4_GRAPH_FORK=1`, `--qwen4-dflash-tree 1fork`, `--qwen4-shared-format q4`, and `EOS_DFLASH_MIN_CUM_PROB` `0.04`/`0.12` were also tested and did not beat default `nvfp4` shared / `0.08`):
- **Cold startup**: parallel `compactTQ3Bank` compaction + bounded 1-deep pinned/VRAM bank prefetch cut cold startup on RTX 5070 Ti from `40–41s` to **`~32–35s`**.
- **Skip `--qwen4-dflash-vocab-limit 65536` (`0` is both lighter and faster)**: `--qwen4-dflash-vocab-limit 0` drops the extra `75.5 MiB` shortlist table (`total_device_buffer_bytes` `290.9 -> 215.1 MiB`), keeps `1.16–1.30 ms` fused TC8 `TopK16` drafting over the full 248K vocabulary, and avoids pushing `ResidentDraft` near Windows WDDM eviction thresholds.
- **Desktop WDDM safety vs. peak throughput**: because Windows desktop apps fluctuate idle VRAM by `~500–600 MiB` (`13.4–14.5 GiB` free), `--qwen4-expert-uva-layers -1 --qwen4-fp16-state delta --qwen4-dflash-vocab-limit 0 --max-length 16384` is the safest everyday default (`160.6–179.9 tok/s`, `1.16–1.31 GiB` free VRAM). When desktop idle free VRAM is `>= 14.3 GiB`, switching to `--qwen4-expert-uva-banks 1 --qwen4-fp16-state all --max-length 4096` keeps `79/80` expert banks (`98 MiB` UVA) in GDDR7 for **`220–229 tok/s`**.
- **DeltaNet ping-pong & draft scratch fix**: `residentDraftState` now enables zero-copy `pingPongEnabled` even when 40-layer DeltaNet shadow states spill out of prefill scratch tails into `v.allocation` (tested bit-exact in `TestQwen4CUDAPingPongOverflowAllocationParity`) and skips allocating the `7.95 MiB` unused `v.logits` buffer under fused `vocabGreedyTC8`.

Recommended safe everyday 16 GiB Windows WSL2 launch flags (`--qwen4-expert-uva-layers -1` -> `160.6–179.9 tok/s`, `1.16–1.31 GiB` free VRAM, `~32–35s` startup):

```bash
eos serve \
  --listen 127.0.0.1:8080 \
  --qwen4-cache "$eos_cache" \
  --qwen4-expert-format tq3 \
  --qwen4-expert-storage gpu \
  --qwen4-tq3-norm-bytes 1 \
  --qwen4-profile resident \
  --qwen4-kv-format q4 \
  --qwen4-fp16-state delta \
  --qwen4-prefix-cache-mib 2048 \
  --qwen4-embedding-cache-mib 512 \
  --qwen4-shared-format nvfp4 \
  --qwen4-dflash-dir "$eos_dflash2" \
  --qwen4-dflash-format q4 \
  --qwen4-dflash-vocab-limit 0 \
  --qwen4-dflash-prompt-lookup \
  --qwen4-dflash-block 8 \
  --max-length 16384
```

*(For peak **`220–229 tok/s`** when desktop idle free VRAM is `>= 14.3 GiB`, swap `--qwen4-expert-uva-banks 1 --qwen4-fp16-state all --qwen4-dflash-format nvfp4q4 --qwen4-dflash-adaptive true --max-length 4096`.)*

## Reproducible Long-Context & MTP Benchmark (Ferrous Wheel)

```bash
ferrous-wheel run scripts/bench_qwen4_long_context.fw -- \
  --url http://127.0.0.1:8080 \
  --contexts 4k,16k,32k,64k \
  --multi-turn \
  --max-tokens 200
```
