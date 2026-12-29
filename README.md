# Eos

**Eos** is an inference-first GPU language (`.eos` → `.mll`) and single-binary native Go runtime across **NVIDIA CUDA (`sm_80`–`sm_120`)**, **Apple Silicon Metal 4**, **Vulkan 1.1**, **DirectML**, and **WebGPU (WGSL/WASM)** — with zero Python, PyTorch, or external C++ inference engine dependencies at runtime.

[Aether Mini and Max](docs/tiny-machine-moe-classes.md) use the looped and recurrent mixture-of-experts runtimes, respectively. To estimate model memory before loading weights, see [consumer hardware bundles](docs/consumer-hardware-bundling.md).

The `eos` binary supports four main inference workloads.

1. **1M-Context TurboQuant MoE LLM Serving (`eos serve`)** — native 40-layer **Qwen4-35B-A3B** (`30` Gated DeltaNet + `10` block-sparse Indexed Attention layers, `256` experts/layer, `top_k=8`, `160M`-row offline `q4row` Per-Layer Embeddings, `248,320` vocab) running fully offline from 3-bit TurboQuant (`tq3g128-v1`) banks, `q4` KV (`6.25 KiB/token` → 1M context in ~6.1 GiB), multi-turn prefix caching, native **DFlash2 Block-Diffusion**, **Stock Qwen4 MTP**, & **Prompt Lookup** speculative decoding, adaptive Test-Time Compute (`-off` / `-auto` / `-think` / `-max`), and 5.31 MiB BF16 multi-LoRA adapters.
2. **Portable Causal LM Serving (`eos generate-lm`, `eos serve`)** — backend-portable `.mll` Q4/Q8 decoder execution across CUDA, Metal, and Vulkan.
3. **Native Low-Latency Speech Synthesis (`eos speech`)** — OpenAI-compatible streaming **NeuTTS Air** + **NeuCodec** CUDA/CPU TTS with voice packs and optional LoRA adapters.
4. **TurboQuant Embeddings, Reranking & CorkScrewDB Integration (`eos compile`, `eos train-embed`, `eos bundle`)** — consumer-GPU trainable embeddings, sparse lexical encoders, rerankers, sealed `.mll` artifacts, and consumer bundle directories with a SHA-256-attested `eos-bundle.json` manifest.

Pre-packed Qwen4-35B-A3B TQ3 expert weights and prebuilt binaries are published on Hugging Face at [`M31-Labs/Qwen4-35B-A3B-Eos-TQ3`](https://huggingface.co/M31-Labs/Qwen4-35B-A3B-Eos-TQ3).

For a 500k-token evidence audit, see [Qwen4 adapter training and serving](docs/qwen4-intent.md). For cloth and tetrahedral simulation, see [running NeDO on CUDA](docs/nedo-cuda.md).

---

## Verified Live Performance (Qwen4-35B-A3B · Real Weights)

All numbers below are live end-to-end `/v1/chat/completions` SSE measurements on real Qwen4-35B-A3B weights (`tq3g128-v1` log8 routed experts, `q4row` offline PLE, `--qwen4-kv-format q4`, `--max-length 1048576`):

| Hardware / Backend | Workload | Context | Prefill / TTFT | Live Decode | RSS / Footprint | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Apple M4 Pro (48 GiB · Metal 4)** | **Native DFlash2 (`blk=8`, BF16)** (Math / Structured) | Live SSE | Native Metal 4 | **129.5 – 155.1 tok/s** | +0.74 GiB weights | **AL=5.91–7.06** (exact greedy) |
| **Apple M4 Pro (48 GiB · Metal 4)** | **Native DFlash2 (`blk=6`, BF16)** (GLSL / Code) | Live SSE | Native Metal 4 | **69.9 – 74.4 tok/s** | +0.74 GiB weights | **AL=2.77–2.97** (exact greedy) |
| **Apple M4 Pro (48 GiB · Metal 4)** | Standard `q4` KV (4K → 64K NIAH) | 4.7K – 74.9K | **406–413 tok/s** | **63.7–64.5 tok/s** (flat O(1)) | 5.04–5.30 GiB | **100% PASS** |
| **Apple M4 Pro (48 GiB · Metal 4)** | Multi-turn Prefix Cache Hit (32K → 36K) | 42.3K | **12.26s** (**3,449 tok/s eff**) | **64.3 tok/s** | 5.26 GiB | **100% PASS** |
| **Apple M4 Pro (48 GiB · Metal 4)** | **Stock Qwen4 `MTP-1`** (Code / 32K NIAH) | 30 – 37.5K | 401.7 tok/s @ 37.5K | **73.9 – 77.0 tok/s** | 5.77–6.26 GiB | **100% PASS** (75.1% accept) |
| **Apple M4 Pro (48 GiB · Metal 4)** | **Prompt Lookup** (`--qwen4-prompt-lookup`) | 37.5K | 409.5 tok/s | **79.1 tok/s** | 4.97 GiB | **100% PASS** (0 extra weights) |
| **NVIDIA RTX 5070 Ti (16 GiB · CUDA `sm_120`)** | Resident Single-Stream + Native DFlash2 | Resident | Native `sm_120` PTX | **100+ tok/s** base · **5.68 ms/r** DFlash2 | 11.48 GiB experts (0 spills) | `7.91e-6` DFlash2 parity |

On Apple M4 Pro Metal 4 kernel microbenchmarks (`vocab=248,320`, `TQ3-log8`): `B=1` reaches **76.7–79.0 tok/s**, `B=8` reaches **207.5 tok/s** (**279.8 tok/s** TTC shared-prefix), and `B=16` reaches **251.9 tok/s** (**335.5 tok/s** TTC shared-prefix). On RTX 5070 Ti (`sm_120`, 0 spills across all 5 active `.ptx` modules): 40L `B=8` batch profile is **12.33 ms** (`649 tok/s` agg) and full 248,320-vocab 395M DFlash2 BF16 drafting runs in **5.68 ms/round**. See [docs/qwen4-serving.md](docs/qwen4-serving.md) for the complete breakdown.

---

## Install & Build

```bash
# Prebuilt release installer (falls back to source build guidance if no release asset exists)
curl -fsSL https://raw.githubusercontent.com/odvcencio/eos/main/scripts/install.sh | bash

# Pure Go build (compiler, tooling, host runtime)
make build-pure

# Full native GPU build (CUDA on Linux, Metal 4 on macOS, Vulkan 1.1 on Linux/Windows)
make build

# Or install directly
go install m31labs.dev/eos/cmd/eos@latest
```

Inspect detected GPUs, drivers, and dedicated decoder support:

```bash
eos doctor
eos backends --json
```

---

## Quick Starts

### 0. Zero-Friction Pull & Unified Serve (`eos pull` & `eos serve`)

Pull a Hugging Face checkpoint (auto-skipping `vision_tower`-only shards unless `--include-vision` is passed) and launch the right native engine automatically across Muse Glimmer, Aether Mini/Max (LoopedMoE/RecurrentMoE), and `.mll` packages:

```bash
# Pull a checkpoint directly from Hugging Face
eos pull hf://owner/repo[@rev]

# Serve a local directory, Hugging Face ref, or .mll file (flags work before or after the target)
eos serve /path/to/muse-glimmer-1.5-30b-nvfp4 --listen 127.0.0.1:8080 --kv-bits 4 --max-batch 4
eos serve hf://owner/repo --listen 127.0.0.1:8080
eos serve model-q4.mll --listen 127.0.0.1:8080
```

Muse Glimmer serving supports OpenAI-compatible SSE streaming, tool calling (with direct-mode post-tool synthesis), multi-slot continuous batching on CUDA and Apple Silicon Metal 4, and grammar-constrained `response_format` (`json_schema` and `json_object`). Reproduce the full serving suite with:

```bash
python3 scripts/bench_serving.py --url http://127.0.0.1:8080/v1 --concurrency 4 --max-tokens 96
```

On Apple Silicon, run the 6,656-wide Glimmer 30B model with Kuda on Metal.

```sh
EOS_KUDA=all eos-glimmer serve --model /path/to/muse-glimmer-1.5-30b-nvfp4 \
  --addr 127.0.0.1:8080 --kv-bits 16 --max-ctx 16384 --max-batch 8 --slot-prefill
```

Check `/v1/stats` for `engine.kuda_nvfp4`, `engine.kuda_mma`,
`engine.kuda_flash_prefill`, `engine.kuda_attention` and
`engine.kuda_norm_pair`. The flags show which kernels the server can use.
Small batches use packed register projections. Larger batches use tiled
matrix multiplication, including fused gate and up projections.

Contiguous prefill and verification use FlashAttention for batches of
at least eight tokens. Mixed batches and scattered KV pages use the
slot attention kernels. To compare contiguous prefill on the same model,
set `EOS_CHUNKED_PREFILL=0 EOS_PAGED_KV=0` before starting the server.
Set `EOS_KUDA=0` to run the native Metal control. For Q4 KV, Kuda keeps
the original attention partition order across full and sliding layers.

Metal divides the context budget among slots. The example gives each
request 2,048 positions. Paged slots use complete 16-token pages. When
a prompt and its requested output need more than one slot, the server
waits for active requests to finish and uses the full cache exclusively.
A request that exceeds the full budget returns HTTP 400. Set `max_tokens`
to the output length you need to keep shorter requests eligible for batching.

For speculative decoding, add `--dflash /path/to/dflash2 --dflash-mode gpu`.
To enable reasoning for an individual chat request, set `"reasoning_effort": "low"`.

Verified live measurements (`muse-glimmer-1.5-30b-nvfp4`, `eos serve` / `eos-glimmer serve`, plus kernel parity benches):

| Hardware / Backend | Workload | Result | Notes |
| --- | --- | --- | --- |
| **Apple M4 Pro (48 GiB · Metal 4)** | Cold `3,372`-tok prefill (FA2 + `64×32_lut`) | **109.72 tok/s** (`30,731.6 ms`) | Down from `35,301.3 ms` (`95.52 tok/s`, **+14.9%**); short `177`-tok prefill `1,764.7 → 1,464.9 ms` (**+20.5%**) |
| **Apple M4 Pro (48 GiB · Metal 4)** | Multi-turn `>2K` prefix cache (`3,363/3,407` hit) | **52.68×** TTFT speedup | SSE `30,743.4 → 583.6 ms`; non-stream `30,731.6 → 568.9 ms` (**`5,988.6 tok/s`** eff, up from `5,036.8`); structured decode **`41.60 tok/s`** (`8.0` commits/round) |
| **Apple M4 Pro (48 GiB · Metal 4)** | Single-stream prose + GPU DFlash-2 | `15.18 tok/s` SSE (`15.00` non-stream) | `spec_rounds=46`, `48/311` accepted (`2.04` commits/round; prior run `17.32 tok/s` at `2.26` commits/round); `0 ms` prompt-lookup fast path (`>=4` tok) |
| **Apple M4 Pro (48 GiB · Metal 4)** | 4-way continuous batching (`max_batch=4`) | **16.25 tok/s** agg (`4.06`/req) | `343` tok in `21,104.0 ms`, `batched_steps+=90` (down from `95`), `errs=0`, `17,779.4 MiB`, fused `b8` argmax `lm_head`, `StepSpecBatchSlots` |
| **Apple M4 Pro (48 GiB · Metal 4)** | Strict `json_schema` + 2-turn tools | **5/5 PASS** · **0 tool loops** | Verified via `scripts/bench_serving.py` and `buckley --tools read_file` (`requests=2`, `tool_calls=1`) |
| **Apple M4 Pro (48 GiB · Metal 4)** | Qwen4 Split-WY DeltaNet + NVFP4 DFlash-2 | **1.55×** WY (`t=64` FP32) · **3.01×** DFlash-2 | `t=64` FP32 `0.2208 → 0.1424 ms`, `t=128` FP32 `0.2821 → 0.1860 ms` (`max_err<=1.7e-5`); NVFP4 DFlash-2 `0.3740 → 0.1245 ms` (`cosine=0.9896`) |
| **NVIDIA RTX 5070 Ti (16 GiB · CUDA `sm_120`)** | Glimmer FA2 prefill (`B=64, pos=2050`) | **1.60×** FP16 · **2.93×** Q4 | FP16 sliding `0.903 → 0.565 ms` (`max_err<=7.5e-8`); Q4 full `1.725 → 0.589 ms` (`max_err<=8.9e-8`); `graphVerify8Taps` + batched `verifyStaged` `lm_head` |
| **NVIDIA RTX 5070 Ti (16 GiB · CUDA `sm_120`)** | Qwen4 TF32 WY DeltaNet + batched draft verify | **2.29–6.48×** WY · **1.42–2.93×** batch verify | Clean WY `t=64` `0.1804 → 0.0278 ms` (`6.48×`), `t=256` `0.3151 → 0.0734 ms` (`4.29×`); FP16 `VerifyResidentDraftBatch` `three_sessions_all_accept` `8.433 → 2.875 ms` (`2.93×`) |
| **NVIDIA RTX 5070 Ti (12 GiB cap · `sm_120`)** | Unified `eos serve` + strict `json_schema` | Exact typed JSON | `41` GPU / `11` CPU layers, `12,081.2 MiB` VRAM, `2,855.5 MiB` pinned async spill, `max_full_slots=4096` (`--slot-prefill`), exact `{"is_prime":true,"number":17}` |

### 1. Serve Qwen4-35B-A3B at 1M Context (Fully Offline)

```bash
eos_cache="$PWD/eos-qwen4-cache"

# Download pre-packed TQ3 experts from Hugging Face and pack dense + q4row PLE locally
hf download M31-Labs/Qwen4-35B-A3B-Eos-TQ3 --local-dir "$eos_cache/c06f0c19d9411aba77f8d5948f69ae825c7161cb"
eos qwen4 prepare --cache "$eos_cache" --dense-only --ngram-on-disk

# Standard 1M-context server with q4 KV + 4 GiB multi-turn prefix cache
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

For peak single-stream reasoning throughput (up to **129.5–155.1 tok/s** on Apple M4 Pro), download the Apache-2.0 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) checkpoint and pass `--qwen4-dflash-dir "$dflash_dir" --qwen4-dflash-format bf16` (works with `--qwen4-prefix-cache-mib`!). Alternatively, use Stock Qwen4 MTP (`--qwen4-mtp-cache "$eos_cache" --qwen4-mtp-tokens 1`) or zero-extra-weight `--qwen4-prompt-lookup`. Full guide: [docs/qwen4-serving.md](docs/qwen4-serving.md).

### 2. Serve Portable Causal LMs (`generate-lm` / `serve`)

```bash
eos generate-lm --backend metal --model model-q4.mll --prompt "The capital of France is"
eos serve --lm-backend vulkan --lm local=model-q4.mll --listen 127.0.0.1:8080
```

For a mixed Q4/Q8 package, give the importer a few representative prompts
(one per nonempty line) and a budget for extra packed weights. This example
allows up to 16 MiB for Q8 upgrades.

```bash
eos import-lm --source ./snapshot --out ./mixed.mll --quant q4 --group-size 64 \
  --calibration prompts.txt --q8-budget-bytes 16777216 --json
```

Calibration runs the Q4 decoder on CPU with a fresh context for each prompt.
It measures input activations and ranks whole attention and feed-forward
matrices by estimated reduction in relative output error per extra byte.
It weights that estimate by the number of remaining blocks so errors
earlier in the model get more weight. This is an experimental heuristic.
The importer rereads the original safetensors to quantize selected matrices
to Q8. Embeddings and the output head stay Q4. Allow host memory for both
packed copies during import.

The JSON report lists the selected matrices and the extra bytes for their
codes and scales. Package metadata, runtime buffers and the KV cache are
outside that budget. Check quality on separate prompts before serving.

### Reuse embeddings for repeated inputs

```sh
eos serve --model search=internal/eosfind/refined.omni --embedding-cache-mib 16
```

The cache shares a budget across the server's embedding models. It keeps native vectors and hashes of the exact input bytes in memory. A hit requires the same model alias and role. Requested output dimensions are applied after lookup. Entries expire on eviction or restart. Leave the cache disabled (the default) for sensitive inputs or workloads with few repeats.

### Use a trained projection for code search

Use the same sealed projection head for documents and queries. The head fixes the output width and normalizes each vector. For example, with a head trained on the installed Mini encoder, run

```sh
eos embed --model eos-embed-mini-3l-q8 --projection-head code-128.mll --role query --json 'limit GPU memory'
eos search-code --model eos-embed-mini-3l-q8 --projection-head code-128.mll --dir . 'limit GPU memory'
eos serve --model code=eos-embed-mini-3l-q8 --projection-head code-128.mll
```

In Go, pass `eosruntime.WithProjectionHead(path)` to `OpenEmbedder`. The head's `provenance.model_sha256` must match the encoder file. For a length override or LoRA, also supply the input `provenance.embedding_space_id` when training the head. Eos checks this field whenever present. Omit `--dim` and serve one explicit embedder per head. Projection runs on the CPU after encoding.

The projected space has a different `embedding_space_id`. Rebuild external indexes when changing heads. Eos code search uses a separate index automatically. Evaluate retrieval on your own queries before switching a general-purpose index to a specialist head.

### Inspect CUDA embedding memory

On Linux with a CUDA-enabled build, try an installed BERT model and inspect the buffers after inference.

```bash
eos embed --model eos-embed-mini-3l-q8 --json 'How do I limit GPU memory?' | jq '.bert_memory'
```

The TF32 and BF16 fast paths pack the vocabulary table only when they can reconstruct every FP32 value exactly. Set `EOS_BERT_CUDA_TOKEN_TABLE=fp32` to use the expanded table for comparison. The default is `auto`. The other encoder weights keep their usual precision.

To save more GPU memory, set `EOS_BERT_CUDA_TOKEN_TABLE=mapped` before launching Eos. The GPU reads token rows from a pinned copy in host RAM. This can add transfer latency and requires CUDA host mapping support. Eos returns an error if mapping fails. The original host weights remain loaded in all three modes.

The CLI reports `bert_memory` for the fast path. A running server exposes the same snapshot under each model's `runtime` in `GET /v1/info` after a successful request.

| Counter | What it measures |
|---|---|
| `token_table_bits`, `token_table_bytes`, `token_table_mapped` | Precision, storage including row scales, and location of the current vocabulary table |
| `weight_bytes` | GPU weights across the runtime's cached fast BERT models |
| `scratch_bytes` | Reusable GPU buffers sized for the largest batch seen |
| `workspace_bytes` | GPU workspace reserved for the selected cuBLASLt algorithms |
| `pinned_host_bytes` | Host memory allocated for mapped tables |

Add `weight_bytes`, `scratch_bytes` and `workspace_bytes` to count the retained GPU buffers. The token table is already included in either GPU weights or pinned host memory. Driver, allocator and library overhead are outside this count.

### Try dense decoding with Kuda

```sh
EOS_KUDA=all eos generate-lm --backend cuda --model model-q4.mll --prompt "The capital of France is"
EOS_KUDA=all eos serve --lm-backend cuda --lm local=model-q8.mll --listen 127.0.0.1:8080
```

On Apple Silicon, `EOS_KUDA=all` enables Kuda-generated Metal kernels for
embedding lookup, RMSNorm, packed projections, residual addition, SwiGLU
and final logit softcapping. Existing `.mll` files work unchanged.

For 64- and 128-wide attention heads, one dispatch combines optional Q/K
normalization, rotary embeddings and KV writes. A second dispatch computes
attention over the active window. This removes the score buffer and keeps
the KV cache in FP32. Other head widths and devices without 256-thread
groups use portable attention.

When all seven layer projections use complete 64-weight groups of Q4 or
Q8 and the device supports these kernels, prefill processes up to 16
consecutive tokens of one prompt per layer. Four tokens share each packed
weight read. Each query sees only its own causal prefix and sliding window.
The attention output and down projections add directly to the residual
stream. The up projection applies SwiGLU against the gate output. These
stores also run during single-token decode.

For prefill the decoder reserves temporary activations and one logits
row. If that allocation fails, it halves the chunk size and retries down
to one token. Models with other projection layouts keep the single-token
schedule. Floating-point reduction order can affect the last bits of logits.

When the output head also uses complete group-64 Q4 or Q8 weights,
`eos serve` can decode up to eight requests in one Metal submission.
Each request has its own KV cache, position, sampling and stop rules.
The projections share weights and the decoder downloads one logits row
per request. The decoder releases the shared scratch when the last cache
closes. If batch scratch cannot be reserved, the server runs those steps
individually.

Use `--batch-size 1` to serialize requests or `--batch-size 4` to cap
active requests at four per decoder, including aliases. A single active
request skips the wait. For concurrent requests, `--max-batch-wait` sets
the grouping window (default 200 µs on this path). See `decode_batches`
and `decode_rows` under `lms` on `/v1/info` for completed groups and
the number of tokens processed in those groups.

```sh
EOS_KUDA=all eos generate-lm --backend metal --model model-mixed.mll --prompt "The capital of France is"
EOS_KUDA=all eos serve --lm-backend metal --lm local=model-mixed.mll --batch-size 8 --listen 127.0.0.1:8080
EOS_TEST_KUDA_METAL=1 CGO_ENABLED=1 go test ./runtime/backends/metal -run TestKudaMetal
```

On Linux with the CUDA-enabled CGo decoder, `EOS_KUDA=all` loads Kuda
kernels before graph capture. Single-token decoding reads packed Q4
matrices and their scales directly from GPU memory. This includes
bias-free attention projections, feed-forward projections and the output
head with 64-value groups and widths divisible by 64. Compatible gate
and up projections share one kernel when no adapter is active.

For dense caches, Kuda also handles aligned RMS normalization and fused
residual addition. With head width 64 or 128, one kernel applies optional
query and key normalization, rotates the heads and writes the new key and
value to the current cache position. The next kernel reads that layer's
history, respecting its sliding window. Both kernels read the position
on the GPU so graph replay can advance without rebuilding the graph.

During prompt prefill, one kernel applies optional query and key
normalization and rotary embeddings, then writes the whole chunk to the
dense cache at the current offset. Kuda shares each key and value load
across up to four adjacent queries of the same head. Each query sees
only its own causal history. This path needs no extra score buffer.

Kuda reads signed Q8 weights in groups of 64 and runs Q4 and Q8
integer dot products (DP4A) for eligible single-token graphs. It
quantizes activations on the GPU and can combine this step with residual
addition and RMS normalization. With a dense cache and 128-wide heads,
Q8 attention also packs its output for the next projection in the same
launch. It writes FP32 values, signed bytes and one scale per 64 values.
Q4 uses separate even and odd lanes and
corrects for the zero point using the original activation sums.

Kuda row projections share a weight load across up to four rows of
activations for short prompts and independent decode slots. These
projections keep Q4 and Q8 weights packed even with bias, ragged widths
or partial scale groups. They also accept FP32 weights. Independent
slots use dense KV caches and CUDA for attention and normalization. Two-branch
guidance uses Kuda attention at head widths 64 and 128. It records
separate Kuda DP4A launches for eligible quantized projections.

Use an NVIDIA GPU with compute capability 7.5 or higher. On 8.0 or
higher, prompts of at least 16 tokens can use Kuda Tensor Core
projections for Q4, Q8 and FP32 weights. They convert operands to FP16
in the kernel and accumulate in FP32. The input width must be a multiple
of 64 and the output width a multiple of 16. Set `EOS_DEC_NO_TC_PREFILL=1`
to disable Tensor Core prefill in both modes. Kuda usually uses row
projections when a projection does not fit a Tensor Core tile.

For models that use Q8 DP4A decode without LoRA, even a small rounding
difference during prefill can change how the next step quantizes activations.
For multi-token prompts without a Tensor Core projection, Kuda expands
group-64 Q8 weights to FP32, cuBLASLt performs the same pedantic FP32
multiply as the CUDA backend, and Kuda adds any bias. This also applies
to prompts of 2–15 tokens. The reusable scratch buffer needs four bytes
per weight in the largest quantized layer matrix. Single-token decode
and independent slots keep their packed weights.

On a decoder with both Q4 and Q8 layer projections, Kuda also uses this
FP32 path for complete 64-weight groups when a prompt has at least 64
tokens, Tensor Core prefill is unavailable or disabled, and LoRA is off.
If the scratch allocation fails, mixed prefill keeps using packed rows.

To use a compressed KV cache, add `--kv-mode turboquant --kv-bits 4`
or `--kv-mode turboquant --kv-bits 8` to `generate-lm`. For head widths
64 and 128, Kuda packs keys and values, rotates queries and computes
causal attention directly on packed data. This includes imported cache
rows, prompt chunks and single-token decode. The cache stays compressed
between steps. The existing CUDA kernels handle other head widths.
Use `EOS_KUDA=turboquant` to switch only these cache kernels and keep
CUDA projections.

For single-token TurboQuant decode with FP32 activations, aligned Q4
projections with 64-value groups follow CUDA's accumulation order.
Each lane handles eight columns for projections with fewer than 1,024
rows. For larger projections it adds four eight-value dot products
before scaling the sum. With no active adapters, Kuda can launch query,
key and value together, and gate and up together. Each projection in a
group needs at least 1,024 rows. Otherwise Eos runs them separately.

Compare against the same cache precision. Small
projection differences can change which codes a compressed cache stores
and affect later token choices.

To compare logits after a 512-token prompt and 36 fixed decode steps
at both cache precisions, run the following command with a local
Qwen3-0.6B Q4 model. A match measures agreement between backends.
Both paths still quantize the cache.

```sh
EOS_TEST_KUDA_Q4_MODEL=/path/to/qwen3-0.6b-q4.mll CGO_ENABLED=1 \
  go test -v -count=1 -run '^TestDecoderKudaQ4Precision$' ./runtime
```

To try mean squared error (MSE) quantization for keys, set
`EOS_KUDA_TQ_MSE=1` alongside `EOS_KUDA=all` or `EOS_KUDA=turboquant`
before starting Eos. This affects TurboQuant caches with 64 or 128
channels per head on the Linux CUDA decoder. The decoder keeps the
same layout until it closes. Other head widths use CUDA's usual format.

MSE spends all 4 or 8 bits on the key's centroid index. It skips the
residual sign projection and its matrix. One kernel packs new keys and
values and rotates the queries. For example, a 128-channel
head at 4 bits stores 136 bytes per token for keys, values and norms.
The default format stores 144 bytes and estimates inner products with
a separate sign correction. MSE trades that unbiased estimate for lower
reconstruction error. Output tokens can change. Try 8 bits first when
accuracy matters, and compare with a dense cache on your prompts.

For models with learned query and key normalization scales, try
`EOS_KUDA_TQ_MSE=balanced` with a 4-bit cache. Kuda scales each pair of
rotary key channels and inversely scales the query before quantization.
The scales preserve the unquantized dot product. They take four bytes per
head channel per physical layer, shared across heads and cache entries.
With `EOS_KUDA=all`, eligible layers also use the original keys and values
for attention on the first multi-token chunk while writing the packed
cache. Later chunks and decode read the packed cache. With
`EOS_KUDA=turboquant`, attention always uses the packed cache.
Layers without usable scales and 8-bit caches keep ordinary MSE behavior.
Check your own prompts against a dense cache before enabling this option.

For 4-bit caches, `EOS_KUDA_TQ_MSE=mixed4` keeps FP16 copies of the first
four keys and values and the 32 most recent positions. It applies the
same balancing when scales are available. Kuda uses the packed codes
between those two ranges. The circular buffer holds the tail at the
end of each appended chunk. Causal and sliding-window limits still
apply to every query. Different chunk sizes can change rounding and
which positions use FP16.

Each logical layer allocates `4 × min(capacity, 36) × head_dim` extra
bytes per KV head. A 128-channel head with room for 512 tokens uses
18,432 extra bytes alongside 69,632 bytes of packed data and norms.
At short capacities the extra copies can outweigh the savings of
4-bit packing. Eight-bit caches skip the FP16 copies. If a mixed4
write fails after updating the circular buffer, call `Reset` and
refill the cache before retrying. The server discards failed caches.

During mixed4 decode, Kuda uses 512 threads at 256 visible tokens and
1,024 threads at 512 visible tokens. Shorter histories use 256 threads.
The visible length respects the sliding window. The wider reduction
can change floating-point rounding. Compare with a dense cache before
enabling this mode for your model.

For CUDA serving, include `"kv_mode":"turboquant","kv_bits":4` or
`"kv_mode":"turboquant","kv_bits":8` in a completion or chat request.
Eos allocates the compressed cache directly. Between requests, each
model can keep one cache with up to 64 MiB of packed entries plus its
quantization tables. Eos resets all sequence lengths after each request.
Switching precision, asking for more capacity or switching to dense
attention releases the previous cache.

Compare generated tokens and latency with `EOS_KUDA=0` on your device.
Floating-point reduction order and the use of FP32 activations in the
batch APIs can affect token choices. To time the same 64 decode steps
in both modes, excluding model load, prefill and four warmup steps, run
the benchmark with a local model file.

```sh
EOS_TEST_KUDA_MLL="$PWD/model-q4.mll" CGO_ENABLED=1 go test ./runtime/backends/cuda \
  -run '^$' -bench '^BenchmarkDecoderKuda$' -benchtime=5x
```

Use `-bench '^BenchmarkDecoderKudaPrefill$'` to time warm prompt
processing at 64, 256 and 1,024 tokens, up to the model's context limit.
Each iteration resets the cache and returns the last token's logits.
Use `-bench '^BenchmarkDecoderKudaLongContext$'` to time 64 decode
steps after a 1,024-token prompt and four warmup steps. The prompt and
warmup are excluded from decode timing.

### Try Kuda with embeddings, speech and physics

Set `EOS_KUDA=all` before opening a CUDA model. On GPUs with compute
capability 7.5 or higher, the following operations can use Kuda.

- BERT encoders with masked mean pooling and FP32 activations (including
  TF32 matrix products) compute the mean and L2 normalization together.
  Check `bert_memory.kuda_masked_mean` in the embedder runtime info.
  CLS pooling and BF16 activations use the existing CUDA kernels.
- NeuCodec decodes eight two-bit levels from each code and applies the
  first projection in one kernel. This leaves the speech model and its
  token generation unchanged.
- NeDO v4 packs the preconditioned gradient history on the GPU.

### Serve Aether Mini and Max

```sh
eos serve --moe-dir "$mini" --moe-alias mini --moe-prefix-cache \
  --moe-needle "$adapter" --moe-needle-infill-only
eos eval-code --moe-dir "$max_revision_dir" --backend cuda --expert-format tq3 \
  --kv-format fp16 --recurrent-moe-ple-prefetch-workers 4 --lang python --json
```

For Max with prepared Q4 expert banks, a 16 GB CUDA card can keep the
dense stack on the GPU and load selected experts from disk. For example,
start with an 8 GiB expert cache and a small context.

```sh
EOS_KUDA=all eos serve --lm-backend cuda --max-length 256 \
  --recurrent-moe-cache "$max_revision_dir" --recurrent-moe-checkpoint max \
  --recurrent-moe-profile resident --recurrent-moe-expert-storage disk \
  --recurrent-moe-expert-format q4 --recurrent-moe-q4-cache-mib 8192 \
  --recurrent-moe-shared-format q4 --recurrent-moe-kv-format q4 \
  --recurrent-moe-max-batch 1
```

The budget covers packed gate/up and down weights. Leave room for the
other weights, working buffers and KV cache. Reduce the budget if loading
runs out of VRAM. A zero cache budget keeps paging disabled.

Paged Q4 serves one sequence at a time by default. To decode two requests
together, set `--recurrent-moe-max-batch 2` in the command above and send
two requests at once. Each sequence needs its own KV and recurrent state.
Choose a batch size that fits the GPU. Eos rejects paged batches above the
mapped backend's limit. The same limit applies to parallel reasoning
branches. Each independently scheduled model needs its own paged
decoder. Tree search with intermediate self-verification needs an
additional slot for a probe. Draft verification remains disabled.

With `EOS_KUDA=all` on SM75 or newer, Kuda keeps the expert directory
and eviction order on the GPU for caches up to 8,192 slots,
256 experts per layer and 65,535 layers. Kuda groups prompt routes to
project and sum multiple tokens at once. Larger directories use the CPU
cache manager.

The default policy evicts the least recently used expert (LRU). To
protect frequently reused experts during long prompts, try
`--recurrent-moe-q4-cache-policy segmented`. This requires a Kuda device
directory with more than 512 slots. A miss loads a page into a
probationary list. Reuse promotes it to a protected list. Once that
list fills, its oldest page moves back to the probationary list.
Eos reserves at least 512 slots or one eighth of the cache (rounded
down), whichever is larger, for probationary pages. Compare
`cache_misses` and `expert_bytes_uploaded` on your workload. Prompts that
use different experts each time can favor `lru`.

For eight routes per token and packed pages up to 2 MiB each, the
resident server normally reserves eight pages of mapped, pinned host memory.
During prefill and decode, a cached layer proceeds entirely on the GPU.
Only misses notify a CPU worker, which reads up to eight experts at a
time. For immutable checkpoints with up to 64 layers, the mapped reader
keeps two bank files open per layer. It opens files on demand for larger
models or if the OS descriptor limit prevents keeping all banks open.
Kuda copies each window into the GPU cache before reusing the buffers.
The worker polls while the group runs. A failed read or a GPU wait
over 500 ms invalidates the group and cache directory.

To try transfer overlap, set `EOS_KUDA_Q4_PIPELINE=1` alongside
`EOS_KUDA=all`. For multi-token groups the worker can read the next
eight pages while Kuda copies the previous eight. This reserves 16
pinned pages instead of eight. During prefill with at least eight
tokens, an available auxiliary stream projects the first four tokens
while later pages transfer. Set `EOS_RECURRENT_MOE_GRAPH_FORK=0` to
disable the second stream. Captured batch decode uses a single stream.

On workloads that repeat prompts, also try `EOS_KUDA_Q4_PREDICT=1`.
This option requires the pipeline and reserves 24 pinned pages in
total. Eos keeps the ordered missing expert IDs from up to eight recent
prefill blocks. When a block resembles a previous one of the same
length, the worker can read up to four pages for the next layer.
Only a matching layer, expert and page position can reuse a successful
read. The GPU still decides every cache admission. Unused reads cost
host bandwidth and can slow serving, especially on new prompts.

To overlap confirmed reads as well, set `EOS_KUDA_Q4_STAGE=1` with
`EOS_KUDA_Q4_PIPELINE=1`. For prefill groups of at least eight tokens,
Kuda previews the layer's planned misses. Eos queues the current eight
pages first. As each reader finishes, it can start a confirmed page
from the next window. At most eight pages are read at a time. Eos
checks the layer, window, slots and expert IDs before acknowledging
each window. With prediction enabled, demand can use free page
positions while earlier guesses finish in the other positions.

On the auxiliary stream, every route using a resident page or one of
the first 32 fills can run early. The remaining routes run after the
copies finish. Eos sums the results once in the original order.

Staging uses one more eight-page bank, for 24 pinned pages in total
or 32 with prediction. It also reserves one preview word per route
per layer and two slot words per route on the GPU. For Max at 64
tokens these arrays use 80 KiB of pinned memory and 4 KiB of VRAM.
Read-ahead can contend for storage bandwidth. All three options
default to off.

A mapped group can contain up to 64 tokens and needs eight cache slots
per token. Larger prompts run in blocks. If a block exceeds the slot
budget or uses gate or up softcaps, Eos checks the fill count on the CPU
and loads the required pages in chunks. Paged batch decode uses the
single-sequence summation order for shared Q4 experts.

Eos automatically uses graph replay when mapped decode and the CUDA
graph driver are available. It rebuilds an empty directory before
capturing a graph. If mapped staging is unavailable, Eos keeps
synchronous paging. Changing prompts can still trigger many disk reads.

Check `lms[].expert_stats` in `GET /v1/info` for `cache_slots`,
`cache_hits`, `cache_misses` and `cache_evictions`. After a request,
`kuda_q4_paged` confirms that Kuda ran both expert projections.
`kuda_q4_segmented` confirms that segmented eviction is active.
`kuda_q4_plans` counts GPU cache lookups by group and
`kuda_q4_plan_routes` counts individual expert selections.
`kuda_q4_decode_plans` counts layers using mapped decode.
`kuda_q4_decode_fills` counts how many of those layers requested pages.
`kuda_q4_group_plans` counts mapped prefill and batch decode layers.
`kuda_q4_group_fills` counts windows that requested pages.
`kuda_q4_pipeline_plans` counts multi-token pipeline plans.
`kuda_q4_prefix_forks` counts prefill layers that used a second stream.
`kuda_q4_stage_plans` counts plans with a fill preview.
`kuda_q4_early_reads` counts confirmed pages whose reads were queued
before their demand windows. Some reads may still be running when
the GPU needs them.
Compare `kuda_q4_prefetch_used` with `kuda_q4_prefetch_reads` to see
how many speculative reads replaced a demand read. Only demanded
pages contribute to `expert_bytes_uploaded`.
`kuda_q4_batch_decode_steps` counts steps with at least two sequences,
and `kuda_q4_batch_decode_tokens` counts their decoded tokens.
`kuda_top8_tokens` counts normalized eight-of-256 selections across layers.
`routed_decode_graph_replays` counts decode graph launches.
`kuda_q4_batch_tokens` and `kuda_router_bf16_tokens` count tokens
across layers. The Kuda BF16 router handles aligned 2,048-wide inputs
using four warps per score through 16 tokens and one warp per score
for 17 to 31. On SM80 and newer, blocks of 32 or more tokens use
Kuda Tensor Core tiles with three BF16 terms per input and FP32
accumulation. To compare against CUDA with CPU cache management,
set `EOS_KUDA=0` and `--recurrent-moe-max-batch 1`.

With infill routing enabled, Mini uses the loaded adapter for completions with a suffix or an encoded fill-in-the-middle prompt ending in the middle token. Chat and plain completions use the base decoder. Check `X-Eos-Needle-Active` on the response. Without the routing flag, the adapter stays active.

With `EOS_KUDA=all`, Mini and Max can reduce aligned expert outputs four
channels at a time, including an optional shared expert contribution.
The `kuda_expert_sum` statistic records this path. Mini can also fuse the
reduction with convolution and report `kuda_expert_mix` instead. After
a completion, check `GET /v1/info` under `lms[].expert_stats` to see which
Kuda kernels the CUDA backend submitted. These flags accumulate over the
life of the loaded model. With `EOS_KUDA=all`, Max can also submit the
packed Q4 vocabulary projection for a single token. Look for
`kuda_q4_matvec`. Max keeps its existing input rounding and checks for
non-finite logits.

With `EOS_KUDA=all`, Max also uses Kuda for the TQ3 gate/up and down
projections during recurrent decode. The kernels read the packed expert
bank directly. Both compact byte norms and FP32 norms work. The server
reports `kuda_tq3_gate` and `kuda_tq3_down` after submitting the respective
kernels. Mapped host banks use aligned vector reads through shared memory
and report `kuda_tq3_staged`. Partial tiles and incompatible layouts
keep their existing CUDA projections.

For repeated routes on host-backed layers, try
`EOS_KUDA=all EOS_CUDA_HOT_EXPERT_SLOTS=32` with the same serving command.
The hot cache is off by default and costs extra VRAM. For example, 32
slots on each of 24 mapped down banks at 2,048 × 512 with one-byte TQ3
norms need 294 MiB plus metadata. Set `EOS_KUDA=0` with the same slot
count to compare CUDA at the same memory budget.

- `kuda_hot_plan` records a one-warp replacement plan for up to 32 slots
  per layer. Larger caches retain the CUDA planner.
- `kuda_hot_fill` records the Kuda page copy kernel for Q4 and TQ3. Use
  `cache_hits`, `cache_misses` and `expert_bytes_uploaded` to measure reuse.
- `kuda_q4_cached` and `kuda_tq3_cached` record a single eligible
  projection over hits and misses after its bank is ready. Unsupported
  layouts keep separate CUDA projections for hits and misses.

For group-64 Q4 experts, `EOS_KUDA=all` pairs rows that share the same
input. It uses the router's IDs for direct banks and signed slot IDs for
cached banks. Forward decode applies SwiGLU in the gate/up kernel and
writes only the activation. Check `kuda_expert_gate` and `kuda_expert_down`.
Softcapped activations and the backward pass keep the two raw projections.
For uncached host-mapped banks with a multiple of 2,048 columns and
16-byte alignment, `kuda_q4_mapped` records vector reads through shared
memory. Narrow rows and banks in VRAM use the direct paired kernel.
At 2,048 × 512 each Q4 down page takes 576 KiB. Sixteen slots require
9 MiB per mapped down bank, plus metadata.

For Max, `EOS_KUDA=all` also enables 128-channel input rotation and fused
SwiGLU plus rotation. Softcapped activations retain the CUDA implementation.
Look for `kuda_tq3_rotate` and `kuda_tq3_swiglu_rotate`. Check these
additional flags when serving multiple prompt tokens.

| Expert statistic | Work submitted |
| --- | --- |
| `kuda_tq3_grouped` | Blocks of up to 16 tokens reuse packed rows by expert. On four- and eight-route tiles the separate fused CUDA gate path can still run. |
| `kuda_tq3_tensor_gate`, `kuda_tq3_tensor_down` | Longer blocks with eight- or sixteen-route tiles on SM 8.0+ pack activations once as FP16 high and residual pairs. |
| `kuda_tq3_tensor_staged` | Mapped 512-column down banks with compact norms stage their codes and norms in shared memory. |
| `kuda_tq3_reduce` | Route weights are applied in the original order with a separate shared-expert row per token when present. |

The resident CUDA profile uses a 16-route tile by default. Larger specialized
CUDA tiles and bulk transfers keep their existing paths. For a comparison
with the same weights and cache settings, restart with `EOS_KUDA=0`.

For Mini, `eos moe generate` and `eos moe bench` size the attention cache from the prompt and `--max-tokens`, up to the existing layer limits. For a shared server, set `--max-length` to the longest combined prompt and completion you intend to serve. A smaller limit can truncate long prompts. In CUDA JSON reports, `vram_stats.resident_looped_kv_bytes` is part of `vram_stats.total_device_buffer_bytes`. Both counters exclude driver and allocator overhead.

To compare Mini decoding modes, run `eos moe bench` with the same input and token budget for `--speculative off`, `prompt`, `loop` and `auto`. Prefill includes the first prediction. The decode rate counts subsequent tokens only. Each run processes the prompt once. Compare total time and generated token IDs across modes.

Mini on CUDA can score cached keys in parallel. The kernels share up to 4 MiB of scratch space across layers and fall back to serial scoring if the workspace or kernels are unavailable. To compare the two paths, run the same benchmark with `EOS_LOOPED_PARALLEL_ATTN=1` and `EOS_LOOPED_PARALLEL_ATTN=0`. Use `EOS_LOOPED_GRAPH_DEBUG=1` to check the workspace allocation.

Try the experimental Kuda kernels for Mini on CUDA with the same checkpoint and prompt for both runs.

```sh
EOS_KUDA=0 eos moe bench --local --dir "$mini" --backend cuda --tokens 1,2,3,4 --runs 5 --json
EOS_KUDA=1 eos moe bench --local --dir "$mini" --backend cuda --tokens 1,2,3,4 --runs 5 --json
```

`EOS_KUDA=1` normalizes the query, key and value inputs in one launch when
all three have aligned weights and the channel count is divisible by four.
It groups up to five eligible Q4 attention projections in a second launch
and fuses two- and four-tap output convolutions with their residual additions.
Full attention can also compute the FP32 key and value convolution weights
and optional attention sink together. A single launch then convolves both
keys and values, clips the keys, normalizes the values and advances both
histories. This works for one-, two- and four-tap full attention with grouped
controls and two- or four-tap sliding attention. Check `kuda_kv_conv_norm`
under `vram_stats.stats` for this step. The other steps report `kuda_grouped_rms`,
`kuda_grouped_q4`, `kuda_grouped_f32` and `kuda_sconv`.
Full traces retain the separate attention result.

When a layer has no `mlp_parallel` adapter, Eos can combine the weighted
expert outputs, the two- or four-tap convolution and the residual addition
in one direct launch. Use `EOS_KUDA=all` to try this fusion during CUDA
graph replay too. Check `kuda_expert_mix` under `vram_stats.stats` for
at least one fused launch. An adapter that needs the weighted sum still
runs before the convolution.

The same switch enables Kuda
AdamW for `eos moe train-lora --backend cuda`. The optimizer combines up to
65,536 parameters per update with 1 MiB of reusable device storage. Larger
tensors keep their separate updates. Check `kuda_adamw` and `kuda_adamw_packs`
in the training JSON. The latter counts packed launches across all steps.
During adapter loading, Eos also combines adjacent tensors into one device
allocation and upload per group. It reuses up to 1 MiB of host memory and
loads larger tensors individually. The training JSON reports the number of
combined transfers as `kuda_lora_packs` when this path runs. The GPU also
combines shared and per-layer router biases when you switch adapters.
Check `kuda_router_bias` for this step. The workspace keeps up to 1 MiB
of base biases on the device and falls back to host updates under memory
pressure.

For FP32, BF16 and Q4 LoRA adapters of rank 1 through 256, `EOS_KUDA=1` can
combine two to four updates to the query, key, value and attention gate.
Each group uses two launches. The weights in a group must have the same
format and the Q4 base projections must be ready together. BF16 weights
stay compressed in device memory and expand to FP32 during the product.
Look for `kuda_grouped_lora` in the training JSON or `vram_stats.stats`.
`EOS_KUDA=all` also runs eligible individual updates with Kuda and reports
`kuda_lora`. Higher ranks use the existing kernels.

With `EOS_KUDA=1` or `all`, Eos keeps v3 Q4 adapter weights packed on
the GPU and decodes them inside both products, even for a single update.
Check `kuda_q4_lora` in `vram_stats.stats`. The input matrix uses 32 bytes of codes and
one FP32 scale per 64 columns. The output matrix uses four bytes of codes
and a copy of the original scale per eight rank values. Partial groups
are padded. The CPU keeps the decoded weights. Eos uses that copy
if you edit the values, omit packed data, disable Kuda or exceed rank 256.

To compare the packed and native CUDA products on local weights, set
`EOS_TEST_KUDA_Q4_ADAPTER` to a v3 Q4 adapter, `EOS_TEST_KUDA_Q4_MLL`
to a Q4 decoder package, or both. Run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -v -count=1 -run '^TestKudaCUDA(AdapterFile|MLLProjections)$' ./runtime/backends/cuda`.
The tests use fixed inputs, skip unset paths and report the adapter
payload or the largest projection buffer. They measure individual
matrix products. Use a model evaluation to check generation quality.

You can resume an existing checkpoint with the switch on or off.
To compare 20 training steps on a small synthetic model, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkMoEKudaTrainingCUDA$' ./cmd/eos`.

With 32 to 256 experts, `EOS_KUDA=1` also runs the
[router](runtime/backends/cuda/kuda/routes.kd) in one CUDA warp. It
selects up to 32 experts by sigmoid or softmax score plus bias, then
normalizes the original scores. `EOS_KUDA=all` also enables this path
below 32 experts. Larger routers keep the existing CUDA kernel.
Check `kuda_router` in `vram_stats.stats` or the training JSON.
Approximate exponentials can affect close rankings across devices.

To time a router that selects eight of 128 experts, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDARouter$' -benchtime=128x ./runtime/backends/cuda`.

For looped resident Q4 experts, `EOS_KUDA=1` uses the router's device IDs to
compute the gate and up projections together. Each warp applies SwiGLU
before storing its output. This saves a launch and avoids storing
and rereading the two projection results. Check `kuda_expert_gate` in
`vram_stats.stats`. `EOS_KUDA=all` also tries the indexed down projection
(`kuda_expert_down`). The paired Q4 kernel described above handles eligible
hot caches under `EOS_KUDA=all`. Rotated TQ3 weights use their own kernels.

To compare the three paths on a synthetic layer with 3,584 input channels
and four active experts of width 1,024, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDAExpertProjections$' -benchtime=64x ./runtime/backends/cuda`.
The benchmark reports direct launches and CUDA Graph replay separately.

For Q4 vocabulary and attention gradients, `EOS_KUDA=1` also loads the
[transpose kernel](runtime/backends/cuda/kuda/transpose.kd) on first use.
Check `kuda_q4_transpose` in the training JSON. Through 256 input values,
the kernel follows the native four-way summation order. Larger products
use parallel reductions that can change rounding and checkpoint bytes.
Split reductions reuse a 2 MiB buffer and sum partial results in a fixed
order. Eligible Tensor Core batches keep their existing path.
To compare native and Kuda launches with weights on the GPU, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDAQ4Transpose$' -benchtime=32x ./runtime/backends/cuda`.

With `EOS_KUDA=1`, resetting the model between requests batches the writes
that clear convolution history, token counters and cached positions.
Check `kuda_reset` in the CUDA executor statistics.

With device counters, Kuda advances the token position and layer visits
inside the decoder. This removes a host upload per token and a separate
position launch per prompt row during graph replay. Traces and rewinds
resynchronize the counters before reuse. Check `kuda_advance` in the
CUDA executor statistics.

For Mini serving with `--moe-prefix-cache`, `EOS_KUDA=1` batches CUDA
checkpoint copies and restores token and layer counters together. The
decoder keeps a host copy of each saved branch. It can also reuse one
device buffer of up to 8 MiB for ordinary checkpoints. Larger or unaligned
backups use the existing transfers. Speculative verification uses its
own buffer. The CUDA executor reports `kuda_checkpoint` and `kuda_counters`
when it submits these kernels. To time restore alone and save plus restore,
run `EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDACheckpoint$' ./runtime/backends/cuda`.

For speculative verification, `EOS_KUDA=1` shares Q4 vocabulary weights
across up to four draft positions per warp when the vocabulary has at
least 16,384 rows. Eligible batches of eight still use Tensor Cores first.
Check `kuda_verify_q4` in the CUDA executor statistics to see whether
the shared projection ran. `EOS_KUDA=all` also tries it on smaller vocabularies.
To compare it with the native scalar path, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDAVerifyQ4$' ./runtime/backends/cuda`.

After projection, `EOS_KUDA=1` selects the highest-scoring
token for each draft position in a batch. The verifier applies the vocabulary
adapter and softcap before selection. Equal scores keep the first token.
The verifier loads its own [selection kernels](runtime/backends/cuda/kuda/selection.kd)
on first use. Vocabularies larger than 16,384 tokens use two launches and
4 KiB of scratch for up to eight draft positions. Check `kuda_verify_argmax`
in the CUDA executor statistics. Use `EOS_KUDA=all` to try the same kernels
for single-token greedy decoding, reported as `kuda_argmax`.
To compare verify and rewind with per-row and batched selection, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDAVerifyArgmax$' ./runtime/backends/cuda`.

`EOS_KUDA=all` also enables individual aligned Q4 and float32 matrix-vector
products (`kuda_q4_matvec` and `kuda_f32_matvec`) and weighted RMS normalization
(`kuda_rms`). Individual launches can be slower on some shapes. The kernels
use parallel sums with `@fastmath`, so compare token IDs
as well as timing. Unsupported layouts use the existing kernels. The device
workspace reads the switch when it opens. Leave it unset to use the defaults.

The Go binary embeds the selection, transpose and [model kernels](runtime/backends/cuda/kuda/looped.kd)
as compressed PTX. Normal builds need no Kuda compiler or CUDA toolkit. To rebuild
all modules and their manifest entries on Linux, run
`CGO_ENABLED=0 go generate -run 'kuda/generate.go' ./runtime/backends/cuda`.
The generator pins the standalone KudaScript sources separately from the
compiler used through `go run`. To compile those standalone generators with
a self-hosted Kuda binary and compare their output, run
`(cd runtime/backends/cuda && go run kuda/generate.go -native-kuda kuda -check)`.
Omit `-check` to regenerate the files. Both modes still use the pinned
compiler for the local model kernels and CPU checks. Before replacing any
embedded files, Eos builds pure Go packages from the local sources and checks
selection, convolution history, projections, gradients, normalization, AdamW and word transfers.
To run those checks and verify the embedded files on a CPU, use
`(cd runtime/backends/cuda && CGO_ENABLED=0 go run kuda/generate.go -check)`.
On a CUDA machine,
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -count=1 -run 'TestKuda|TestMoEKudaCUDA' ./runtime/backends/cuda ./cmd/eos`
checks GPU results, recurrent state, streamed completions, generated tokens and saved training files.
To time separate and grouped normalization, projections and K/V convolutions with and without CUDA graph replay, run
`EOS_TEST_LOOPED_MOE_CUDA=1 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkKudaCUDAGrouped(Attention|Controls|RMS|KV)$' ./runtime/backends/cuda`.

On CUDA, set `EOS_LOOPED_VERIFY_BLOCK=1` with a speculative mode to try verifying several guesses in one vocabulary projection. The causal layers still run in order. A mismatch can require replaying part of the block. This experiment is off by default and falls back to serial verification when graph replay is unavailable.

For either model, send a plain prefix and a nonempty `suffix` to `/v1/completions` with a tokenizer that supports infill. Generation stops at the next file or infill marker. It also stops on an exact copy of a supplied suffix that ends in a newline, contains at least two whitespace-separated fields and fits in 128 tokens. This also applies to streamed infill and `eval-code`. A preformatted infill prompt already includes the suffix, so omit the separate field. Chat and constrained output reject a separate suffix.

For follow-up requests on a trusted local server, keep the common prompt text at the beginning. Check `X-Eos-Cached-Prompt-Tokens` to see how much work the server reused. Both caches are opt-in and retain prompt state across requests to the same model. Leave them off when separate users need isolated sessions.

- On CPU and CUDA, Mini's `--moe-prefix-cache` reuses the previous prompt and any reply tokens already consumed by the decoder when the token IDs match exactly. It always processes at least the last prompt token. After an edit it learns the common prefix for the next request. Switching adapters, speculative decoding and multiple candidates invalidate the cache.
- For serial Max serving with resident prefill, combine `--recurrent-moe-continuation-cache --recurrent-moe-prefix-cache-mib 256 --recurrent-moe-max-batch 1`. Max reuses complete prefill blocks as the conversation grows. On CUDA it saves a shorter prompt after a second identical request. Only exact retries can reuse a partial block. Max retains the rewind buffers across retries when they fit within the cache budget. For concurrent independent requests, leave continuation caching off and use batching.

For Max on a GPU that fits all the expert banks, try `EOS_RECURRENT_MOE_GRAPH_FORK=1` with the resident profile and Q4 KV cache. Measure a single client first. Then increase `--recurrent-moe-max-batch` with simultaneous clients and compare combined throughput, per-client speed and time to first token. The evidence and semantic adapters require a batch limit of one.

When Mini or Max keeps some CUDA experts in pinned host memory, try caching frequently used experts on the GPU. For example, compare these two Mini runs with the same checkpoint and prompt.

```sh
for slots in 0 16; do
  EOS_CUDA_HOT_EXPERT_SLOTS=$slots eos moe generate --dir "$mini" --backend cuda \
    --uva-layers 2 --expert-format tq3 --prompt "$prompt" --max-tokens 64 --json
done
```

`EOS_CUDA_HOT_EXPERT_SLOTS` defaults to zero. Set it between the number of experts selected per token and the smaller of 1024 or the layer's expert count. The cache uses extra VRAM only for layers with offloaded Q4 or TQ3 banks. Budget the slot count times the packed bytes per expert in each offloaded bank, plus routing metadata. Max also supports down-only offload via `--recurrent-moe-expert-uva-banks`. Compare token IDs, decode time and GPU memory on your workload. Fully resident layers bypass the cache.

To set a memory limit instead, leave the slot count unset and use `EOS_CUDA_HOT_EXPERT_MIB=256`. At startup Eos fits the largest uniform slot count into the smaller of this limit and the GPU space available after loading resident banks. The limit includes tags, ages and route metadata. If the limit cannot hold one top-k route in every spilled layer, loading fails. Set only one control to a nonzero value.

To compare cache policies without a GPU, run `go test -count=1 -v -run TestReplayGeometries ./runtime/moecache`. The replay uses seeded routes and reports estimated bandwidth ceilings. The CUDA graph keeps its own on-device replacement decisions so it can avoid a host round trip.

See [Mini and Max on Colab](scripts/colab/README.md#aether-mini-and-max) for the streaming benchmark, adapter training, checkpoint continuation and paired evaluations.

Send `"stream": true` for live text. Mini holds back partial UTF-8 characters and potential stop strings. For live streams, read `X-Eos-Latency-Ms` and `X-Eos-Tokens-Per-Sec` from the HTTP trailers. Multi-candidate selection and strict JSON wait until the result is ready.

Mini and Max accept the same strict JSON schema subset on `/v1/completions` and `/v1/chat/completions`. Use a named root object, require all properties and set `additionalProperties` to `false`. For example, include these fields in a request.

```json
{
  "model": "mini",
  "prompt": "Is 17 prime? Return a JSON object with a boolean answer.",
  "temperature": 0,
  "max_tokens": 32,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"answer": {"type": "boolean"}},
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  }
}
```

Use greedy decoding with one candidate and no stop strings, tools or suffix. If the token budget expires before the object closes, both endpoints return HTTP 422 before sending partial JSON. Validate the answer separately from its format.

For Max, point `--moe-dir` at the prepared checkpoint directory containing `config.json`. Add `--recurrent-moe-model owner/repo@revision` if the cache lacks source metadata. Missing n-gram rows may require network access. Compare cold and warm runs separately. On CUDA, `--recurrent-moe-expert-uva-banks N` puts N expert banks in pinned host memory. The recurrent report marks teacher-forced scoring as skipped. Its syntax and pattern scores measure generated text. Use `--exec-tasks` only in an isolated environment because it executes generated code.

### Run Glimmer on CUDA or Metal

```sh
go run ./cmd/eos-glimmer generate --model "$glimmer" --prompt-file prompt.txt \
  --kv-bits 4 --prefill-batch 64 --max-ctx 2048 --temp 0 --json
```

On Metal, `--prefill-batch` accepts up to 64 rows. `--kv-bits 4` compresses full-attention keys and values and keeps sliding attention in FP16. Use `--kv-bits 16` for comparison. Set `--max-ctx` to cover the prompt and reply. The Metal engine uses unified memory and does not enforce the CUDA VRAM cap.

On CUDA, batched attention and output projections use NVFP4 weights with BF16 inputs and float32 accumulation. Feed-forward layers keep their FP4 activation kernels.

For a CUDA server with four concurrent requests and a 12 GiB VRAM budget, try

```sh
go run ./cmd/eos-glimmer serve --model "$glimmer" --vram-gb 12 --kv-bits 4 \
  --max-batch 4 --max-ctx 8192 --slot-prefill --prefill-batch 128 --pin-spill-mib 3000
```

For Glimmer 30B on Apple Silicon, set `EOS_KUDA=all` to fuse the
6,656-wide embedding and residual normalization passes with the next
projection's input normalization. The kernel handles prompt tiles,
verification and concurrent decode slots. The final vocabulary readout
keeps its own normalization. The generated Metal module also handles
NVFP4 projections, cache writes, attention, split merging and greedy
token selection. Check `engine.kuda_kv_append`, `engine.kuda_split_merge`
and `engine.kuda_vocab` on `/v1/stats` to see which implementations the
engine selected. These flags describe available kernels. A short prompt
can finish without using split attention.

```sh
EOS_KUDA=all eos-glimmer serve --model "$glimmer" --addr 127.0.0.1:8080 \
  --max-batch 8 --max-ctx 8192 --slot-prefill --kv-bits 16
```

For concurrent prompts with Q4 full-attention KV, keep paging and chunked
prefill enabled.

```sh
EOS_KUDA=all eos-glimmer serve --model "$glimmer" --addr 127.0.0.1:8080 \
  --max-batch 8 --max-ctx 16384 --slot-prefill --kv-bits 4 --prefill-batch 128
```

Kuda FlashAttention reads each row's slot and position for batches above
16 rows. Smaller batches keep the decode kernels. On `/v1/stats`,
`engine.kuda_mixed_flash_rows` counts rows processed by this path, including
prompt-only batches. `interleaved_steps` counts successful steps that contain
both prompt and decode rows. Set `EOS_GLIMMER_METAL_MIXED_FA2=0` to disable
slot FlashAttention. Different reduction orders can change rounding and token
choices.

For one long prompt at a time with Q4 full-attention KV, try

```sh
EOS_KUDA=all EOS_PAGED_KV=0 EOS_CHUNKED_PREFILL=0 EOS_GLIMMER_METAL_Q4_LAST_ROW=1 \
  eos-glimmer serve --model "$glimmer" --addr 127.0.0.1:8080 \
  --max-batch 8 --max-ctx 16384 --slot-prefill --kv-bits 4 --prefill-batch 128
```

This example disables paging and interleaving to use contiguous FlashAttention
prefill. With more than 16 rows in the final tile, `EOS_GLIMMER_METAL_Q4_LAST_ROW=1`
projects just its last row to avoid a separate forward pass. This option requires
tuned Kuda Metal kernels and FlashAttention. It can change rounding and the
generated tokens. Leave it unset for the original batch boundaries.

`--slot-prefill` processes prompt tokens in groups inside each request's KV cache. The server reserves an explicit `--max-ctx` before placing weights. The FP16 example reserves 1,024 positions per slot and the Q4 example reserves 2,048. Both limits include the reply. Larger contexts can move more layers to host memory. With automatic sizing, check `max_full_slots` and `max_batch_slots` at `/v1/stats` to see how much context each request gets. The server falls back to one token at a time when the full-attention cache wraps. Tiled prefill can change rounding and token choices compared with serial prefill.

Both `generate` and `serve` accept `--pin-spill-mib`. It limits how much host RAM CUDA can lock for staged weights. Each pinned layer takes one transfer per pass. Layers above the limit or refused by the driver use ordinary host memory. The default is zero. Compare `pinned_spill_mib` with `spill_mib` to check coverage. For greedy generation with text repeated in the prompt, also try `--speculate`.

CUDA timing counts the first output token in prefill. The server's per-request `eos_stats` starts at admission, excludes queue time and includes time shared with other requests during decode.

Chat returns the answer addressed to the user. Direct answers are the default. To let Glimmer reason before answering, use `generate --reasoning low` or set `"reasoning_effort": "low"` in a chat request. Other levels are `medium`, `high` and `xhigh`. Allow enough output tokens for the whole turn. Token usage includes internal messages, but the response and reasoning-mode JSON token IDs contain only the final answer. A server response with `finish_reason` set to `length` can be empty if the model ran out of tokens before the answer. Use `--chat=false` for raw completions.

For experimental greedy drafting, add `--dflash "$assistant"`. The CPU assistant takes the latest committed target row, the anchor and up to seven mask positions. It reuses the target embedding and language head and ranks candidates with the learned transition scores. The target verifies the block and stops drafting after two rounds without a match. CPU drafting can increase latency and host memory use. Check `spec_proposed`, `spec_accepted` and decode time before enabling it.

### Inspect or run a Mistral checkpoint

```sh
go run ./cmd/eos-mistral --model "$checkpoint" --context 131072 --batch 1 --cache-bytes 2
```

The inspector reads local `params.json` files for Mistral Small 4 and NemoChonk Nano. It estimates primary attention cache bytes and reads the declared tensor payload size when a safetensors index is available. Budget separately for the sparse attention index, recurrent state, scales and workspace. This mode reads metadata only.

Run one greedy text sequence with token IDs from the checkpoint's tokenizer. Eos reads the original Small 4 NVFP4 or NemoChonk Nano MXFP4 safetensors. For example, predict five IDs after token 1 on CUDA.

```sh
go run ./cmd/eos-mistral --model "$checkpoint" --backend cuda \
  --dense-cache-mib 8192 --expert-cache-mib 4096 --tokens 1 --generate 5
```

Use `--backend metal` on a Mac with CGo enabled. The selected GPU runs projections, attention and Nano's recurrent updates. The host handles router selection, nonlinearities and sparse index selection. The decoder starts reading selected expert weights while the GPU works. It computes hits first and sums in router order. The output includes token IDs, winning logits, first-token time, decode throughput and weight traffic. Decode throughput excludes the first token.

The two GPU budgets apply to packed weight payloads. Dense and shared matrices use the first budget. Whole routed experts use the second. A zero budget streams those weights. Leave room for the largest temporary projection, GPU state, activations and driver allocations. The FP32 attention cache grows from at most 128 rows per layer. Its high-water allocation survives a sequence reset. Nano stores an additional index key per position when the requested length exceeds its sparse cutoff. A sparse lookup still needs access to old keys.

For the CPU reference, omit the backend and both budgets. Small 4 also accepts a CPU `--expert-cache-mib` budget that includes shared experts and scratch. This command takes token IDs and returns token IDs. It does not implement chat formatting, image input or speculative drafting.

### 3. Native Streaming Speech Synthesis (`eos speech`)

```bash
eos speech \
  --listen 127.0.0.1:8090 \
  --lm air-q8.mll \
  --codec codec-fp32.safetensors \
  --voice-pack voice.json
```

Full audio guide: [docs/neutts-air-if2112.md](docs/neutts-air-if2112.md).

### Limit CUDA memory for image denoising

```sh
eos denoise-image --tile-size 256 model.mll input.png output.png
eos bench-denoiser --tile-size 256 --width 1920 --height 1080 model.mll frames.rgb
```

Choose a multiple of 16 pixels. Eos processes tiles sequentially in one GPU workspace, then copies the center of each tile into the output. The workspace includes a border for neighboring pixels and extra context for a strength controller. Smaller tiles reduce device memory and repeat more computation along edges. Host memory still holds the full frame.

Compare `device_allocation_bytes` and `p50_ms` with the same command without `--tile-size`. The default uses one full-frame pass.

### 4. Compile & Run `.eos` GPU Programs (`.eos` → `.mll`)

Write a backend-neutral `.eos` source file:

```eos
param token_embedding: f16[V, D] @weight("weights/token_embedding")
param projection: f16[D, E] @weight("weights/projection")

kernel l2_normalize(x: f16[T, E]) -> f16[T, E] {
    return normalize(x)
}

pipeline embed(tokens: i32[T]) -> f16[T, E] {
    let hidden = gather(token_embedding, tokens)
    let projected = @matmul(hidden, projection)
    return l2_normalize(projected)
}
```

Compile, inspect, and execute:

```bash
eos compile embed.eos embed.mll
eos compile --bundle bundle/ embed.eos embed.mll
eos graph --format dot embed.eos > graph.dot
eos kernels --backend webgpu --out kernels/ embed.mll
eos run embed.mll embed
```

Or run built-in demos: `eos demo tiny_embed`, `eos demo tiny_decode`, `eos demo tiny_score`, `eos demo tiny_rerank`, `eos demo tiny_select`.

#### Embed Kuda arithmetic, GELU and normalization in a portable model

Save this pipeline as `residual.eos` and run
`eos compile --kuda-ptx residual.eos residual.mll`.

```eos
pipeline residual(x: f32[T, D], delta: f32[T, D]) -> f32[T, D] {
    let sum = x + delta
    return normalize(sum)
}
```

On NVIDIA devices with compute capability 7.5 or later, Eos loads the
embedded PTX for direct elementwise `+`, `-`, `*`, `/`, `gelu` and three normalization
kernels. The example stores two kernels. In portable pipelines, `normalize`
and `rmsnorm` divide each row by its L2 norm, leaving zero rows unchanged.
`layernorm` subtracts the row mean and divides by `sqrt(variance + 1e-5)`.
It has no learned scale or bias. Kuda accepts rank-2 and rank-3 tensors
for these operations and uses one warp per row. Both `f16` and `f32`
tensors use the existing FP32 computation buffers.

`gelu(x)` uses the tanh approximation. The Kuda kernel evaluates `tanh`
once per element and reuses it in the derivative. Small rounding differences from the CPU and
CUDA implementations are possible. Exact BERT GELU uses a separate kernel.

Each image and its source digest use the existing `.mll` CUDA variant.
Other operations and backends keep their usual paths. The flag rejects
integer tensors in these operations and fails when no kernel qualifies
or when combined with `--offline-*`. Embedded images run independently of
`EOS_KUDA`. Omit `--kuda-ptx` to build the usual source variants.

#### Use Kuda for decoder prefill and training

Set `EOS_KUDA=all` on Linux to use Kuda for FP32 and BF16 residual
additions, BF16 conversion, and the forward and backward passes of
RMSNorm, LayerNorm and tanh GELU on the same NVIDIA devices. Existing decoder
packages work without recompilation.
During dense prefill Eos combines the attention residual with the MLP
normalization, and the MLP residual with the next layer's normalization.
The last layer still normalizes only the last token for the output head.

Weighted RMSNorm uses `x / sqrt(mean(x²) + epsilon)` and an optional
scale. Fused BF16 addition rounds the saved residual to BF16 before
accumulating its squared values in FP32. Training can save the inverse RMS
for the backward pass. At widths 768, 1024, 1536, 2048 and 3072,
BF16 RMSNorm backward keeps each thread's inputs in registers across the
row reduction. Other widths below 4096 use the general Kuda loop.
For widths from 4096 through 16384, Kuda caches the first 4096, 5120,
6144 or 8192 columns, choosing the largest count that fits. Above 16384,
it keeps 7168 columns in registers and 5120 in shared memory. It streams
the remaining columns. The shared cache packs two BF16 inputs per word
and keeps the normalized activation in FP32.

LayerNorm accepts optional scale and bias and
can save the row mean and inverse standard deviation. Both backward
kernels accumulate parameter gradients in FP32. The order of atomic
updates across rows can change the last few bits of those gradients.

To change these kernels, edit `internal/kudamap/maps.kd`, `internal/kudamap/gelu.kd` or
`internal/kudamap/norm.kd`. Run `go generate ./internal/kudamap` with a
self-hosted Kuda compiler that supports `--target=ptx` with lane-local `let`,
`tanh`, `f32` coefficients, `math.bf16_bits`
and `math.bf16_from_bits`. Eos builds and serves with the checked-in images.
Verify them with
`EOS_TEST_KUDA_BIN="$(command -v kuda)" go test -count=1 ./internal/kudamap`.

---

## Architecture & Backends

- **Compiler & IR**: Go-authored tree-sitter grammar (`gotreesitter`) → typed HIR → scheduled LIR → portable `.mll` execution artifacts with late backend lowering (`tile`, `vector_width`, `subgroup`, memory classes — no CUDA-only concepts leak upward).
- **Five GPU Backends**:
  - **CUDA (`sm_80`–`sm_120`)**: Native PTX/NVRTC + cuBLAS, 0-spill resident Qwen4 TQ3 MoE, Gated DeltaNet, sparse Indexed Attention, native DFlash2 block-diffusion drafter (`recurrent_moe_dflash.ptx` + INT8 TC8 VocabHead), Stock MTP, Multi-LoRA, and NeuCodec CUDA kernels.
  - **Apple Silicon Metal 4**: Dual-library concurrent single-command-buffer dispatch, pure-ALU FP16 polynomial TQ3 + `simdgroup_half8x8` tensor-core MoE, native DFlash2 block-diffusion drafter (fused pending context commit + GPU selector projection), GQA-8 Split-K FlashDecoding, multi-TG 1M-context radix Top-K, zero-replay O(1) draft rollback, and fused lazy Stock MTP.
  - **Vulkan 1.1**: Native SPIR-V compute pipelines (Linux & Windows) + portable Q4/Q8 decoder.
  - **WebGPU**: Naga-validated WGSL compute shaders (`GOOS=js GOARCH=wasm`).
  - **DirectML / Host Reference**: Portable host reference fallback for exact differential parity testing.
- **First-Class Quantization & Packaging**: Native TurboQuant (`tq3g128-v1` 3-bit Hadamard experts, `q4`/`q8` KV caches, `q4row` PLE tables), sealed `.mll` weight-carrying artifacts, and consumer bundle directories with a SHA-256-attested `eos-bundle.json` manifest (`docs/consumer-hardware-bundling.md`).

### Go Runtime API

```go
import (
    runtime "m31labs.dev/eos/runtime"
    "m31labs.dev/eos/runtime/backend"
    "m31labs.dev/eos/runtime/backends/cuda"
    "m31labs.dev/eos/runtime/backends/directml"
    "m31labs.dev/eos/runtime/backends/metal"
    "m31labs.dev/eos/runtime/backends/vulkan"
    "m31labs.dev/eos/runtime/backends/webgpu"
)

rt := runtime.New(cuda.New(), metal.New(), vulkan.New(), directml.New(), webgpu.New())

prog, err := rt.LoadFile(ctx, "model.mll",
    runtime.WithWeight("token_embedding", embeddingData),
    runtime.WithWeight("projection", projectionData),
)

result, err := prog.Run(ctx, backend.Request{
    Entry:  "embed",
    Inputs: map[string]any{"tokens": []int32{1, 42, 7}},
})
```

---

## CLI Reference

| Command Group | Commands |
| --- | --- |
| **Serving & Inference** | `eos serve`, `eos generate-lm`, `eos speech`, `eos embed`, `eos rerank`, `eos search-code`, `eos denoise-image`, `eos mcp` |
| **Qwen4 & Packaging** | `eos qwen4 prepare`, `eos qwen4 prepare-mtp`, `eos bundle`, `eos pull`, `eos models`, `eos import-lm`, `eos import-pretrained-bert`, `eos export-mll`, `eos export-hf` |
| **Compiler & Diagnostics** | `eos compile`, `eos graph`, `eos kernels`, `eos inspect`, `eos run`, `eos demo`, `eos doctor`, `eos backends`, `eos version` |
| **Training & Evaluation** | `eos init-model`, `eos train-lm`, `eos train-mlm`, `eos train-embed`, `eos train-embed-fast`, `eos train-corpus`, `eos eval-lm`, `eos eval-code`, `eos eval-retrieval`, `eos eval-retrieval-turboquant` |

For dense causal LM pretraining and supervised fine-tuning, `eos train-lm --device metal` and `--device vulkan` run FP32 dense projections and their gradients through the selected Eos GPU backend. Attention, normalization, the loss and AdamW run on the host. Use a cgo-enabled build on Apple Silicon for Metal or Linux/Windows with a Vulkan compute driver. The JSON report includes the device, matrix dispatch count, session loss-bearing token count and throughput. On Metal and Vulkan it also includes bound matrix dispatches, upload and download bytes, and time spent binding and executing matrix operations. Matrix counters cover the entire run, including validation. CUDA remains the default.

Train on a text corpus and export initial fine-tuning weights with `--out-hf base-hf --quant f32`. For supervised fine-tuning, use the same model dimensions with `--init-hf base-hf --corpus chat.jsonl --mask-prompt` and a new output path. Each ChatML JSONL row supplies a `text` field containing the prompt, the assistant marker and its answer. The shared packer masks the prompt for next-token loss. Metal and Vulkan also share a checkpoint format for weights and AdamW state. Use `--resume-schedule` with the checkpoint sidecar to continue the same schedule and dataset cursor.

---

## Ferrous Wheel (`.fw`) Workflows

Eos uses [Ferrous Wheel](https://github.com/odvcencio/ferrous-wheel) (`.fw`) for native Go workflow, benchmark, packaging, and evaluation scripts rather than Python glue.

```bash
# Live Qwen4 long-context (4K–128K NIAH), multi-turn prefix cache, and MTP parity benchmark
ferrous-wheel run scripts/bench_qwen4_long_context.fw -- --url http://127.0.0.1:8080 --contexts 4k,16k,32k,64k --multi-turn

# Package Qwen4 TQ3 expert banks + binaries + SHA256SUMS for Hugging Face release
ferrous-wheel run scripts/package_qwen4_tq3.fw -- --cache "$PWD/eos-qwen4-cache" --out "$PWD/dist/qwen4-tq3"

# Benchmark native NeuTTS Air streaming speech synthesis
ferrous-wheel run scripts/bench_neutts_air_eos.fw -- --url http://127.0.0.1:8090

# Core Go / CUDA microbenchmarks & sparse-attention scaling
EOS_BENCH_ROOT=$PWD ferrous-wheel run scripts/bench.fw
ferrous-wheel run scripts/bench_sparse_attention.fw
```

See [scripts/README.md](scripts/README.md) for the complete index of all `.fw` workflows.

---

## Documentation

- [docs/qwen4-serving.md](docs/qwen4-serving.md) — Qwen4-35B-A3B 1M-context serving, Stock MTP, Prompt Lookup, TTC, and live benchmarks
- [docs/qwen4-tq3-format.md](docs/qwen4-tq3-format.md) — Binary specification for 3-bit TurboQuant (`tq3g128-v1`) routed expert banks
- [docs/neutts-air-if2112.md](docs/neutts-air-if2112.md) — Native NeuTTS Air + NeuCodec speech synthesis guide
- [docs/consumer-hardware-bundling.md](docs/consumer-hardware-bundling.md) — consumer bundle packaging (`eos bundle pack`) and distribution
- [docs/inspection.md](docs/inspection.md) — Compiler inspection bundles, JSON/DOT graph surfaces, and kernel extraction
- [docs/benchmarks.md](docs/benchmarks.md) — Benchmark methodology and embedder scoreboards
- [scripts/README.md](scripts/README.md) — Ferrous Wheel (`.fw`) workflow index

---

## Testing & Verification

```bash
# Public no-cgo test suite (compiler, artifact format, CLI, policy gates, host runtime)
CGO_ENABLED=0 go test . ./artifact/eos ./cmd/eos ./compiler ./models ./runtime ./runtime/backend ./runtime/backends/... ./syntax

# Cross-platform compiled GPU plan parity (requires cgo + CUDA/Metal/Vulkan driver)
go test ./runtime/backends -run TestCrossPlatformCompiledGPUPlan -v

# Native CUDA Qwen4 tests (Linux + NVIDIA GPU)
EOS_TEST_QWEN4_CUDA=1 go test -count=1 -run 'TestQwen4' ./runtime/backends/cuda

# Native Metal 4 Qwen4 parity & profile tests (macOS Apple Silicon)
go test -v -count=1 -run 'TestQwen4Metal' ./runtime/backends/metal
```

## License

Eos is open source under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
