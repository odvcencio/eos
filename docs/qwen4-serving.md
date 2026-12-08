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

- `--qwen4-dflash-format`: `bf16` (default; `relDiff=2.0568e-05` CUDA), `q4mlp` (group-64 Q4 FC+MLP with BF16 attention/convs), `q4` (INT8 TC8 Q4 backbone), `nvfp4mlp`, or `nvfp4` (Blackwell `sm_120a` FP4 tensor core backbone).
- `--qwen4-dflash-vocab-limit N`: optional shortlisted draft-head vocabulary size (`0` keeps full `248,320` rows; e.g. `65536` reduces `q4`/`q4mlp` round latency to **`0.91–0.93 ms/round`**).
- `--qwen4-dflash-prompt-lookup` (`true` by default when DFlash2 is enabled): bypasses DFlash2 neural drafting at `0 ms` whenever `>= 4` trailing tokens match prompt/output history.
- `--qwen4-dflash-tree off|auto|1fork` (`off` by default): enables 1-fork / 2-branch confidence-triggered speculative tree verification across shadow DeltaNet & sparse/sliding KV banks.
- `--qwen4-batch-dflash`: enables round-robin DFlash2 speculation across concurrent active continuous-batching scheduler requests.
- `--qwen4-shared-format bf16|q4|nvfp4` (`bf16` by default): selects the resident shared-expert weight format on GPU (`nvfp4` targets Blackwell `sm_120a` tensor cores).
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

## Test-Time Compute (TTC) & Multi-LoRA Aliases

Model aliases in `/v1/chat/completions` automatically select reasoning and search budgets:

- `qwen4-35b-a3b`: default profile (configurable via `--qwen4-default-ttc`)
- `qwen4-35b-a3b-off`: direct non-thinking response
- `qwen4-35b-a3b-auto`: adaptive entropy-triggered TTC — stays single-stream (`0` clones) on easy prompts and forks parallel D2D branches only when token entropy exceeds `--qwen4-adaptive-entropy` (default `1.15` nats)
- `qwen4-35b-a3b-think` / `qwen4-35b-a3b-max`: extended reasoning and parallel tree search (`B=8`)
- `qwen4-35b-a3b@<adapter>`: per-request 5.31 MiB BF16 multi-LoRA specialist hot-swapping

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

- All `198` CUDA kernel entry points across `delta_net_prefill_sm80.ptx`, `resident_prefill_sm80.ptx`, `qwen4_dflash_sm80.ptx`, `routed_q4.ptx` (`sm_120`), and `qwen4_nvfp4_sm120.ptx` (`sm_120a`) audit cleanly with `ptxas -v` at **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
- **Blackwell `sm_120a` & Resident Target Kernel Upgrades**:
  - Native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` NVFP4 (`TestQwen4CUDANVFP4MMAExactParity`: `maxAbs=0.000e+00` up to `32x128`, `maxRel=1.381e-04` at `2048x2048`), multi-mode shared expert (`bf16` / `q4` / `nvfp4`, `TestQwen4CUDASharedExpertModesParity` `maxDiff <= 8.619e-05`), and fused TQ3 Gate+Up+SwiGLU+Rotate (`TestQwen4CUDATQ3FusedGateUpBench`: `97.5 us` fused vs `98.6 us` split, `maxDiff=0.000e+00`).
  - Zero-copy shadow-bank DeltaNet speculative verify (`TestQwen4CUDAShadowPingPongVerifyN8`: `n=6` full accept + `n=8` partial rollback, 100% bit-exact), `64 MiB` hot PLE/embedding GPU cache default when `ResidentPrefill` is enabled, and `B=2..16` batch parity (`TestQwen4CUDABatchParity`, `maxDiff=0`).
- **Native CUDA + Metal 4 DFlash2** (`--qwen4-dflash-format bf16|q4mlp|q4|nvfp4|nvfp4mlp`, `--qwen4-dflash-adaptive auto|true|false`, `--qwen4-dflash-tree off|auto|1fork`, `--qwen4-dflash-vocab-limit`, `--qwen4-dflash-prompt-lookup`):
  - **2-slice `sm_80+` BF16**, **INT8 TC8 Q4**, and **Blackwell `sm_120a` NVFP4** tensor-core GEMMs, fused `conv_res_rmsnorm`, on-GPU RoPE + block fill, 4-warp Split-K ring attention with `ringCap = SlidingWindow + 8` guard slots, **Overlapped Layer-35 Tap-Commit** (`commitStream` fork/join; `TestQwen4CUDADFlash2OverlapCommitParity` full-accept 100% bit-exact), **Pinned-UVA On-GPU Top-16 Candidate Selector**, **0 ms Prompt-Lookup Bypass** (`>= 4` matching tokens), **1-Fork / 2-Branch Speculative Tree Verify** (`TestQwen4CUDATreeVerify1ForkParity`), and **Continuous Batching × DFlash2** (`--qwen4-batch-dflash`).
  - Measured on `chi-1` RTX 5070 Ti (idle GPU: `13,103 MiB` free of `16,303 MiB`, `3%` util; real RadixArk 395M DFlash2 checkpoint, `TestQwen4CUDARealDFlash2VsCPU` + `TestQwen4CUDARealDFlash2Modes`):
    - `bf16` + Graph (`248,320` vocab + TopK16-TC8 + GPU SelectorProj): `relDiff=2.0568e-05`, **`4.07 ms/round`** (`block=6`) / **`3.22 ms/round`** (`block=8`)
    - `q4mlp` + Graph (`block=6`/`block=8`): `relDiff=5.0392e-03`, `cos=0.999987`, **`1.72 ms/round`** / **`1.71 ms/round`**; UVA GPUSelector (`block=8`): `full248K=1.21 ms/round`, **`short65K=0.93 ms/round`**
    - `q4` + Graph (`block=6`/`block=8`): `relDiff=3.8524e-03`, `cos=0.999993`, **`1.14 ms/round`** / **`1.61 ms/round`**; UVA GPUSelector (`block=8`): `full248K=1.20 ms/round`, **`short65K=0.91 ms/round`**
    - `nvfp4mlp` + Graph (`block=6`/`block=8`): `relDiff=4.3883e-03`, `cos=0.999991`, **`2.26 ms/round`** / **`2.26 ms/round`**; UVA GPUSelector (`block=8`): `full248K=2.83 ms/round`, `short65K=2.01 ms/round`
    - `nvfp4` + Graph (`block=6`/`block=8`): `relDiff=4.0381e-02`, `cos=0.999184`, **`2.14 ms/round`** / **`2.13 ms/round`**; UVA GPUSelector (`block=8`): `full248K=2.21 ms/round`, `short65K=1.43 ms/round`
- All `44` Metal 4 kernels in `runtime/backends/metal/qwen4_resident_moe.metal` are referenced and parameter-mirrored in `runtime/backends/metal/*.go` (static Linux audit; live macOS compilation/benchmarking requires macOS).
- **40-Layer Qwen4-35B-A3B Production-Shape Target Decode & Verify Profile** (`TestQwen4SpeculativeVerifyProfile`, synthetic TQ3-log8 + Q4 weights, `vocab=248,320` fused `vocab_greedy_tc8` for `n >= 2`, `past=512`, CUDA-graphed median of 15 replays on `chi-1` RTX 5070 Ti even with `81%` background GPU load):

| Batch `n` | `bf16` 40L | `bf16_tc8` 40L | `q4` 40L | `nvfp4` 40L | `tq3_40` | `vocab` | `shared40` (`bf16`/`q4`/`nvfp4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (decode) | **`3.33 ms`** | `3.33 ms` | `3.68 ms` | `3.57 ms` | `1.02 ms` | `0.36 ms` | `0.19` / `0.54` / `0.43 ms` |
| `2` (`MTP-1` verify) | **`4.94 ms`** | `5.12 ms` | `5.01 ms` | `5.09 ms` | `1.94 ms` | `0.49 ms` | `0.30` / `0.37` / `0.45 ms` |
| `4` (`blk=4` verify) | `7.59 ms` | `7.69 ms` | **`7.57 ms`** | `7.65 ms` | `4.09 ms` | `0.50 ms` | `0.39` / `0.38` / `0.45 ms` |
| `6` (`blk=6` verify) | `10.41 ms` | `10.41 ms` | **`10.28 ms`** | `10.36 ms` | `6.56 ms` | `0.51 ms` | `0.51` / `0.38` / `0.46 ms` |
| `8` (`blk=8` verify) | `11.95 ms` | `11.92 ms` | **`11.78 ms`** | `11.86 ms` | `7.83 ms` | `0.51 ms` | `0.55` / `0.38` / `0.46 ms` |

- `TestQwen4ProductionProfile` prefill (`tokens=512`, `groups=354`, synthetic TQ3-log8): `131.90 ms` (`3,881.7 tok/s`).

## Reproducible Long-Context & MTP Benchmark (Ferrous Wheel)

```bash
ferrous-wheel run scripts/bench_qwen4_long_context.fw -- \
  --url http://127.0.0.1:8080 \
  --contexts 4k,16k,32k,64k \
  --multi-turn \
  --max-tokens 200
```
