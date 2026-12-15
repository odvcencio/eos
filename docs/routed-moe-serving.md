# Routed MoE Serving in EOS

EOS serves generalized routed mixture-of-experts (MoE) checkpoints with
looped attention through one checkpoint-agnostic path:

- `internal/moecheckpoint` opens, plans, and prepares checkpoints.
- `eosruntime.LoopedMoEDecoder` runs the decoder (the `eos` alias used by
  the CLI code for `m31labs.dev/eos/runtime`): config parsing and geometry
  live in `runtime/looped_moe_config.go`, and the CPU/decoder operators
  (including softcapped SwiGLU) live in `runtime/looped_moe_ops.go`.
- `cmd/eos/moe_cli.go` implements the CLI surface:
  `eos moe plan|prepare|generate`, also spelled `eos routed-lm`.

There are zero model-specific branches in internal packages: internal code
branches only on parsed config fields, tensor names/layouts, and requested
formats, never on a model name or revision. In particular, `TensorPrefix`
is auto-detected from the checkpoint's own tensor names when not given
explicitly. Any checkpoint whose `config.json` parses as a looped MoE text
config and whose expert tensors use a supported mattress layout can be
prepared and served the same way.

## Architecture

### Checkpoint source (`internal/moecheckpoint`)

`Source` (from `moecheckpoint.Open` or `moecheckpoint.OpenLocal`) holds the
parsed `LoopedMoEConfig`, the safetensors shard index, and the tensor
prefix. `Source.TensorPrefix()` auto-detects the prefix from the tensor
names present in the shard index when it is not given explicitly; there is
no model-name lookup table behind the detection.

`Prepare` and `PlanPrepare` work in two phases:

1. Dense (non-expert) tensors are copied out of the shard files into
   per-tensor cache files.
2. Routed expert "mattresses" are dequantized and repacked into per-layer
   banks in the cache directory:
   `layer-%02d-gate-up.<format>` and `layer-%02d-down.<format>`.

Supported source expert encodings are dequantized during packing in a
config-driven way (no per-model branches): float tensors, MXFP8
(block-scaled E4M3 with U8 scales), and NVFP4 (packed E2M1 codes with E4M3
scales, a per-tensor `amax`, and an optional
`*_outer_scale_denominator` tensor; the denominator defaults to 448 when
absent). Gate-up mattresses stored interleaved are deinterleaved so the
packed bank layout is always gate rows followed by up rows.

`PreparePlan` reports `download_bytes`, `retained_bytes`,
`peak_staging_bytes`, `estimated_vram_bytes`, and `remaining_ranges` for a
given set of expert formats, without writing anything.

Prepared banks are consumed through two readers:

- `Source.ExpertBanks(packing)` returns an `ExpertBankReader` serving
  whole layer banks (used by the CUDA resident path).
- `Source.ExpertPages(packing, inMemory)` returns a `PackedExpertReader`
  serving individual expert pages (used by the CPU path).

### Decoder (`LoopedMoEDecoder`)

`eos.NewLoopedMoEDecoder(cfg, source.Read, experts, opts)` loads dense
weights (embeddings, attention and MLP projections, norms, router,
attention-residual queries) and evaluates tokens through `Prefill` /
`DecodeStep`, keeping per-layer KV and convolution state in
`LoopedMoEState`.

Looping is config-driven: layers in `[loop_start, loop_end)` may execute
`loop_num_passes` times per token, reusing the same physical weights with
separate logical cache slots. When passes exceed 1, per-layer gate
controllers and cross-pass queries are loaded as well. Layers are full
attention by default; layers listed in `local_layer_ids` (or with a
sliding layer type) use the sliding-attention geometry. Neither case
needs CLI changes.

Geometry and caps come from `runtime/looped_moe_config.go`
(`LoopedMoEConfig`, including `mlp_gate_softcap` / `mlp_up_softcap` and
`unpadded_vocab_size`); the host operators are in
`runtime/looped_moe_ops.go`. Softcapped SwiGLU is implemented in both the
CPU kernel (`softcappedSwiGLU` in `runtime/looped_moe_ops.go`) and the CUDA
kernel, with the same config-driven gate/up softcaps on both paths, so
CPU and CUDA expert evaluation share activation semantics.

Expert evaluation is delegated to a `ResidentExpertExecutor`:

- CPU: `eos.NewHostRoutedTQ3` evaluates TQ3 expert pages on the host.
- CUDA: resident experts upload packed banks once and evaluate on device.

### Expert packing formats

| Format | Bank suffix | Notes |
| --- | --- | --- |
| `tq3` | `tq3g128-v1` | TurboQuant 3-bit codes, group size 128 |
| `q4` | `q4g64` | 4-bit codes, group size 64 |

TQ3 row norms come in two widths, selected with `--tq3-norm-bytes`:

- `4` (or `0` for auto): four-byte float norms per group.
- `1`: one-byte log8 norms. Each group norm is stored as a single byte
  indexing a log2-spaced table (`round(log2(norm) * 8) + 129`, clamped),
  which cuts per-group norm storage from four bytes to one and is the
  default for the CPU path here. The CUDA resident loader can also choose the
  compact form automatically when the full banks do not fit in free VRAM.

### CUDA resident experts and UVA spill

With `--backend cuda` (or `auto` when it succeeds),
`cuda.NewResidentExpertsWithUVALayers` uploads every packed expert bank
to the device once. `--uva-layers` controls pinned-host zero-copy (UVA)
spill of trailing layers instead of device memory:

- empty (default): no spill, everything resident on device;
- `auto` (or a negative count): spill only the deficit needed to fit,
  keeping a reserve of free VRAM when possible;
- a positive count `N`: place the bank pairs of the last `N` layers in
  UVA memory;
- a comma-separated list: its length is used as the trailing count.

When the dense format is `q4` on CUDA, the decoder uses a resident Q4
unpadded vocab head (`VocabHead` option, closed with the executor at
exit): the unembedding is quantized to Q4 at the config's unpadded vocab
size and loaded with `LoadQ4VocabHead`, so logits are also computed on
device with no padded-vocab rows. With `f32` dense weights the host
unembedding path is used instead. The CLI reports `vram_stats` on CUDA
runs, including device name, resident expert bytes, resident vocab-head
bytes, and total device buffer bytes from `Stats()`.

CUDA resident experts require Linux on amd64 or arm64; elsewhere the stub
backend returns an error and `--backend auto` falls back to CPU.

## CLI usage

Common checkpoint flags (all subcommands):

| Flag | Meaning |
| --- | --- |
| `--model owner/repo[@rev]` | Remote checkpoint, optionally pinned to a revision |
| `--revision <rev>` | Revision override |
| `--base-url <url>` | File base URL instead of the model host |
| `--dir <path>` | Local checkpoint directory or download cache directory |
| `--local` | Treat `--dir` (or `--model`) as a local directory |
| `--tensor-prefix <prefix>` | Explicit tensor prefix; otherwise inferred |

### Plan

```sh
eos moe plan --model owner/repo@some-revision --expert-formats tq3,q4
eos moe plan --local --dir /path/to/checkpoint --expert-formats tq3 --json
```

Prints download, retained, peak staging, and estimated VRAM byte counts.
With `--json` the same fields are emitted as a JSON object (also under a
nested `plan` key). `--dense-only` restricts the estimate to non-expert
tensors.

### Prepare

```sh
eos moe prepare --model owner/repo@some-revision \
  --dir ~/.cache/eos/moe/some-checkpoint \
  --expert-formats tq3 --stream-ranges=true
eos moe prepare --local --dir /path/to/checkpoint --json
```

Downloads (or locally copies) dense tensors and packs expert banks.
Progress goes to stderr; the summary reports `dir`, `downloaded_bytes`,
and `expert_formats`. Prepare is idempotent: already-packed formats are
skipped, so re-running after a partial failure resumes where it left off.

### Generate

```sh
# CUDA with resident TQ3 experts and a Q4 resident vocab head
eos moe generate --dir ~/.cache/eos/moe/some-checkpoint \
  --backend cuda --device 0 --expert-format tq3 \
  --tq3-norm-bytes 1 --dense-format q4 \
  --prompt "The capital of France is" --max-tokens 64 --json

# Auto backend (CUDA when available, CPU otherwise), UVA spill on demand
eos moe generate --model owner/repo@some-revision \
  --backend auto --expert-format tq3 --uva-layers auto \
  --prompt "Once upon a time" --max-tokens 32 --json

# CPU diagnostic with explicit token ids (no tokenizer needed)
eos moe generate --local --dir /path/to/checkpoint \
  --backend cpu --expert-format tq3 \
  --tokens 1,2,3 --max-tokens 2 --json
```

`--prompt` is tokenized with the checkpoint tokenizer
(`Source.Tokenizer()`); `--tokens` accepts comma-separated token ids
directly and takes precedence when both are given.

Backend notes:

- `--backend auto|cuda|cpu`: `auto` tries CUDA resident experts first and
  falls back to CPU with a stderr note. `cuda` fails hard when no device
  or banks are available.
- `--expert-format tq3|q4`: CPU serving currently supports `tq3` only
  (`q4` experts require the CUDA backend and produce a clear error on
  CPU).
- `--dense-format q4|f32` (default `q4`): format for large dense
  matrices. On CUDA, `q4` also enables the resident vocab head.
- `--tq3-norm-bytes 0|1|4`: TQ3 norm width (auto, one-byte log8, or
  four-byte). The defaults assume prepared banks already exist; run
  `eos moe prepare` first. Missing banks produce an error saying so.

With `--json`, generate prints a report containing `backend`,
`requested_backend`, `expert_format`, `dense_format`, `tq3_norm_bytes`,
`expert_bytes`, `prompt_tokens`, `generated_tokens`,
`prompt_token_ids`, `generated_token_ids`, decoded `text`, and timings
`load_ms`, `prefill_ms`, `decode_ms`, and `tokens_per_sec` (generated
tokens over prefill-plus-decode wall time). CUDA runs additionally carry
`vram_stats`. Without `--json`, the decoded text goes to stdout and the
timing summary to stderr.

Generation is greedy: prefill the prompt, then repeatedly take the
argmax token, stopping at the config end token or `--max-tokens`. This
matches `LoopedMoEDecoder.GenerateGreedy` semantics while exposing the
prefill/decode split for measurement.

## Local synthetic checkpoints

`--local` serves a directory containing `config.json`, one or more
`.safetensors` shards, and optionally `tokenizer.json`. This is the mode
exercised by `TestMoECLIPlanPrepareGenerateCPU` in
`cmd/eos/moe_cli_test.go`, which builds a tiny looped-MoE checkpoint
(NVFP4 experts with an outer-scale denominator on one layer, MXFP8
experts on the next) and drives `plan`, `prepare`, and CPU `generate`
end to end.

## Live Google Colab Tesla T4 verification

The measurements in this section are the verified live end-to-end proof
recorded in `runs/find-distill-r2/routed-moe-colab-proof.json`. They were
collected on a Google Colab Tesla T4 with 15 GiB VRAM (15,360 MiB)
serving `thinkingmachines/Inkling-2-Mini-Base@b733a3f3232b24bf3f8015d80ca16705d972d40a`
(26.4B total / ~3.4B active parameters, 24 physical -> 48 logical looped
layers, 8-of-128 experts) through the generalized path above
(`internal/moecheckpoint`, `eosruntime.LoopedMoEDecoder`,
`runtime/looped_moe_config.go`, `runtime/looped_moe_ops.go`, and
`cmd/eos/moe_cli.go`), with no model-specific handling.

### Prepare: download, pack, and cached re-plan

The first prepare run downloaded and packed all 24 layers plus 694 dense
tensors in `2289.69s`:

```sh
eos moe prepare --expert-formats tq3 --stream-ranges
```

Subsequent cached `plan`/`prepare` runs against the populated cache
downloaded `0` bytes (`download_bytes: 0`, `downloaded_bytes: 0`,
`remaining_ranges: 0`), confirming the streamed prepare is resumable and
idempotent.

### Generate on CUDA: VRAM, timings, and output

```sh
eos moe generate --backend cuda --expert-format tq3 --tq3-norm-bytes 1 --dense-format q4 --prompt "The Go programming language is designed for" --max-tokens 20
```

Peak `nvidia-smi` GPU VRAM was **`9,381 MiB` (`9.161 GiB`)** out of
`15,360 MiB` — the `< 20 GB` target satisfied with ~6 GB headroom on the
T4. The resident CUDA breakdown reported by `vram_stats` was:

| Metric | Value |
| --- | --- |
| `resident_expert_bytes` | `9,364,045,824` bytes (`8.721 GiB`) |
| `startup_expert_bytes_uploaded` | `9,364,045,824` bytes (== `resident_expert_bytes`) |
| `expert_bytes_uploaded` (during decoding) | `0` |
| `resident_vocab_head_bytes` | `259,275,168` bytes (`0.241 GiB`) |
| `total_device_buffer_bytes` | `1,056,336` bytes (`0.001 GiB`) |
| `expert_batches` | `1,248` |
| `expert_evaluations` | `9,984` |
| `tq3_norm_bytes` | `1` |

In words: all packed `tq3g128-v1` expert banks (with 1-byte log8 TQ3
norms) were uploaded once at startup and never re-uploaded during
decoding (`expert_bytes_uploaded = 0`), alongside the resident Q4
unpadded vocab head, for a total device footprint well under the T4's
15 GiB.

Timing and output for the 20-token greedy generation:

| Metric | Value |
| --- | --- |
| `load_ms` | `85,592.74 ms` |
| `prefill_ms` | `1,666.89 ms` (`7` prompt tokens) |
| `decode_ms` | `5,546.39 ms` (`20` generated tokens, `2.77 tokens/sec`) |

The coherent continuation text was:
`" simplicity, efficiency, and ease of use. One of the key features that make Go stand out is"`

### Synthetic kernel parity check

On the small synthetic TQ3 fixture, CPU (`tq3`, `dense=f32`) and CUDA
(`tq3`, `dense=f32`) generated identical 4-token greedy output
`[45, 28, 51, 53]`, so the CPU and CUDA TQ3/softcapped-SwiGLU paths agree
exactly. Honest caveat: that small randomly initialized 6-layer synthetic
TQ3 fixture did not match the unquantized FP32 `transformers` argmax
`[32, 3, 31, 34]` — the parity claim is CPU-vs-CUDA EOS kernel agreement,
not agreement with unquantized FP32 on the random fixture.

### Teardown status

The Google Colab Tesla T4 session was stopped after collecting this proof
in `runs/find-distill-r2/routed-moe-colab-proof.json`; no Colab GPU
session remains running for this verification.
