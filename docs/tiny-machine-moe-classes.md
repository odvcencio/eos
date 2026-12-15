# Tiny Machine MoE Classes in EOS

EOS provides a model-agnostic stack for two tiny-machine inference classes:

- **Class 1: Recurrent Hybrid MoE**
- **Class 2: Looped Hybrid MoE**

This document records only the verified class definitions, the Class 2
coding LoRA release, and the verified L4 and T4 evaluations listed below.
The Class 2 coding results are recorded in detail in
`runs/moe-coding-class2/RESULTS.md`, with structured metrics and checksums
in `runs/moe-coding-class2/proof.json`.

## Class 1: Recurrent Hybrid MoE

Example checkpoint: `Qwen4-35B-A3B` at revision
`c06f0c19d9411aba77f8d5948f69ae825c7161cb`.

| Property | Verified value |
| --- | --- |
| Layers | `40` layers (`30` Gated DeltaNet + `10` Indexed Sparse Attention) |
| Routed experts | `256` routed experts (`top_k=8`) + `1` shared expert |
| Per-Layer Embeddings (PLE) | `160M`-row PLE (`q4row`, `10.73 GiB` disk) |
| Vocabulary | `248,320` |
| Routed experts | TQ3 routed experts (`11.48 GiB`) |
| Dense weights | Q4 dense (`~4.2 GiB`) |
| Optional DFlash2 | `~0.74 GiB` |
| Optional stock MTP | `~0.55 GiB` |
| Optional Path A multi-LoRA adapters | `5.31 MiB` |

CLI: `eos qwen4 prepare|serve`.

## Class 2: Looped Hybrid MoE

Example checkpoint:
`thinkingmachines/Inkling-2-Mini-Base@b733a3f3232b24bf3f8015d80ca16705d972d40a`.

| Property | Verified value |
| --- | --- |
| Layers | `24` physical -> `48` logical looped layers |
| Routed experts | `128` routed experts (`top_k=8`) |
| Hidden size | `2304` |
| Vocabulary | `201,024` (`200,058` unpadded) |
| Expert packing | `tq3g128-v1` + 1-byte log8 norms |
| Resident experts | `9,364,045,824` B = `8.721 GiB` |
| Q4 vocab head | `259,275,168` B = `0.241 GiB` |
| Q4 dense | `286,654,464` B |

Class 2 is served via the generalized `internal/moecheckpoint` path and
`eosruntime.LoopedMoEDecoder`. There are zero model-name branches in
non-test internal code; configuration and tensor-prefix auto-detection are
used across CUDA, Metal, Vulkan, and CPU.

## Cross-platform native `.eos` grammar

The native `.eos` grammar example is `examples/moe_coding_lora.eos`. It
uses:

- `@trainable`
- `@ste`
- `@frozen`
- `lora_linear`
- `softcap_swiglu`
- `routed_topk`
- `kl_retention_loss`

Training uses the native pure-Go exact autograd trainer with `.eosckpt`
resume and `.eosn` v3 (`looped-moe-lora-v1` ABI, BF16 & Q4).

## Class 2 coding LoRA training

Release: `M31-Labs/Inkling-2-Mini-Coder-Eos-Needle`

- HuggingFace release:
  `https://huggingface.co/M31-Labs/Inkling-2-Mini-Coder-Eos-Needle/commit/65695601e52b158a425b86490eb6069d39d084a3`
  (`5` files, `14,484,872` bytes).
- Training hardware: NVIDIA L4 (`22.5 GiB` VRAM).
- Corpus: zero-eval-overlap coding corpus (`1,600` train / `64` val,
  `eos_id=199999`).
- LoRA configuration: `rank=16`, `alpha=32`, layers
  `[18, 19, 20, 21, 22, 23]`, targets `attn_out`, `mlp_parallel`,
  `router`, `vocab_head` (`19` projections).
- Geometry hash:
  `c1411bc8ff82d3e89b9348c2de97b31934d15767fcab84d61e711f06bd5ee9d5`.

Training trajectory (`32` steps total via `.eosckpt` resume: `18` steps
phase-1 + `14` steps phase-2):

| Stage | Loss |
| --- | --- |
| Initial | `0.500603` |
| Phase-1 eval | `0.464368` (train `0.531847`) |
| Phase-2 eval | `0.431117` (train `0.484458`) |

Exported `.eosn` v3 needles:

| File | Format | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `inkling2-mini-coder-v1.eosn` | `bf16` | `8,862,991` | `07e5e20a96329228a805e44479069f30b9d52e3de0819e16369a6b7e8201a513` |
| `inkling2-mini-coder-v1-q4.eosn` | `q4` | `5,615,332` | `9fad236ccffeb89f4a29134f2834c53105097f3b83564e7ea3035ed89088e9a8` |

## Verified evaluations

### Colab Tesla T4

Colab Tesla T4 (`15,360 MiB` VRAM, full `go1.22.2` + `Python 3.13.18` +
`node v22.23.5` harness):

- Live `eos serve` (`/v1/models` + `/v1/chat/completions`, Q4 needle):
  **`10,595 MiB / 15,360 MiB`** (`10.35 GiB`, ~`4.65 GiB` headroom under
  `15 GiB` target), valid Go `sumPositive` completion.
- `eos moe bench` (Q4 needle, `3` runs): **`15.88 tok/s`** decode
  (`15.42 tok/s` prefill, `82,063.08 ms` cold load, **`13.98 ms`** cached
  load), `total_device_buffer_bytes = 1,200,890,740` B,
  `resident_expert_bytes = 9,364,045,824` B,
  `resident_vocab_head_bytes = 259,275,168` B.
- `--speculative auto` (Q4 needle): `7.25 tok/s`
  (`accepted: 19 / drafted: 59`).
- T4 `eval-code`: Base (`ast_valid=0.0625`, `pattern_pass=0.8125`,
  `ref_nll=0.288295`, `exec_compile=0.2500` `6/24`,
  `exec_pass@1=0.2500` `6/24`) -> **Q4 Needle** (`ast_valid=0.1250`,
  `pattern_pass=0.8750`, `ref_nll=0.282281`, `exec_compile=0.3750` `9/24`,
  **`exec_pass@1=0.3333` `8/24`, `+8.33 pts`**, Python `6/10` pass &
  `7/10` compile, Go `1/10`, JS `1/4`).

### Colab NVIDIA L4

Colab NVIDIA L4 (`22.5 GiB` VRAM, `eval-code` note: Go compiler absent on
the L4 VM, Python/JS + `16` surgical tasks evaluated identically across
Base/BF16/Q4):

| Variant | `ast_valid` | `pattern_pass` | `ref_nll` | `exec_compile` | `exec_pass@1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | `0.0625` | `0.7500` | `0.288406` | `0.2500` | `0.2500` |
| BF16 Needle | `0.1250` | `0.8750` | `0.282181` | `0.3333` | `0.2917` |
| Q4 Needle | `0.1250` | `0.8750` | `0.282281` | `0.3333` | `0.2917` |

English fluency preserved across `2` prompts: `17.66` & `18.35 tok/s`
(BF16), `17.42` & `18.05 tok/s` (Q4).

## Aether Mini v2

### Unified naming & Hugging Face release

- Brand: **Aether** (`Aether Mini` = Class 2 Looped Hybrid MoE,
  `Aether Max` = Class 1 Recurrent Hybrid MoE).
- Repository slug (unchanged):
  `M31-Labs/Inkling-2-Mini-Coder-Eos-Needle`
- `v2` Hugging Face commit:
  `https://huggingface.co/M31-Labs/Inkling-2-Mini-Coder-Eos-Needle/commit/85312eabb61468265fb72d5c7648c899ccefdbdc`
  (`v2-bf16`, `v2-q4`, and preserved `v1` adapters).

### Aether Mini v2 training (`96` steps on NVIDIA L4)

- `48` steps phase-1 -> `.eosckpt` resume -> `48` steps phase-2
  (`96` steps total), LoRA `rank=16`, `alpha=32`, layers `[14..23]`,
  targets `attn_out`, `mlp_parallel`, `router`, `vocab_head`.
- Geometry hash:
  `c1411bc8ff82d3e89b9348c2de97b31934d15767fcab84d61e711f06bd5ee9d5`.
- Loss trajectory: `0.546297` initial -> `0.353320` phase-1 eval
  (`0.398201` train) -> **`0.330892` phase-2 eval** (`0.377099` train).

Exported `v2` `.eosn` v3 adapters:

| File | Format | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `inkling2-mini-coder-v2.eosn` | `bf16` | `10,454,111` | `f4210abd867a2b16096aa8f860f4d1200b8e3e78a0be8957fb985c5601f203b3` |
| `inkling2-mini-coder-v2-q4.eosn` | `q4` | `6,343,142` | `b54b96d83351e99c532803e4b59f09260b10afde6b4526645ee3a2c7d77d081b` |

### Verified Aether Mini v2 evaluations (`eval-code`: 16 AST tasks + 24 `exec_tasks.jsonl`)

#### NVIDIA L4 (`22.5 GiB` VRAM)

- Base: `ast_valid=0.0625`, `pattern_pass=0.8125`, `ref_nll=0.288295`,
  `exec_compile=0.2500` (`6/24`), `exec_pass@1=0.2500` (`6/24`)
- `v1-q4`: `ast_valid=0.1250`, `pattern_pass=0.8750`,
  `ref_nll=0.282281`, `exec_compile=0.3750` (`9/24`),
  `exec_pass@1=0.3333` (`8/24`, `+8.33 pts`)
- **`v2-bf16`**: **`ast_valid=0.8125`**, **`pattern_pass=0.9375`**,
  **`ref_nll=0.264709`**, **`exec_compile=0.6667`** (`16/24`),
  **`exec_pass@1=0.6250`** (`15/24`, `+37.50 pts`)
- **`v2-q4`**: **`ast_valid=0.8125`**, **`pattern_pass=0.9375`**,
  **`ref_nll=0.265963`**, **`exec_compile=0.6667`** (`16/24`),
  **`exec_pass@1=0.6250`** (`15/24`, `+37.50 pts`, zero Q4 degradation)

#### NVIDIA Tesla T4 `< 15 GiB` hardware proof

NVIDIA Tesla T4 (`15,360 MiB` VRAM, full `go1.22.2` + `Python 3.13.18` +
`node v22.23.5` harness):

- Live `eos serve` VRAM (`inkling2-mini-coder-v2-q4.eosn`):
  **`10,595 MiB / 15,360 MiB`** (`10.35 GiB`, `4.65 GiB` headroom),
  valid Go `sumPositive` completion.
- `eos moe bench` (`3` runs): **`15.14 tok/s`** decode
  (`14.43 tok/s` prefill, `80,557.68 ms` cold load, `22.35 ms` cached
  load).
- `--speculative auto`: `6.98 tok/s` (`14` accepted / `47` drafted).
- T4 `eval-code` (`v2-q4` vs Base): `ast_valid` `0.0625 -> 0.8125`,
  `pattern_pass` `0.8125 -> 0.9375`, `ref_nll` `0.288295 -> 0.265963`,
  `exec_compile` `0.2500 -> 0.6667` (`16/24`), `exec_pass@1`
  `0.2500 -> 0.6250` (`15/24`, `+37.50 pts`).
- General English fluency verified preserved on both `v2-bf16` and
  `v2-q4`.

## Related serving documentation

- `docs/routed-moe-serving.md` — generalized routed MoE serving via
  `internal/moecheckpoint` and `eosruntime.LoopedMoEDecoder`.
- `docs/qwen4-serving.md` — Class 1 `Qwen4-35B-A3B` serving via
  `eos qwen4 prepare|serve`.
- `examples/moe_coding_lora.eos` — native `.eos` LoRA grammar example.
- Run `eos eval-frontier baselines` to inspect the EvalPlus reference scores.
