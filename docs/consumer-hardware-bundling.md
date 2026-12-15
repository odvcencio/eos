# Fit an Eos bundle to a memory budget

Run `eos bundle plan --preset needle-538m --quant q4` to compare the
same model across devices. At the laptop profile's default context of
4,096 tokens, the planner estimates 288.8 MiB for weights and 21.7 MiB
for the key/value cache. Its working estimate is 326.5 MiB, including
overhead. Use `--extra-mib` for an embedder, adapters or another resident
model. Measure the finished bundle on the target device before shipping.
The planner estimates model memory and does not measure peak process or
device memory.

## What changes the budget

- The `needle-538m` preset reuses 20 physical layers across 44 logical
  layers. Sharing weights saves storage. Each pass still costs compute.
- Grouped Q4 weights include scales and offsets. Quantization-aware
  training with `--qat-q4` lets the model adapt to rounding. Check
  quality again after exporting the quantized model.
- Sliding-window attention bounds the cache for local layers. Global
  layers still grow with context length. The `tq4` profiles compress
  the cache with TurboQuant.
- A routed adapter pack adds its index, embedder and active adapters.
  If you enable a larger local fallback, measure peak usage during
  escalation as well as steady-state usage.
- Syntax-aware lookahead scores a short list of next tokens. Use the
  language verifier to check the completed output.

## Built-In Hardware Envelopes (`eos bundle profiles`)

| Profile | RAM Budget | VRAM Budget | Disk Budget | Default Context | KV Mode | Target Hardware |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `edge-cpu-512mb` | 512 MiB | 0 (CPU) | 512 MiB | 2,048 | `tq4` | RPi / thin edge / embedded container (`needle-27m` / `needle-88m` Q4) |
| `laptop-cpu-2gb` | 2,048 MiB | 0 (CPU) | 2,048 MiB | 4,096 | `tq4` | Thin-and-light CPU-only laptop (`needle-214m` / `needle-538m` Q4) |
| `gpu-8gb` | 4,096 MiB | 7,168 MiB | 4,096 MiB | 8,192 | `tq4` | 8 GB consumer laptop/desktop GPU (`needle-538m` Q4/Q8 + 64 needles) |
| `gpu-16gb-frontier` | 16,384 MiB | 15,360 MiB | 20,480 MiB | 16,384 | `tq4` | 16 GB consumer GPU workstation (dual-tier surgical + MoE escalation) |

## CLI Workflow

### 1. Plan memory, KV, and compression headroom before training or shipping

```bash
eos bundle profiles
eos bundle plan --preset needle-538m --quant q4
eos bundle plan --model ./eos-needle-538m-q4.mll --context-len 8192 --kv-mode turboquant --kv-bits 4
```

### 2. Pack an attested, fail-closed consumer bundle

`eos bundle pack` verifies the sealed `.mll` digest, verifies every `.needle` adapter's `BaseGeometryHash` against the base model, rewrites `needle.idx` to portable bundle-relative paths, checks the total working set and disk footprint against the target `HardwareProfile` (failing closed if over budget unless `--allow-over-budget` is passed), and writes a SHA-256-attested `eos-bundle.json`.

```bash
eos bundle pack \
  --profile laptop-cpu-2gb \
  --model ./eos-needle-538m-q4.mll \
  --embedder ./eos-embed-mini-3l-q8.mll \
  --needle-index ./needles-pack-538m/needle.idx \
  --out ./bundles/eos-needle-538m-laptop-cpu-2gb
```

### 3. Verify and run directly with `--bundle`

```bash
eos bundle inspect ./bundles/eos-needle-538m-laptop-cpu-2gb
eos bundle verify ./bundles/eos-needle-538m-laptop-cpu-2gb

# OpenAI-compatible + /v1/delegate local server (auto-applies profile host-only/backend defaults)
eos serve --bundle ./bundles/eos-needle-538m-laptop-cpu-2gb

# Single-shot surgical AST-guided delegation
eos delegate --bundle ./bundles/eos-needle-538m-laptop-cpu-2gb \
  --lang go --task "Return wrapped fmt.Errorf %w error" \
  --prefix-file prefix.go --suffix-file suffix.go
```

### 4. Re-quantize sealed `.mll` models offline (`eos bundle quantize`)

Any existing sealed causal LM `.mll` (`f32`, `q8`, or `q4`) can be re-quantized offline into another precision and group size (for example, `f32 -> q8` or `q8 -> q4` with `--group-size 32|64|128`). `RequantizePretrainedLM` dequantizes all 2D `LinearWeight` matrices and 1D norm/bias vectors (including `q_norm`/`k_norm`) and re-seals the `.mll` while preserving the embedded tokenizer, `UseQKNorm`, `FinalLogitSoftcap`, `LoopPasses`, and `SlidingWindowSize`.

```bash
eos bundle quantize \
  --in ./eos-needle-538m-f32.mll \
  --out ./eos-needle-538m-q4.mll \
  --quant q4 \
  --group-size 64
```

### 5. Benchmark live consumer hardware throughput & budgets (`eos bundle bench`)

`eos bundle bench` verifies bundle integrity (`VerifyConsumerBundle`), measures cold `.mll` load latency (`load_ms`), runs live prefill and autoregressive decode using the bundle's configured KV mode (`dense` vs TurboQuant 4-bit), reports live KV compression and Go heap/Sys memory (`mem_alloc_mib`, `kv_live_bytes`), and checks the result against the target `HardwareProfile` memory budget (`budget_passed`).

```bash
eos bundle bench ./bundles/eos-needle-538m-laptop-cpu-2gb \
  --prompt-tokens 64 \
  --gen-tokens 24 \
  --host-only \
  --json
```

### 6. Tiered local-first escalation (`EscalatingDelegateEngine`)

Bundles packed with `--escalation-kind` (`local-mll` or `openai-upstream`, plus `--escalation-model` / `--escalation-endpoint`) can be executed through `OpenEscalatingDelegateEngine` / `EscalatingDelegateEngine` (built on `OpenBundleDelegateEngine`):

1. **Local fast path (`tier: "local"`)**: Every surgical request runs locally first with routed Q4 `.needle` LoRA adapters, `gotreesitter` AST lookahead, and configured syntax/shell verifiers. When local verification passes, the patch returns immediately with **zero escalation latency or upstream cost**.
2. **Automatic fallback on verifier failure (`tier: "local-mll"` or `"openai-upstream"`)**: Only when local verification fails (`status == "escalate"`) does the router lazily load a heavier local `.mll` fallback (`local-mll`) or call the configured OpenAI-compatible `/v1/chat/completions` endpoint (`openai-upstream`) with bounded timeouts, forwarding the local verifier diagnostics so the escalation tier can repair the failure.

```bash
# Pack a consumer bundle with an optional OpenAI-compatible escalation tier
eos bundle pack \
  --profile laptop-cpu-2gb \
  --model ./eos-needle-538m-q4.mll \
  --out ./bundles/eos-needle-538m-hybrid \
  --escalation-kind openai-upstream \
  --escalation-model qwen4-35b-a3b-tq3 \
  --escalation-endpoint http://127.0.0.1:8081
```
