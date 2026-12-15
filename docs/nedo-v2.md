# Eos-NeDO v2

Eos-NeDO v2 (`arch: "nedo_v2"`) extends the v1 learned deformable
solver with multi-layer graph-Laplacian aggregation, a per-vertex
adaptive preconditioner, extended quasi-Newton history with EMA shadow
weights, and an expanded multi-physics training curriculum. This page
documents only the verified v2 architecture, artifacts, and benchmark
facts; the frontier tables are in `runs/nedo-v2/RESULTS.md`, with the
machine-readable record in `runs/nedo-v2/proof.json`.

## Architecture

### Multi-layer Graph-Laplacian Residual Aggregation

- Flags: `--agg-layers 2 --laplacian-agg` (the v2 default is 2 layers;
  `MaxAggLayers = 4`).
- Each layer aggregates a neighbor mean plus an edge-difference term:
  `[mean(h_N), h_i - mean(h_N)]`, where `h_N` is the neighbor mean for
  vertex `i`.
- Implemented consistently across backends:
  - CPU: `runtime/nedo`
  - CUDA training: `runtime/backends/cuda/nedo_train*.go`
  - CUDA inference PTX: `runtime/backends/cuda/nedo_infer.cu`, with
    `nedo_norm_lap` and `nedo_output_local_scale`
  - WebGPU WGSL: `runtime/backends/webgpu/nedo_wgsl.go`, `naga`-validated

### Per-Vertex `LocalScale` Adaptive Preconditioner

- Flag: `--local-scale` (`DefaultLocalScaleMax = 2.0`).
- Outputs `exp(clamp(a, -2, 2))` per vertex, alongside global RMS
  scaling.
- Targets extreme heterogeneous stiffness (up to `1000x`),
  anisotropy (`20x`), and `100x` mass gradients.

### Quasi-Newton History & EMA

- Flags: `--k-his 4`, `--ema-decay 0.999`.
- Extended secant history (`K_his = 4` for v2) with exponential moving
  average shadow weights at decay `0.999`.

### Expanded Multi-Physics Curriculum

Training flags:

```
--stiffness-scale-max 100 --mass-gradient-max 100 --tet-fraction 0.15 \
--contact-truncation --contact-penalty 0.35 --self-contact
```

Evaluation adds the `FrontierStress` suite (`--frontier-stress`):
`stiffness_1000x`, `anisotropic_20x`, `large_dt_30hz`, and
`tet_bar_192`.

### Training CLI (context)

The `eos-nedo train` flags for the v2 knobs above are `--arch`,
`--agg-layers`, `--laplacian-agg`, `--local-scale`, `--k-his`, and
`--ema-decay` (see `cmd/eos-nedo/train.go`). For CUDA simulation and
evaluation usage, see `docs/nedo-cuda.md`.

## Parity Proof

- CUDA vs CPU forward: `abs_diff = 3.70e-09`
  (`0.91304784` vs `0.91304784`).
- FP16 `.mll` `import`/`verify`: `source_golden max_abs_diff_dx = 8.19e-12`.

## HuggingFace Release

- Repository: `M31-Labs/eos-nedo`
- Commit: https://huggingface.co/M31-Labs/eos-nedo/commit/de51ee9365061f03cc9c91e2417ffd5f9584d643
- 15 files, `2,362,770` bytes in total.

## Artifacts

Trained on Colab T4 (CUDA training), released as
`M31-Labs/eos-nedo`. Byte sizes, parameter counts, step counts,
SHA-256 checksums, and 1024-vertex CUDA timings:

| Artifact | H | Params | Steps | Bytes | SHA-256 | 1024v CUDA ms/step |
|---|---:|---:|---:|---:|---|---:|
| `eos-nedo-v2-32-fp16.mll` | 32 | 29,509 | 36,000 | 64,680 | `ecb9be0c12f0d7d30a2cc81a1cef8fe8f6ccd69277b3fa4fa9bfddbb0abcef5c` | 2.30 |
| `eos-nedo-v2-32-q8.mll` | 32 | — | — | 43,724 | `333f512c887828af5f7f3ed2feb3a1304cd41d3fcb5d37f5e91b853ddf1b7ed8` | 2.47 |
| `eos-nedo-v2-96-fp16.mll` | 96 | 254,405 | 18,000 | 514,472 | `e0eae69b78469ed9f9e318b6286ae0d84f1a9a7e8906505edbd982ca4cccd249` | 4.60 |
| `eos-nedo-v2-96-q8.mll` | 96 | — | — | 285,144 | `4a60699c1e165e59c6523a394e0ecc6035651ea709af605dcf209af588dc1dc9` | 4.73 |
| `eos-nedo-v2-128-fp16.mll` | 128 | 449,797 | 14,400 | 905,257 | `c24bd9b1b98af4fbefe883ea6b907c70fc91372f311721a5c0d3e3c45b372cfb` | 7.43 |
| `eos-nedo-v2-128-q8.mll` | 128 | — | — | 488,692 | `a72ae106c821896e2e86e49aa4f41b6cbabb6b97b7b368628b11ba54984a6dc5` | 6.75 |

## Benchmarks

CUDA 30-iteration relative residuals (the frontier suite), baselines,
contact rollouts, and CPU parity numbers are reported in
`runs/nedo-v2/RESULTS.md`. Headline result: `v2-96-fp16` / `v2-96-q8`
reach `3.693e-08` / `3.217e-08` on `hanging_sheet` — more than 130x
better than `v1-96` and more than 5600x better than Jacobi-PCG.
