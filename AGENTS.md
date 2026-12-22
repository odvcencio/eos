# Tiller Codex Operating Notes

<!-- BEGIN TILLER CODEX OPERATING NOTES -->
When Tiller ambient mode is active, read [the operating contract](docs/agent-workflows/tiller.md) once and follow its execution boundaries, task descriptors, and lifecycle rules. Read compact run status before raw logs. Do not retry denied root execution through another command.

When ambient mode is inactive, ordinary work needs no Tiller orchestration or delegation. Use the tools available in the current session and preserve required repository checks. Reuse current evidence and keep output scoped.
<!-- END TILLER CODEX OPERATING NOTES -->

## Working in Eos

Eos is an inference-first GPU language (`.eos` compiles to `.mll`) and a single-binary Go runtime (`cmd/eos`) with CUDA, Metal, Vulkan, DirectML and WebGPU backends. Module path: `m31labs.dev/eos`.

### Build and test

| Task | Command |
| --- | --- |
| Pure-Go build | `CGO_ENABLED=0 go build ./cmd/eos` |
| Slim CLI build | `make build-slim` |
| Slim serving binary | `make build-serve` |
| Native GPU build | `CGO_ENABLED=1 go build -o eos ./cmd/eos` (CUDA on Linux, Metal on macOS, Vulkan on Linux and Windows) |
| CI test set | `CGO_ENABLED=0 go test ./artifact/... ./cmd/... ./compiler ./compiler/model ./internal/... ./ir/... ./models ./runtime ./runtime/backend ./runtime/codeindex ./runtime/evalfrontier ./runtime/grapheval ./runtime/imagerestore ./runtime/mistral ./runtime/moecache ./runtime/museglimmer ./runtime/nedo/... ./runtime/nemotronh ./runtime/neutts ./runtime/nrc ./runtime/omni ./runtime/physics ./runtime/solver ./runtime/backends/cuda ./runtime/backends/directml ./runtime/backends/internal/... ./runtime/backends/metal ./runtime/backends/vulkan ./science/... ./syntax/...` plus `go test -run TestNoTrackedSpecOrPlanDocs .` |
| Repository policy test | `go test -run TestNoTrackedSpecOrPlanDocs .` |

- The WebGPU tests use Naga to validate WGSL. Install the CI version with `cargo install naga-cli --locked --version 29.0.3`.
- With `CGO_ENABLED=0`, CUDA driver bindings can still run on supported platforms. Metal uses stubs. CI compiles the real CGo device code in two more jobs without running it: `cgo-cuda-build` in the `nvidia/cuda:12.4.1-devel-ubuntu22.04` container and `cgo-metal-build` on macOS (`.github/workflows/ci.yml`).
- `scripts/` holds Ferrous Wheel programs (`.fw`, run with `ferrous-wheel run scripts/<name>.fw -- [flags]`) and Python scripts. Scripts named `acquire_*`, `train_*` and `bench_*` download data, train models or run long benchmarks. Read a script before you run it.

### Leave these alone

- `runs/` (186 GB on 2026-12-13), `datasets/` and `tmp/` are ignored by Git and hold local training runs and data. Do not delete or move them unless the owner asks.
- Specs and plans are not tracked here. `TestNoTrackedSpecOrPlanDocs` (`repo_policy_test.go`) fails on `specs/`, `plans/`, `docs/specs/`, `docs/plans/`, `*.spec.md` and `*.plan.md`.
