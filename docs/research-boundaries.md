# Research boundaries

This repository contains both supported production interfaces and experimental work. Keep the distinction explicit in reviews, releases, and claims.

## Production Core

The production-oriented surface comprises `cmd/eos`, `cmd/eos-nedo`, `cmd/eos-find`, `cmd/eos-omni`, `artifact/eos`, `runtime/recurrent*`, `runtime/looped*`, `runtime/nedo`, `runtime/omni`, and `runtime/neutts`. Changes intended for these paths should follow normal compatibility, correctness, security, and release review. Research results do not establish production readiness by themselves.

## Research / Sidecar Surfaces

The experimental and sidecar surface comprises `runtime/aoqt_*`, `scripts/colab/eos_compact/`, and `science/*`. These areas may contain exploratory implementations, training recipes, evaluation harnesses, and generated artifacts. Treat their outputs as research evidence, not production guarantees. Promotion requires independent validation, documented interfaces, reproducibility, and explicit review by production maintainers.

## Boundary rules

- Do not infer production support, safety, or quality from a research notebook or benchmark alone.
- Keep experimental dependencies and generated assets isolated unless deliberately promoted.
- Record data/model revisions and artifact hashes for reproducibility; hashes identify bytes, not authorship or truth.
- Clearly label research claims, limitations, and evaluation scope.

Colab training and compact-model experiments are research workflows. A successful training run or parity check is not, on its own, a production release approval.
