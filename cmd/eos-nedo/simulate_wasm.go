//go:build wasm

package main

import (
	"errors"

	"m31labs.dev/eos/runtime/nedo"
)

type wasmSimSolver struct{}

func (wasmSimSolver) Close() error { return nil }

func openCUDASimSolver(s *nedo.DeformableSim, dt float32, substeps, iterations int, colliders []nedo.ColliderRecord) (wasmSimSolver, func() (uint64, uint64), func() (nedo.StepStats, error), error) {
	return wasmSimSolver{}, nil, nil, errors.New("simulate: CUDA is unavailable on wasm")
}
