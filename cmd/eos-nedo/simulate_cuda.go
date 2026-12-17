//go:build !wasm

package main

import (
	"m31labs.dev/eos/runtime/nedo"
)

type cudaSimSolver struct{}

func (cudaSimSolver) Close() error { return nil }

func openCUDASimSolver(s *nedo.DeformableSim, dt float32, substeps, iterations int, colliders []nedo.ColliderRecord) (cudaSimSolver, func() (uint64, uint64), func() (nedo.StepStats, error), error) {
	stats := func() (uint64, uint64) { return 0, 0 }
	step := func() (nedo.StepStats, error) {
		return s.Step(dt, substeps, iterations, colliders), nil
	}
	return cudaSimSolver{}, stats, step, nil
}
