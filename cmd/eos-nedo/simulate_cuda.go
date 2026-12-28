//go:build !wasm

package main

import (
	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

func openCUDASimSolver(s *nedo.DeformableSim, dt float32, substeps, iterations int, colliders []nedo.ColliderRecord) (*cuda.NeDOSolver, func() (uint64, uint64), func() (nedo.StepStats, error), error) {
	solver, err := cuda.NewNeDOSolver(s)
	if err != nil {
		return nil, nil, nil, err
	}
	step := func() (nedo.StepStats, error) {
		return solver.Step(dt, substeps, iterations, colliders)
	}
	return solver, solver.MeshContactStats, step, nil
}
