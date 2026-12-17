//go:build !notrain && !wasm

package main

import (
	"errors"
	"slices"

	"m31labs.dev/eos/runtime/backends/cuda"
	"m31labs.dev/eos/runtime/nedo"
)

// The stiffness and mass sweeps change the physics of one topology.
// Keep its captured graph across all those solves. Evaluation meshes
// are immutable and the caller consumes each proposal before the next.
type cudaEvalStepper struct {
	predictor  *cuda.NeDOPredictor
	weights    *nedo.Weights
	rows, cols []uint32
	dst        []float32
}

func (s *cudaEvalStepper) step(w *nedo.Weights, state *nedo.HistoryState, grad []float32, rowPtr, colIdx []uint32) ([]float32, error) {
	if s.predictor == nil || s.weights != w || !slices.Equal(rowPtr, s.rows) || !slices.Equal(colIdx, s.cols) {
		// Keep the primary CUDA context alive across changes in topology.
		// At most two evaluation graphs coexist during this handoff.
		p, err := cuda.NewNeDOPredictor(w, rowPtr, colIdx)
		if err != nil {
			return nil, errors.Join(err, s.close())
		}
		old := s.predictor
		s.predictor, s.weights = p, w
		s.rows, s.cols = rowPtr, colIdx
		if old != nil {
			if err := old.Close(); err != nil {
				return nil, err
			}
		}
	}
	if cap(s.dst) < len(grad) {
		s.dst = make([]float32, len(grad))
	} else {
		s.dst = s.dst[:len(grad)]
	}
	scale, err := s.predictor.Predict(s.dst, grad, state)
	if err != nil {
		return nil, err
	}
	state.Scale = scale
	return s.dst, nil
}

func (s *cudaEvalStepper) close() error {
	if s.predictor == nil {
		return nil
	}
	p := s.predictor
	*s = cudaEvalStepper{}
	return p.Close()
}
